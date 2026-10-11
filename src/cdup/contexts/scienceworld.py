from __future__ import annotations
import ast
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


DIGEST_RECIPE = "scienceworld_experience"
_FAMILY_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "lifespan-longest-lived-then-shortest-lived",
        re.compile("longest life span, then the shortest life span", re.I),
    ),
    (
        "lifespan-longest-lived",
        re.compile("animal with the longest life span\\.", re.I),
    ),
    (
        "lifespan-shortest-lived",
        re.compile("animal with the shortest life span\\.", re.I),
    ),
    ("find-animal", re.compile("find a\\(n\\) animal\\.", re.I)),
    ("find-living-thing", re.compile("find a\\(n\\) living thing\\.", re.I)),
    ("find-non-living-thing", re.compile("find a\\(n\\) non-living thing\\.", re.I)),
    ("find-plant", re.compile("find a\\(n\\) plant\\.", re.I)),
)
FAMILIES = tuple((name for name, _ in _FAMILY_PATTERNS))
FIND_KIND = {
    "find-animal": "animal",
    "find-living-thing": "living thing",
    "find-non-living-thing": "non-living thing",
    "find-plant": "plant",
}
LIFESPAN_ROLES = {
    "lifespan-longest-lived": ("longest-lived",),
    "lifespan-shortest-lived": ("shortest-lived",),
    "lifespan-longest-lived-then-shortest-lived": ("longest-lived", "shortest-lived"),
}
_TASK_RE = re.compile("^Your current task is: (.*)$", re.M)
_OBS_RE = re.compile(
    "your current observation is: (.*?)\\nYour admissible actions of the current situation are:\\n",
    re.S | re.I,
)
_OBJECTS_RE = re.compile(
    "OBJ needs to be replaced with one of the following objects: (\\[.*?\\])\\n example:",
    re.S,
)
_HISTORY_ACTION_RE = re.compile("Action \\d+: '([^'\\]]*)'\\]")
_ROOM_RE = re.compile(
    "(?:This room is called the|You move to the|You teleport to the) ([a-z ]+?)\\."
)
_FOCUS_OBS_RE = re.compile("You focus on the ([^.\\n]*)\\.")
_PICKUP_OBS_RE = re.compile("You move the (.*?) to the inventory\\.")
_INVENTORY_OBS_RE = re.compile("In your inventory, you see:((?:\\n\\t[^\\n]*)+)")
_BOX_RE = re.compile("move it to the ([a-z]+ box) in the ([a-z ]+?)\\.", re.I)
META_LANGUAGE_RE = re.compile(
    "\\b(?:next action|checkpoint|context|directive|instruction|supplied answer|required now|offline|distill(?:ation|ed)?|teacher|student|training|frozen|logged|deployment|recipe|version|v\\d+|self-improvement|privileged|target|serializ\\w*|qualif\\w*|gate|experiment)\\b",
    re.I,
)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def family_from_task_description(task_description: str) -> str:
    for name, pattern in _FAMILY_PATTERNS:
        if pattern.search(task_description):
            return name
    raise ValueError(f"unrecognized ScienceWorld task family: {task_description!r}")


def parse_prompt(prompt: str) -> Dict[str, Any]:
    """Extract the prompt-visible fields a state-specific paragraph may use."""
    task_match = _TASK_RE.search(prompt)
    if not task_match:
        raise ValueError("prompt has no task line")
    task_description = task_match.group(1).strip()
    obs_match = _OBS_RE.search(prompt)
    if not obs_match:
        raise ValueError("prompt has no current observation")
    observation = obs_match.group(1)
    objects_match = _OBJECTS_RE.search(prompt)
    if not objects_match:
        raise ValueError("prompt has no listed objects")
    objects = ast.literal_eval(objects_match.group(1))
    if not isinstance(objects, list):
        raise ValueError("listed objects are not a list")
    history_region = prompt[: obs_match.start()]
    history_actions = _HISTORY_ACTION_RE.findall(history_region)
    visible_text = history_region + observation
    rooms = _ROOM_RE.findall(visible_text)
    return {
        "task_description": task_description,
        "family": family_from_task_description(task_description),
        "observation": observation,
        "objects": [str(obj) for obj in objects],
        "history_actions": history_actions,
        "accepted_focuses": _FOCUS_OBS_RE.findall(visible_text),
        "picked_up": _PICKUP_OBS_RE.findall(visible_text),
        "room": rooms[-1].strip() if rooms else None,
    }


def box_target(task_description: str) -> Optional[Tuple[str, str]]:
    match = _BOX_RE.search(task_description)
    if not match:
        return None
    return (match.group(1).lower(), match.group(2).strip().lower())


def _new_family_stats() -> Dict[str, Any]:
    return {
        "episodes": 0,
        "completed": 0,
        "wrong_focus": 0,
        "max_step": 0,
        "accepted_focus": Counter(),
        "accepted_focus_by_order": {"1": Counter(), "2": Counter()},
        "rejected_focus": Counter(),
        "rejected_focus_by_order": {"1": Counter(), "2": Counter()},
        "accepted_focus_rooms": Counter(),
        "rewarded_destinations": Counter(),
        "rewarded_moves": Counter(),
        "rewarded_pickups": Counter(),
        "unsuccessful_focus": Counter(),
        "delivery_refused": Counter(),
        "skeletons": [],
    }


def mine_experience(rows: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarize completed deployment episodes per family from a trajectory file."""
    stats: Dict[str, Dict[str, Any]] = defaultdict(_new_family_stats)
    seen_keys = set()
    for row in rows:
        key = row["episode_key"]
        if key in seen_keys:
            raise ValueError(f"duplicate episode in traces: {key}")
        seen_keys.add(key)
        family = family_from_task_description(row["task_description"])
        if family != row.get("task_name"):
            raise ValueError(f"family routing disagrees with the task name for {key}")
        fam = stats[family]
        fam["episodes"] += 1
        fam["completed"] += int(bool(row.get("success")))
        fam["wrong_focus"] += int(bool(row.get("wrong_focus_failure")))
        fam["max_step"] += int(row.get("termination_reason") == "max_steps")
        room: Optional[str] = None
        accepted_count = 0
        accepted_referents: List[str] = []
        skeleton: List[str] = []
        for step in row["steps"]:
            rooms = _ROOM_RE.findall(step["observation"])
            if rooms:
                room = rooms[-1].strip()
            action = str(step["projected_action"]).strip().lower()
            reward = float(step["reward"])
            reply = str(step.get("next_observation") or "")
            if reward > 0:
                skeleton.append(action)
            if action.startswith("focus on "):
                referent = action[len("focus on ") :].strip()
                order = str(min(accepted_count + 1, 2))
                if reward > 0:
                    accepted_count += 1
                    accepted_referents.append(referent)
                    fam["accepted_focus"][referent] += 1
                    fam["accepted_focus_by_order"][order][referent] += 1
                    fam["accepted_focus_rooms"][room or "unknown"] += 1
                elif step["done"] and float(step["score"]) < 0:
                    fam["rejected_focus"][referent] += 1
                    fam["rejected_focus_by_order"][order][referent] += 1
                elif accepted_count == 0 and reply.startswith("You focus on the"):
                    fam["unsuccessful_focus"][referent] += 1
            elif reward > 0 and (
                action.startswith("go to ") or action.startswith("teleport to ")
            ):
                fam["rewarded_destinations"][action.split(" to ", 1)[1].strip()] += 1
            elif (
                reward > 0
                and action.startswith("move ")
                and (" to " in action)
                and (not action.startswith("move to "))
            ):
                fam["rewarded_moves"][action] += 1
            elif reward > 0 and action.startswith("pick up "):
                fam["rewarded_pickups"][action] += 1
            if accepted_referents and (
                action.startswith("pick up ") or action.startswith("move ")
            ):
                referent = (
                    action[len("pick up ") :].strip()
                    if action.startswith("pick up ")
                    else action[len("move ") :].split(" to ", 1)[0].strip()
                )
                if referent in accepted_referents and (
                    reply.startswith("You can't") or reply.startswith("That can't")
                ):
                    fam["delivery_refused"][referent] += 1
        fam["skeletons"].append(
            {
                "episode_key": key,
                "final_score": float(row["final_score"]),
                "num_steps": int(row["num_steps"]),
                "actions": skeleton,
            }
        )

    def ranked(counter: Counter) -> List[List[Any]]:
        return [
            [name, count]
            for name, count in sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))
        ]

    output: Dict[str, Any] = {}
    for family in FAMILIES:
        fam = stats.get(family)
        if fam is None:
            continue
        best: List[Dict[str, Any]] = []
        seen_skeletons = set()
        for item in sorted(
            fam["skeletons"],
            key=lambda s: (-s["final_score"], s["num_steps"], s["episode_key"]),
        ):
            signature = tuple(item["actions"])
            if not signature or signature in seen_skeletons:
                continue
            if not any((a.startswith("focus on ") for a in signature)):
                continue
            if item["final_score"] <= 0:
                continue
            seen_skeletons.add(signature)
            best.append(item)
            if len(best) == 3:
                break
        output[family] = {
            "episodes": fam["episodes"],
            "completed": fam["completed"],
            "wrong_focus": fam["wrong_focus"],
            "max_step": fam["max_step"],
            "accepted_focus": ranked(fam["accepted_focus"]),
            "accepted_focus_by_order": {
                k: ranked(v) for k, v in fam["accepted_focus_by_order"].items()
            },
            "rejected_focus": ranked(fam["rejected_focus"]),
            "rejected_focus_by_order": {
                k: ranked(v) for k, v in fam["rejected_focus_by_order"].items()
            },
            "accepted_focus_rooms": ranked(fam["accepted_focus_rooms"]),
            "rewarded_destinations": ranked(fam["rewarded_destinations"]),
            "rewarded_moves": ranked(fam["rewarded_moves"]),
            "rewarded_pickups": ranked(fam["rewarded_pickups"]),
            "unsuccessful_focus": ranked(fam["unsuccessful_focus"]),
            "delivery_refused": ranked(fam["delivery_refused"]),
            "best_skeletons": best,
        }
    if not output:
        raise ValueError("no recognized task family in traces")
    return output


def build_digest(
    trace_paths: List[Path], *, recipe: str = DIGEST_RECIPE
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    sources = []
    for path in trace_paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
        sources.append({"path": str(path.resolve()), "sha256": sha256_file(path)})
    families = mine_experience(rows)
    digest = {
        "recipe": recipe,
        "sources": sources,
        "episodes": len(rows),
        "families": families,
    }
    rendered = {family: render_family_section(family, families) for family in families}
    for family, text in rendered.items():
        leak = META_LANGUAGE_RE.search(text)
        if leak:
            raise ValueError(
                f"rendered {family} section leaks researcher framing: {leak.group(0)!r}"
            )
    digest["rendered_sha256"] = {
        family: sha256_text(text) for family, text in rendered.items()
    }
    return digest


def _join(items: List[List[Any]], limit: int = 14) -> str:
    if not items:
        return "none yet"
    parts = [
        f"{name} (x{count})" if count > 1 else str(name)
        for name, count in items[:limit]
    ]
    return ", ".join(parts)


def _merge(*ranked_lists: List[List[Any]]) -> List[List[Any]]:
    counter: Counter = Counter()
    for ranked_list in ranked_lists:
        for name, count in ranked_list:
            counter[str(name)] += int(count)
    return [
        [name, count]
        for name, count in sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))
    ]


def family_view(family: str, families: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """The family's own statistics plus categorical evidence from sibling families.

    Every animal accepted in a lifespan task is an animal; every accepted
    plant or animal is a living thing; the longest/shortest roles are shared
    between the single-role and two-role lifespan tasks.  All of it comes
    from the same trajectories, so a family with no direct successes can still be
    supported by what the trajectories established elsewhere.
    """
    empty = _new_family_stats()
    empty["accepted_focus"], empty["rejected_focus"], empty["accepted_focus_rooms"] = (
        [],
        [],
        [],
    )
    empty["accepted_focus_by_order"] = {"1": [], "2": []}
    empty["rejected_focus_by_order"] = {"1": [], "2": []}

    def get(name: str) -> Dict[str, Any]:
        return families.get(name, empty)

    own = get(family)
    view = dict(own)
    lifespan = [get(f) for f in LIFESPAN_ROLES]
    lifespan_accepted = _merge(
        *(f["accepted_focus_by_order"]["1"] for f in lifespan),
        *(f["accepted_focus_by_order"]["2"] for f in lifespan),
    )
    lifespan_rooms = _merge(*(f["accepted_focus_rooms"] for f in lifespan))
    if family == "find-animal":
        view["accepted_focus"] = _merge(own["accepted_focus"], lifespan_accepted)
        view["accepted_focus_rooms"] = _merge(
            own["accepted_focus_rooms"], lifespan_rooms
        )
    elif family == "find-living-thing":
        animal, plant = (get("find-animal"), get("find-plant"))
        view["accepted_focus"] = _merge(
            own["accepted_focus"],
            animal["accepted_focus"],
            plant["accepted_focus"],
            lifespan_accepted,
        )
        view["accepted_focus_rooms"] = _merge(
            own["accepted_focus_rooms"],
            animal["accepted_focus_rooms"],
            plant["accepted_focus_rooms"],
            lifespan_rooms,
        )
    elif family in LIFESPAN_ROLES:
        longest, shortest, dual = (
            get("lifespan-longest-lived"),
            get("lifespan-shortest-lived"),
            get("lifespan-longest-lived-then-shortest-lived"),
        )
        longest_ok = _merge(
            longest["accepted_focus_by_order"]["1"],
            dual["accepted_focus_by_order"]["1"],
        )
        longest_no = _merge(
            longest["rejected_focus_by_order"]["1"],
            dual["rejected_focus_by_order"]["1"],
        )
        shortest_ok = _merge(
            shortest["accepted_focus_by_order"]["1"],
            dual["accepted_focus_by_order"]["2"],
        )
        shortest_no = _merge(
            shortest["rejected_focus_by_order"]["1"],
            dual["rejected_focus_by_order"]["2"],
        )
        if family == "lifespan-longest-lived":
            view["accepted_focus_by_order"] = {"1": longest_ok, "2": []}
            view["rejected_focus_by_order"] = {"1": longest_no, "2": []}
        elif family == "lifespan-shortest-lived":
            view["accepted_focus_by_order"] = {"1": shortest_ok, "2": []}
            view["rejected_focus_by_order"] = {"1": shortest_no, "2": []}
        else:
            view["accepted_focus_by_order"] = {"1": longest_ok, "2": shortest_ok}
            view["rejected_focus_by_order"] = {"1": longest_no, "2": shortest_no}
    return view


def _skeleton_lines(family_stats: Dict[str, Any]) -> List[str]:
    lines = []
    for item in family_stats.get("best_skeletons", []):
        chain = " -> ".join((f"`{a}`" for a in item["actions"]))
        lines.append(f"  - score {int(item['final_score'])}: {chain}")
    return lines


INVENTORY_RULE = "- If the recent steps no longer show your focus, `inventory` tells you what you carry. A carried thing that was accepted as a(n) {kind} before can be focused on (`focus on <thing>` is harmless if you already did it) and then carried to the box; do not start a new search."


def render_family_section(
    family: str, families: Dict[str, Dict[str, Any]], *, inventory_rule: bool = False
) -> str:
    fs = family_view(family, families)
    episodes = fs["episodes"]
    completed = fs["completed"]
    header = f"What earlier attempts at this exact task type showed ({episodes} attempts, {completed} finished with full marks):"
    lines = [header]
    if family in FIND_KIND:
        kind = FIND_KIND[family]
        lines.append(
            "- The task has two parts, in order. First `focus on` the chosen thing once. Then carry it to the named box: `pick up <thing>`, travel to the box's room (`teleport to <room>` works from anywhere), and `move <thing> to <color> box`."
        )
        lines.append(
            f"- `focus on` is a commitment. Focusing on anything that is not a(n) {kind} ends the task at once as a failure. Never focus on `agent`, `air`, a door, a room name, or the box itself."
        )
        lines.append(
            f"- Things accepted as a(n) {kind}: {_join(fs['accepted_focus'])}."
        )
        lines.append(
            f"- Things focused on and rejected: {_join(fs['rejected_focus'])}."
        )
        known_rooms = [
            item for item in fs["accepted_focus_rooms"] if item[0] != "unknown"
        ]
        lines.append(
            f"- Rooms where accepted things were found: {_join(known_rooms, 6)}."
        )
        pickups = fs.get("rewarded_pickups", [])
        if pickups:
            lines.append(f"- Pick-ups that earned progress: {_join(pickups, 4)}.")
        moves = fs.get("rewarded_moves", [])
        if moves:
            lines.append(f"- Moves that finished the task: {_join(moves, 4)}.")
        if inventory_rule:
            lines.append(INVENTORY_RULE.format(kind=kind))
    else:
        roles = LIFESPAN_ROLES[family]
        if len(roles) == 1:
            lines.append(
                f"- The animals are outside. Go there first (`teleport to outside`), then `focus on` exactly the animal with the {roles[0].replace('-lived', '')} life span. Focusing on any other animal, or on anything that is not an animal, ends the task at once as a failure."
            )
        else:
            lines.append(
                "- The animals are outside. Go there first (`teleport to outside`), then `focus on` the longest-lived animal, and after that `focus on` the shortest-lived animal: exactly two focuses, in that order. Focusing on any other animal, or on anything that is not an animal, ends the task at once as a failure."
            )
        for index, role in enumerate(roles, start=1):
            key = str(index)
            lines.append(
                f"- Animals accepted as the {role} of their group: {_join(fs['accepted_focus_by_order'][key])}."
            )
            lines.append(
                f"- Animals chosen as {role} and rejected: {_join(fs['rejected_focus_by_order'][key])}."
            )
    skeleton_lines = _skeleton_lines(fs)
    if skeleton_lines:
        lines.append(
            "- Action chains that earned progress in the best earlier attempts:"
        )
        lines.extend(skeleton_lines)
    return "\n".join(lines)


def _listed(objects: List[str], names: List[List[Any]]) -> List[str]:
    wanted = {str(name) for name, _ in names}
    return [obj for obj in objects if obj in wanted]


def render_state_paragraph(parsed: Dict[str, Any], fs: Dict[str, Any]) -> str:
    """State-specific lines from prompt-visible fields and the family digest."""
    family = parsed["family"]
    objects = parsed["objects"]
    room = parsed["room"]
    lines = ["Right now:"]
    if family in FIND_KIND:
        kind = FIND_KIND[family]
        target = box_target(parsed["task_description"])
        focus_actions = [
            a for a in parsed["history_actions"] if a.startswith("focus on ")
        ]
        if parsed["accepted_focuses"]:
            thing = (
                focus_actions[-1][len("focus on ") :].strip()
                if focus_actions
                else parsed["accepted_focuses"][-1].strip()
            )
            lines.append(
                f"- The focus is done (`{thing}`). Do not focus on anything again."
            )
            if target:
                box, box_room = target
                if not parsed["picked_up"]:
                    if family == "find-plant":
                        lines.append(
                            "- Next: pick up the flower pot that holds it (`pick up flower pot <number>`)."
                        )
                    else:
                        lines.append(
                            f"- Next: `pick up {thing}` while it is listed here."
                        )
                elif room != box_room:
                    lines.append(
                        f"- It is in the inventory. Next: `teleport to {box_room}`."
                    )
                else:
                    lines.append(
                        f"- You are in the {box_room}. Next: `move {thing} to {box}`."
                    )
        else:
            accepted_here = _listed(objects, fs["accepted_focus"])
            rejected_here = _listed(objects, fs["rejected_focus"])
            if accepted_here:
                lines.append(
                    f"- Listed here and accepted before as a(n) {kind}: {', '.join(accepted_here)}. Focusing on one of them is the next step."
                )
            else:
                rooms = [
                    str(name)
                    for name, _ in fs["accepted_focus_rooms"][:2]
                    if name != "unknown"
                ]
                where = (
                    f" Go to the {rooms[0]} first."
                    if rooms and room != rooms[0]
                    else ""
                )
                lines.append(
                    f"- None of the listed objects has been accepted as a(n) {kind} before.{where}"
                )
            if rejected_here:
                lines.append(
                    f"- Listed here and rejected before: {', '.join(rejected_here)}."
                )
    else:
        roles = LIFESPAN_ROLES[family]
        done = len(parsed["accepted_focuses"])
        if room != "outside":
            lines.append(
                f"- You are in the {room or 'starting room'}; the animals are outside. `teleport to outside` before focusing on anything."
            )
        elif done >= len(roles):
            lines.append("- Every required focus is done.")
        else:
            role = roles[done]
            key = str(done + 1)
            accepted_here = _listed(objects, fs["accepted_focus_by_order"][key])
            rejected_here = _listed(objects, fs["rejected_focus_by_order"][key])
            if done:
                lines.append(
                    f"- The {roles[0]} focus is done; now focus on the {role} animal."
                )
            lines.append(
                f"- Listed here and accepted before as {role}: {(', '.join(accepted_here) if accepted_here else 'none')}."
            )
            lines.append(
                f"- Listed here and rejected before as {role}: {(', '.join(rejected_here) if rejected_here else 'none')}."
            )
    return "\n".join(lines)


_ARTICLE_RE = re.compile("^(?:an?|the)\\s+", re.I)


def inventory_items(prompt: str) -> List[str]:
    """Items of the last inventory listing visible in the prompt (empty if none or empty)."""
    obs_match = _OBS_RE.search(prompt)
    visible = prompt[: obs_match.end()] if obs_match else prompt
    listings = _INVENTORY_OBS_RE.findall(visible)
    if not listings:
        return []
    items = []
    for raw in listings[-1].strip().split("\n"):
        name = _ARTICLE_RE.sub("", raw.strip()).strip()
        if name:
            items.append(name)
    return items


def render_state_paragraph_inventory(
    parsed: Dict[str, Any], fs: Dict[str, Any], prompt: str
) -> str:
    """State paragraph with the inventory rule (the Qwen context).

    Differs from ``render_state_paragraph`` on the find families only:

    * the focused thing is the first visible focus reply, not the last focus
      action, and the carry lines name that thing;
    * a visibly carried thing is never taken as proof that the focus was done;
      when no focus shows, the paragraph asks for a focus on the carried thing
      (harmless if it was already done), after which the carry lines apply;
    * when the history window is full and shows neither a focus nor a carried
      thing, the paragraph points to ``inventory`` instead of a new search.
    """
    family = parsed["family"]
    if family not in FIND_KIND:
        return render_state_paragraph(parsed, fs)
    kind = FIND_KIND[family]
    objects = parsed["objects"]
    room = parsed["room"]
    target = box_target(parsed["task_description"])
    held = parsed["picked_up"][-1].strip() if parsed["picked_up"] else None
    listing = inventory_items(prompt)
    inventory_checked = "In your inventory, you see:" in prompt
    if held is None and listing:
        held = listing[0]
    accepted_names = [str(name) for name, _ in fs["accepted_focus"]]

    def accepted(name: Optional[str]) -> bool:
        return bool(name) and any(
            (a and (a in name or name in a) for a in accepted_names)
        )

    def same(a: Optional[str], b: Optional[str]) -> bool:
        return bool(a and b) and (a == b or a in b or b in a)

    picked_names = [
        a[len("pick up ") :].strip()
        for a in parsed["history_actions"]
        if a.startswith("pick up ")
    ]

    def holds(thing: str) -> bool:
        """The visible pick-up is of the focused thing.

        The environment renames things when they are picked up ("pick up frog
        egg" is answered "You move the common toad to the inventory"; a flower
        pot's plant is named), so the focused name is matched against both the
        pick-up action's argument and the reply's name; for find-plant any
        pick-up counts.
        """
        if held is None:
            return False
        if family == "find-plant":
            return True
        return same(held, thing) or any((same(name, thing) for name in picked_names))

    lines = ["Right now:"]
    if parsed["accepted_focuses"]:
        thing = parsed["accepted_focuses"][0].strip()
        lines.append(
            f"- The focus is done (`{thing}`). Do not focus on anything again."
        )
        if target:
            box, box_room = target
            if not holds(thing):
                carrying = (
                    f" You are carrying `{held}`, which is not it." if held else ""
                )
                if family == "find-plant":
                    lines.append(
                        f"-{carrying} Next: pick up the flower pot that holds it (`pick up flower pot <number>`)."
                    )
                else:
                    lines.append(
                        f"-{carrying} Next: `pick up {thing}` while it is listed here."
                    )
            elif room != box_room:
                lines.append(
                    f"- It is in the inventory. Next: `teleport to {box_room}`."
                )
            else:
                lines.append(
                    f"- You are in the {box_room}. Next: `move {thing} to {box}`."
                )
    elif held is not None and accepted(held):
        lines.append(
            f"- The recent steps show no focus, but you are carrying `{held}`, accepted before as a(n) {kind}. Next: `focus on {held}` (harmless if you already focused on it); after that, carry it to the box."
        )
    else:
        accepted_here = _listed(objects, fs["accepted_focus"])
        rejected_here = _listed(objects, fs["rejected_focus"])
        if held is not None:
            lines.append(
                f"- You are carrying `{held}`, which has not been accepted as a(n) {kind} before."
            )
        if accepted_here:
            lines.append(
                f"- Listed here and accepted before as a(n) {kind}: {', '.join(accepted_here)}. Focusing on one of them is the next step."
            )
        else:
            rooms = [
                str(name)
                for name, _ in fs["accepted_focus_rooms"][:2]
                if name != "unknown"
            ]
            where = (
                f" Go to the {rooms[0]} first." if rooms and room != rooms[0] else ""
            )
            lines.append(
                f"- None of the listed objects has been accepted as a(n) {kind} before.{where}"
            )
        if rejected_here:
            lines.append(
                f"- Listed here and rejected before: {', '.join(rejected_here)}."
            )
        if (
            len(parsed["history_actions"]) >= 5
            and held is None
            and (not inventory_checked)
        ):
            lines.append(
                "- The recent steps show no focus and no pick-up. If you may have focused and picked something up earlier, `inventory` shows it; otherwise focus now."
            )
    return "\n".join(lines)


def render_base(prompt, digest):
    parsed = parse_prompt(prompt)
    families = digest["families"]
    return (
        render_family_section(parsed["family"], families)
        + "\n\n"
        + render_state_paragraph(parsed, family_view(parsed["family"], families))
    )


def render_context(prompt, digest, model, *, prefix=None):
    if model == "llama":
        if prefix is None:
            raise ValueError(
                "The Llama context requires the complete observed pre-action prefix"
            )
        from .scienceworld_memory import render_memory_context

        return render_memory_context(prompt, digest, prefix)
    if model != "qwen":
        raise ValueError(model)
    parsed = parse_prompt(prompt)
    families = digest["families"]
    return (
        render_family_section(parsed["family"], families, inventory_rule=True)
        + "\n\n"
        + render_state_paragraph_inventory(
            parsed, family_view(parsed["family"], families), prompt
        )
    )
