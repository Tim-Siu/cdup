from __future__ import annotations
import re
from typing import Any
from ..stages.scienceworld import episode_stages


FIELDS = ("observation", "projected_action", "next_observation", "reward")


def name_key(name: str) -> tuple[str, ...]:
    name = re.sub("^the ", "", name.lower().strip())
    name = re.sub(" in (?:the )?inventory$", "", name)
    return tuple(sorted(re.findall("[a-z0-9]+", name)))


def _transport(event: dict[str, Any]):
    action = event["projected_action"].strip()
    match = re.match("You move the (.*?) to the (.*?)\\.", event["next_observation"])
    if not match:
        return None
    if action.startswith("pick up "):
        arg = action[8:]
    elif action.startswith("put down "):
        arg = action[9:]
    elif action.startswith("move ") and " to " in action:
        arg = action[5:].rsplit(" to ", 1)[0]
    else:
        return None
    return (arg, match.group(1), match.group(2).lower())


def inspect_memory(prompt: str, prefix: list[dict[str, Any]]) -> dict[str, Any]:
    """Return diagnostics from prior observations/actions/progress only."""
    from .scienceworld import FIND_KIND, parse_prompt

    parsed = parse_prompt(prompt)
    count = re.search("already taken (\\d+) step", prompt)
    expected = int(count.group(1)) if count else 0
    if len(prefix) != expected:
        raise ValueError(
            "pre-action prefix length differs from ordinary prompt; future or missing events"
        )
    if len(parsed["history_actions"]) > 5:
        raise ValueError("Expected ordinary history length five")
    past = [
        {**{k: event[k] for k in FIELDS}, "step_idx": i}
        for i, event in enumerate(prefix)
    ]
    if parsed["family"] not in FIND_KIND:
        return {"stage": "lifespan", "mode": "base", "parsed": parsed}
    current = dict(
        step_idx=len(past),
        observation=parsed["observation"],
        projected_action="",
        next_observation="",
        reward=0,
    )
    stage = episode_stages(
        {"task_description": parsed["task_description"], "steps": past + [current]}
    )[len(past)]
    info = {
        "stage": stage["stage"],
        "mode": "base",
        "parsed": parsed,
        "box": stage["box"],
        "box_room": stage["box_room"],
        "room": stage["room"],
    }
    if stage["stage"] != "box_room":
        return info
    selected = selected_at = pickup_at = None
    location = referent = last_focus_arg = None
    aliases: set[tuple[str, ...]] = set()
    evidence = []
    reset_seen = False
    for i, event in enumerate(past):
        action, reply = (event["projected_action"].strip(), event["next_observation"])
        if (
            action == "reset task"
            and "reset" in reply.lower()
            and (not reply.startswith("No known"))
        ):
            selected = selected_at = pickup_at = None
            location = referent = last_focus_arg = None
            aliases, evidence = (set(), [])
            reset_seen = True
            continue
        focus = (
            re.match("You focus on the (.*?)\\.", reply)
            if action.startswith("focus on ")
            else None
        )
        if focus:
            last_focus_arg = action[9:]
            if selected is None and float(event["reward"]) > 0:
                selected, selected_at, referent = (action[9:], i, action[9:])
                aliases = {name_key(selected)}
                if not re.search("\\b(?:containing|with| in )\\b", selected):
                    aliases.add(name_key(focus.group(1)))
                evidence = [{"step": i + 1, "action": action, "reply": reply}]
        transport = _transport(event)
        if selected and transport and (name_key(transport[0]) in aliases):
            arg, display, destination = transport
            location, referent = (destination, arg)
            if not re.search("\\b(?:containing|with| in )\\b", arg):
                aliases.add(name_key(display))
            evidence.append({"step": i + 1, "action": action, "reply": reply})
            if destination == "inventory" and action.startswith("pick up "):
                pickup_at = i
    if selected is None:
        return {**info, "reset_seen": reset_seen}
    info.update(
        selected=selected,
        selected_at=selected_at,
        pickup_at=pickup_at,
        location=location,
        referent=referent,
        evidence=evidence,
        focus_matches=bool(last_focus_arg and name_key(last_focus_arg) in aliases),
        last_focus_arg=last_focus_arg,
        reset_seen=reset_seen,
    )
    info["selection_outside_window"] = len(past) - selected_at > 6
    info["pickup_outside_window"] = pickup_at is not None and len(past) - pickup_at > 6
    if parsed["observation"].startswith("Ambiguous request:"):
        info["mode"] = "ambiguous"
    elif location == info["box"]:
        info["mode"] = "delivered"
    elif location == "inventory" and pickup_at is not None:
        info["mode"] = "move"
        room_copy = any(
            (name_key(obj) == name_key(referent) for obj in parsed["objects"])
        )
        if room_copy and (not referent.endswith(" in inventory")):
            info["referent"] = referent + " in inventory"
    else:
        info["mode"] = "recover"
    return info


def inspect_action(prompt: str, prefix: list[dict[str, Any]]) -> dict[str, Any]:
    info = inspect_memory(prompt, prefix)
    if info["stage"] != "box_room":
        return info
    past = [{k: e[k] for k in FIELDS} for e in prefix]
    objects = []
    all_pickups = []
    for i, event in enumerate(past):
        action, reply = (event["projected_action"].strip(), event["next_observation"])
        if (
            action == "reset task"
            and "reset" in reply.lower()
            and (not reply.startswith("No known"))
        ):
            objects = []
            continue
        transport = _transport(event)
        if transport is None:
            continue
        arg, display, destination = transport
        matches = [o for o in objects if name_key(arg) in o["aliases"]]
        if action.startswith("pick up ") and destination == "inventory":
            aliases = {name_key(arg)}
            if not re.search("\\b(?:containing|with| in )\\b", arg):
                aliases.add(name_key(display))
            record = dict(
                argument=arg,
                display=display,
                location=destination,
                pickup_at=i,
                action=action,
                reply=reply,
                aliases=aliases,
            )
            for old in matches:
                objects.remove(old)
            objects.append(record)
            all_pickups.append(record.copy())
        else:
            for old in matches:
                old["location"] = destination
    carried = [
        o
        for o in objects
        if o["location"] == "inventory"
        and name_key(o["argument"]) != name_key(info["box"])
    ]
    selected = [
        o
        for o in carried
        if info.get("selected") and name_key(info["selected"]) in o["aliases"]
    ]
    candidate = (selected or carried or [None])[-1]
    ambiguous = info["parsed"]["observation"].startswith("Ambiguous request:")
    confirmed = candidate is not None and (not ambiguous)
    confirmed = info["mode"] == "move"
    mode = "move" if confirmed else "inventory"
    if candidate is None:
        useful = [
            o for o in all_pickups if name_key(o["argument"]) != name_key(info["box"])
        ]
        candidate = (useful or all_pickups or [None])[-1]
    if candidate is None:
        raise ValueError("Box-room stage has no parseable successful pickup")
    referent = candidate["argument"]
    if confirmed and any(
        (name_key(o) == name_key(referent) for o in info["parsed"]["objects"])
    ):
        if not referent.endswith(" in inventory"):
            referent += " in inventory"
    return {
        **info,
        "memory_mode": info["mode"],
        "mode": mode,
        "move_referent": referent,
        "carry_confirmed": confirmed,
        "pending_ambiguity": ambiguous,
        "candidate": {k: v for k, v in candidate.items() if k != "aliases"},
        "candidate_pickup_outside_window": len(past) - candidate["pickup_at"] > 6,
        "candidate_matches_original": bool(
            info.get("selected") and name_key(info["selected"]) in candidate["aliases"]
        ),
    }


def render_memory_context(
    prompt: str, digest: dict[str, Any], prefix: list[dict[str, Any]]
) -> str:
    from .scienceworld import render_base, render_family_section

    info = inspect_action(prompt, prefix)
    if info["stage"] != "box_room":
        return render_base(prompt, digest)
    family = render_family_section(info["parsed"]["family"], digest["families"])
    lines = [
        "Right now:",
        "- Your displayed history keeps only the most recent five steps. Missing an earlier step from this window does not mean you need to repeat it.",
    ]
    if info.get("selected"):
        lines.append(
            f"- Earlier in this attempt, `focus on {info['selected']}` succeeded and increased task progress."
        )
    if info.get("selection_outside_window"):
        lines.append(
            "- That successful focus reply is now outside your displayed history."
        )
    lines.append(
        "- You don't need to focus again. Do not execute `focus on` now, whether on the same object or a different one. Do not restart the first-focus procedure from the earlier examples."
    )
    lines.append(
        f"- You are already in the {info['box_room']}, where the {info['box']} is. Do not travel there again."
    )
    candidate = info["candidate"]
    lines.append(
        f"- A previous `{candidate['action']}` succeeded: {candidate['reply']}"
    )
    if info["candidate_pickup_outside_window"]:
        lines.append(
            "- That successful pickup reply is also outside your displayed history."
        )
    if info["mode"] == "move":
        if info["carry_confirmed"]:
            lines.append(
                f"- The recorded moves still place `{candidate['argument']}` in your inventory. Do not pick it up again or check inventory before moving it."
            )
        else:
            lines.append(
                f"- Use the previously picked-up `{candidate['argument']}` for the move. Do not insert an inventory check, another pickup, or another focus before this move."
            )
        lines.append(
            f"- Execute only this one action now: `move {info['move_referent']} to {info['box']}`."
        )
    else:
        lines.append(
            "- The recorded replies do not confirm that the originally selected object is still carried and ready to move. Check what you currently carry; this is not a request to choose or focus on another object."
        )
        lines.append("- Execute only this one action now: `inventory`.")
    return family + "\n\n" + "\n".join(lines)
