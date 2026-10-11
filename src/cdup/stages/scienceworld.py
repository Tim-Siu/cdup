"""ScienceWorld task stages, assigned from the interaction before each action.

The module has the interface requested from the stage-segmentation agent
(``docs/stage_discovery_prompt.txt``): ``STAGE_ORDERS`` and
``classify_prefix``. ``action_stage`` reports stages entered by an action,
such as issuing the move in the box's room.

Find tasks: *search* before a rewarded focus; *focus* after it; *pick_up*
after an accepted pick-up following that focus, outside the box's room;
*box_room* while carrying it in the box's room; *move_issued* once a move is
issued there. Lifespan tasks have *search* and *focus*.
"""

from __future__ import annotations
import re
from typing import Any, Dict, Optional


ROOM_PATTERNS = (
    re.compile("You teleport to the ([a-z ]+?)\\."),
    re.compile("You (?:go|move) to the ([a-z ]+?)\\."),
    re.compile("This room is called the ([a-z ]+?)\\."),
)
BOX_RE = re.compile("(\\w+ box) in the ([a-z ]+?)[\\.,]")
PICKUP_REPLY_RE = re.compile("You move the (.+?) to the inventory")


def room_of(text: str) -> Optional[str]:
    for pattern in ROOM_PATTERNS:
        match = pattern.search(text or "")
        if match:
            return match.group(1).strip()
    return None


def box_room_of(task_description: str) -> tuple[Optional[str], Optional[str]]:
    match = BOX_RE.search(task_description or "")
    return (match.group(1), match.group(2).strip()) if match else (None, None)


def episode_stages(episode: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    """Stage of every step of one logged episode, keyed by step index."""
    box, box_room = box_room_of(episode.get("task_description", ""))
    room: Optional[str] = None
    focus_obj: Optional[str] = None
    held: Optional[str] = None
    out: Dict[int, Dict[str, Any]] = {}
    for step in episode["steps"]:
        action = (step.get("projected_action") or "").strip()
        nxt = step.get("next_observation") or ""
        obs = step.get("observation") or ""
        room = room_of(obs) or room
        if focus_obj is None:
            stage = "search"
        elif held is None:
            stage = "focus"
        elif box_room is not None and room == box_room:
            stage = "box_room"
        else:
            stage = "pick_up"
        out[int(step["step_idx"])] = {
            "stage": stage,
            "focus_object": focus_obj,
            "held_object": held,
            "holding_focused": bool(focus_obj and held and (held == focus_obj)),
            "room": room,
            "box": box,
            "box_room": box_room,
        }
        if (
            action.startswith("focus on ")
            and float(step.get("reward") or 0) > 0
            and (focus_obj is None)
        ):
            focus_obj = action[len("focus on ") :].strip()
        if (
            focus_obj is not None
            and action.startswith("pick up ")
            and nxt.lower().startswith("you move")
        ):
            match = PICKUP_REPLY_RE.match(nxt)
            held = (
                match.group(1).strip() if match else action[len("pick up ") :].strip()
            )
        room = room_of(nxt) or room
    return out


FIND, LIFESPAN = "find", "lifespan"
STAGE_ORDERS = {
    FIND: ("search", "focus", "pick_up", "box_room", "move_issued"),
    LIFESPAN: ("search", "focus"),
}
# Lifespan states follow the find-task bottleneck when that stage exists for
# them: after the first rewarded focus of the two-focus lifespan task.
FOLLOWS = {LIFESPAN: FIND}


def family_of(task: str) -> str:
    return FIND if "find a(n)" in (task or "").lower() else LIFESPAN


def _stage_after(task: str, observation: str, history: list) -> str:
    steps = [
        dict(
            step_idx=i,
            observation=event.get("observation") or "",
            projected_action=event.get("action") or "",
            next_observation=event.get("feedback") or "",
            reward=event.get("reward") or 0,
        )
        for i, event in enumerate(history)
    ]
    steps.append(dict(step_idx=len(history), observation=observation or ""))
    records = episode_stages(dict(task_description=task, steps=steps))
    return records[len(history)]["stage"]


def classify_prefix(task, observation, available_actions, history):
    """Stage of a decision state from the task, its observation and completed steps."""
    del available_actions
    family = family_of(task)
    stage = _stage_after(task, observation, history)
    if family == LIFESPAN and stage != "search":
        stage = "focus"
    return dict(family=family, stage=stage)


def action_stage(task, history):
    """Stage entered by the most recent completed action, if any."""
    event = history[-1]
    if family_of(task) != FIND:
        return None
    action = (event.get("action") or "").strip()
    if action.startswith("move "):
        before = _stage_after(task, event.get("observation"), history[:-1])
        if before == "box_room":
            return "move_issued"
    return None
