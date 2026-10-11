"""WebShop task stages, assigned from the interaction before each action.

The module has the interface requested from the stage-segmentation agent
(``docs/stage_discovery_prompt.txt``): ``STAGE_ORDERS`` and
``classify_prefix``. ``action_stage`` reports stages that are entered by an
action rather than observed in a later decision state, such as the purchase.
"""

import ast
import re

FAMILY = "shopping"
STAGE_ORDERS = {
    FAMILY: (
        "search",
        "results_page",
        "product_page",
        "option_selected",
        "purchase",
    )
}
# Balanced sampling groups decision states by the visible page, so option
# selection and purchase decisions share the product-page stage.
BALANCED_STAGES = {"option_selected": "product_page"}
NAVIGATION = {
    "back to search",
    "< prev",
    "next >",
    "search",
    "description",
    "features",
    "reviews",
}


def actions_from_prompt(prompt):
    match = re.search(
        r"Your admissible actions of the current situation are:\s*(\[[^\n]*\])\.",
        prompt,
        re.I,
    )
    if not match:
        raise ValueError("Missing WebShop action list")
    actions = ast.literal_eval(match[1])
    if not isinstance(actions, list) or not all(isinstance(a, str) for a in actions):
        raise ValueError("Malformed WebShop action list")
    return [a.strip().lower() for a in actions]


def is_product_id(value):
    return bool(re.fullmatch(r"[a-z0-9]{10}", value, re.I)) and any(
        c.isdigit() for c in value
    )


def page_of(available_actions):
    actions = [a.strip().lower() for a in available_actions or ()]
    if "click[buy now]" in actions:
        return "product_page"
    if any(a.startswith("click[") and is_product_id(a[6:-1]) for a in actions):
        return "results_page"
    if "search[<your query>]" in actions or "click[search]" in actions:
        return "search"
    return None  # Description and review subpages lie off the purchase path.


def _action(event):
    return (event.get("action") or "").strip().lower()


def _is_option_click(page, action):
    return (
        page == "product_page"
        and action.startswith("click[")
        and action[6:-1] not in NAVIGATION
        and not is_product_id(action[6:-1])
    )


def classify_prefix(task, observation, available_actions, history):
    """Stage of a decision state from its visible page and completed steps."""
    del task, observation
    option_selected = False
    for event in history:
        page = page_of(event.get("available_actions"))
        if page in {"search", "results_page"}:
            option_selected = False
        elif _is_option_click(page, _action(event)):
            option_selected = True
    page = page_of(available_actions)
    if page in {"search", "results_page"}:
        option_selected = False
    stage = "option_selected" if page == "product_page" and option_selected else page
    return dict(family=FAMILY, stage=stage)


def action_stage(task, history):
    """Stage entered by the most recent completed action, if any."""
    del task
    event = history[-1]
    action = _action(event)
    if action == "click[buy now]":
        return "purchase"
    if _is_option_click(page_of(event.get("available_actions")), action):
        return "option_selected"
    if action.startswith("search["):
        return "search"
    return None
