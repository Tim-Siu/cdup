from __future__ import annotations
import ast
import re


CURRENT_ADMISSIBLE_ACTIONS_PLACEHOLDER = "{{CURRENT_ADMISSIBLE_ACTIONS}}"
CURRENT_AVAILABLE_ACTIONS_PLACEHOLDER = "{{CURRENT_AVAILABLE_ACTIONS}}"
WEBSHOP_TASK_OPTION_LEDGER_PLACEHOLDER = "{{WEBSHOP_TASK_OPTION_LEDGER}}"
WEBSHOP_PRODUCT_DIRECTIVE_PLACEHOLDER = "{{WEBSHOP_PRODUCT_DIRECTIVE}}"
WEBSHOP_GROUNDED_PRODUCT_FACTS_PLACEHOLDER = "{{WEBSHOP_GROUNDED_PRODUCT_FACTS}}"
WEBSHOP_GROUNDED_PRODUCT_ACTION_BLOCK_PLACEHOLDER = (
    "{{WEBSHOP_GROUNDED_PRODUCT_ACTION_BLOCK}}"
)
_WEBSHOP_TASK_OPTION_FIELD_RE = re.compile(
    "(?:color|size|fit type|flavor name|style|scent name|item package quantity|material):\\s*(.*?)(?=,\\s+(?:and\\s+)?(?:color|size|fit type|flavor name|style|scent name|item package quantity|material|price)\\b|$)",
    re.IGNORECASE,
)
_ALFWORLD_ACTIONS_MARKER = "Your admissible actions of the current situation are: "
_ALFWORLD_RESPONSE_MARKER = "\n\nNow it's your turn to take an action."
_WEBSHOP_TASK_MARKER = "Your current task is: "
_WEBSHOP_HISTORY_MARKER = "corresponding actions you took: "
_WEBSHOP_LAST_ACTION_RE = re.compile(
    ", Action \\d+: '(.*?)'\\](?=\\n\\[Observation \\d+:|$)", re.DOTALL
)
_WEBSHOP_ACTION_TAG_RE = re.compile(
    "(?:<action>|\\[action\\])\\s*(.*?)\\s*(?:</action>|$)", re.IGNORECASE | re.DOTALL
)
_WEBSHOP_PRODUCT_ID_RE = re.compile("click\\[b[0-9a-z]{9}\\]", re.IGNORECASE)
_WEBSHOP_OPTION_FIELD_RE = re.compile(
    "(color|size|fit type|flavor name):\\s*(.*?)(?=,\\s+and\\s+|,\\s+price|$)",
    re.IGNORECASE,
)
_WEBSHOP_TASK_OPTION_PAIR_RE = re.compile(
    "(color|size|fit type|flavor name|style|scent name|item package quantity|material):\\s*(.*?)(?=,\\s+(?:and\\s+)?(?:color|size|fit type|flavor name|style|scent name|item package quantity|material|price)\\b|$)",
    re.IGNORECASE,
)


def _extract_webshop_actions(observation: str) -> tuple[str, list[str]]:
    marker_start = observation.rfind(_ALFWORLD_ACTIONS_MARKER)
    if marker_start < 0:
        raise ValueError("WebShop action-list marker is absent")
    actions_start = marker_start + len(_ALFWORLD_ACTIONS_MARKER)
    actions_end = observation.find("\n", actions_start)
    if actions_end < 0:
        raise ValueError("WebShop action-list line is unterminated")
    actions_text = observation[actions_start:actions_end].strip()
    if actions_text.endswith("."):
        actions_text = actions_text[:-1]
    if not (actions_text.startswith("[") and actions_text.endswith("]")):
        raise ValueError("malformed WebShop available-action serialization")
    try:
        actions = ast.literal_eval(actions_text)
    except (SyntaxError, ValueError) as exc:
        raise ValueError("malformed WebShop available-action list") from exc
    if not isinstance(actions, list) or not all(
        (isinstance(action, str) for action in actions)
    ):
        raise ValueError("malformed WebShop available-action values")
    return (actions_text, actions)


def _extract_last_webshop_action(observation: str) -> str:
    actions = _extract_recent_webshop_actions(observation)
    return actions[-1] if actions else "NONE (this is the first step)"


def _extract_recent_webshop_actions(observation: str) -> list[str]:
    marker_start = observation.find(_WEBSHOP_HISTORY_MARKER)
    if marker_start < 0:
        return []
    history_start = marker_start + len(_WEBSHOP_HISTORY_MARKER)
    history_end_candidates = [
        end
        for marker in ("\nYou are now at step", "\nYour admissible actions")
        if (end := observation.find(marker, history_start)) >= 0
    ]
    if not history_end_candidates:
        raise ValueError("unterminated WebShop recent-action serialization")
    history_end = min(history_end_candidates)
    history = observation[history_start:history_end]
    matches = list(_WEBSHOP_LAST_ACTION_RE.finditer(history))
    if not matches:
        raise ValueError("malformed WebShop recent-action serialization")
    actions: list[str] = []
    for match in matches:
        action = match.group(1).strip()
        tagged = list(_WEBSHOP_ACTION_TAG_RE.finditer(action))
        if tagged:
            action = tagged[-1].group(1).strip()
        actions.append(action)
    return actions


def _next_webshop_option_action(
    last_action: str, option_actions: list[str]
) -> str | None:
    by_normalized = {
        " ".join(action.lower().split()): index
        for index, action in enumerate(option_actions)
    }
    last_index = by_normalized.get(" ".join(last_action.lower().split()))
    if last_index is None:
        return None
    following = last_index + 1
    return (
        option_actions[following]
        if following < len(option_actions)
        else "click[buy now]"
    )


def _extract_webshop_task(observation: str) -> str:
    task_start = observation.find(_WEBSHOP_TASK_MARKER)
    if task_start < 0:
        raise ValueError("WebShop task marker is absent")
    task_start += len(_WEBSHOP_TASK_MARKER)
    task_end = observation.find("\n", task_start)
    if task_end < 0:
        raise ValueError("WebShop task line is unterminated")
    task = observation[task_start:task_end].strip()
    if not task:
        raise ValueError("empty WebShop task serialization")
    return task


def _webshop_task_option_actions(task: str, actions: list[str]) -> list[str]:
    by_value: dict[str, str] = {}
    for action in actions:
        if not (action.lower().startswith("click[") and action.endswith("]")):
            continue
        value = " ".join(action[6:-1].lower().split())
        by_value.setdefault(value, action)
    matched: list[str] = []
    for field in _WEBSHOP_OPTION_FIELD_RE.finditer(task):
        value = " ".join(field.group(2).lower().split())
        action = by_value.get(value)
        if action is not None and action not in matched:
            matched.append(action)
    return matched


def _normalize_webshop_text(value: str) -> str:
    return " ".join(value.strip().lower().split())


def _webshop_task_option_entries(
    task: str, actions: list[str]
) -> list[dict[str, str | None]]:
    """Match task option fields to current actions without fuzzy semantics."""
    by_value: dict[str, str] = {}
    by_field_value: dict[tuple[str, str], str] = {}
    for action in actions:
        if not (action.lower().startswith("click[") and action.endswith("]")):
            continue
        inner = action[6:-1]
        normalized = _normalize_webshop_text(inner)
        by_value.setdefault(normalized, action)
        if "=" in inner:
            field, value = inner.split("=", 1)
            by_field_value.setdefault(
                (_normalize_webshop_text(field), _normalize_webshop_text(value)), action
            )
    entries: list[dict[str, str | None]] = []
    for match in _WEBSHOP_TASK_OPTION_PAIR_RE.finditer(task):
        field = _normalize_webshop_text(match.group(1))
        value = _normalize_webshop_text(match.group(2))
        action = by_field_value.get((field, value)) or by_value.get(value)
        entries.append({"field": field, "value": value, "action": action})
    return entries


def _recent_current_product_actions(observation: str) -> list[str]:
    """Return prompt-visible actions since the latest product-page entry."""
    recent = _extract_recent_webshop_actions(observation)
    reset_after = 0
    for index, action in enumerate(recent):
        normalized = _normalize_webshop_text(action)
        if (
            _WEBSHOP_PRODUCT_ID_RE.fullmatch(normalized)
            or normalized.startswith("search[")
            or normalized
            in {
                "click[search]",
                "click[back to search]",
                "click[< prev]",
                "click[next >]",
            }
        ):
            reset_after = index + 1
    return recent[reset_after:]


def _webshop_grounded_product_state(observation: str, actions: list[str]) -> str:
    normalized_actions = {_normalize_webshop_text(action) for action in actions}
    if "click[buy now]" not in normalized_actions:
        return ""
    task = _extract_webshop_task(observation)
    entries = _webshop_task_option_entries(task, actions)
    recent = {
        _normalize_webshop_text(action)
        for action in _recent_current_product_actions(observation)
    }
    available = [entry for entry in entries if entry["action"] is not None]
    selected = [
        entry
        for entry in available
        if _normalize_webshop_text(str(entry["action"])) in recent
    ]
    remaining = [entry for entry in available if entry not in selected]
    unavailable = [entry for entry in entries if entry["action"] is None]
    required = str(remaining[0]["action"]) if remaining else "click[buy now]"

    def render_entries(values: list[dict[str, str | None]]) -> str:
        if not values:
            return "none"
        return ", ".join((f"`{entry['field']}={entry['value']}`" for entry in values))

    return "\n".join(
        [
            "Current product-page decision facts:",
            f"- Requested option values: {render_entries(entries)}.",
            f"- Requested values offered on this page: {render_entries(available)}.",
            f"- Offered requested values already clicked on this product: {render_entries(selected)}.",
            f"- Offered requested values not yet clicked: {render_entries(remaining)}.",
            f"- Requested values not offered on this page: {render_entries(unavailable)}.",
            f"- NEXT ACTION: `{required}`.",
        ]
    )


def _webshop_grounded_product_components(
    observation: str, actions: list[str]
) -> tuple[str, str]:
    """Render the grounded ledger and its exact lowercase action line separately."""
    state = _webshop_grounded_product_state(observation, actions)
    if not state:
        return ("", "")
    facts, separator, final = state.rpartition("\n- NEXT ACTION: `")
    if not separator or not final.endswith("`."):
        raise ValueError("malformed grounded WebShop product decision")
    required = final[:-2]
    if not required:
        raise ValueError("empty grounded WebShop product action")
    return (facts, f"<action>{required}</action>")


def build_augmented_messages(
    observation: str, context: str, placement: str
) -> list[dict[str, str]]:
    """Construct the exact chat messages for one policy request."""
    if placement == "none":
        return [{"role": "user", "content": observation}]
    rendered_context = render_template(observation, context)
    if placement == "system":
        return [
            {"role": "system", "content": rendered_context},
            {"role": "user", "content": observation},
        ]
    if placement == "user_prefix":
        return [{"role": "user", "content": f"{rendered_context}\n\n{observation}"}]
    if placement == "user_suffix":
        return [{"role": "user", "content": f"{observation}\n\n{rendered_context}"}]
    raise ValueError(f"unsupported context placement: {placement}")


def render_template(observation: str, context: str) -> str:
    """Render prompt-visible dynamic fields into one context template.

    The ALFWorld prompt already exposes the complete current admissible-action
    list. A suffix may repeat that same list near the response position to test
    information layout without adding environment information or filtering
    actions. Fail closed if a template requests the list but the source prompt
    does not satisfy the tracked ALFWorld serialization contract.
    """
    rendered = context
    if CURRENT_ADMISSIBLE_ACTIONS_PLACEHOLDER in rendered:
        marker_start = observation.rfind(_ALFWORLD_ACTIONS_MARKER)
        if marker_start < 0:
            raise ValueError(
                "context requests CURRENT_ADMISSIBLE_ACTIONS, but the ALFWorld action-list marker is absent"
            )
        actions_start = marker_start + len(_ALFWORLD_ACTIONS_MARKER)
        actions_end = observation.find(_ALFWORLD_RESPONSE_MARKER, actions_start)
        if actions_end < 0:
            raise ValueError(
                "context requests CURRENT_ADMISSIBLE_ACTIONS, but the ALFWorld response marker is absent"
            )
        actions = observation[actions_start:actions_end].strip()
        if actions.endswith("."):
            actions = actions[:-1]
        if not (actions.startswith("[") and actions.endswith("]")):
            raise ValueError("malformed ALFWorld admissible-action serialization")
        rendered = rendered.replace(CURRENT_ADMISSIBLE_ACTIONS_PLACEHOLDER, actions)
    if CURRENT_AVAILABLE_ACTIONS_PLACEHOLDER in rendered:
        actions_text, _ = _extract_webshop_actions(observation)
        rendered = rendered.replace(CURRENT_AVAILABLE_ACTIONS_PLACEHOLDER, actions_text)
    if WEBSHOP_TASK_OPTION_LEDGER_PLACEHOLDER in rendered:
        task = _extract_webshop_task(observation)
        values = [
            " ".join(match.group(1).lower().split())
            for match in _WEBSHOP_TASK_OPTION_FIELD_RE.finditer(task)
        ]
        values = [value for value in values if value]
        rendered = rendered.replace(
            WEBSHOP_TASK_OPTION_LEDGER_PLACEHOLDER,
            ", ".join((f"`{value}`" for value in values)) if values else "none",
        )
    if WEBSHOP_PRODUCT_DIRECTIVE_PLACEHOLDER in rendered:
        _, actions = _extract_webshop_actions(observation)
        directive = ""
        if any((action.strip().lower() == "click[buy now]" for action in actions)):
            option_actions = _webshop_task_option_actions(
                _extract_webshop_task(observation), actions
            )
            last_action = _extract_last_webshop_action(observation)
            next_action = _next_webshop_option_action(last_action, option_actions)
            if next_action is not None:
                required = next_action
            elif option_actions:
                required = option_actions[0]
            else:
                required = "click[buy now]"
            directive = f"REQUIRED NOW: your action is `{required}`. Reply with the action block `<action>{required}</action>`."
        rendered = rendered.replace(WEBSHOP_PRODUCT_DIRECTIVE_PLACEHOLDER, directive)
    if (
        WEBSHOP_GROUNDED_PRODUCT_FACTS_PLACEHOLDER in rendered
        or WEBSHOP_GROUNDED_PRODUCT_ACTION_BLOCK_PLACEHOLDER in rendered
    ):
        _, actions = _extract_webshop_actions(observation)
        facts, action_block = _webshop_grounded_product_components(observation, actions)
        rendered = rendered.replace(
            WEBSHOP_GROUNDED_PRODUCT_FACTS_PLACEHOLDER, facts
        ).replace(WEBSHOP_GROUNDED_PRODUCT_ACTION_BLOCK_PLACEHOLDER, action_block)
    return rendered
