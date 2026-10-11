"""Final teacher contexts; ordinary policy prompts are never modified in place."""

import re
from pathlib import Path
from .templates import (
    render_template,
    build_augmented_messages,
    _extract_webshop_actions,
)
from .scienceworld import render_context

TEMPLATES = Path(__file__).with_name("templates")


def _candidate(
    prompt,
    name,
    placement="user_suffix",
    acceptance="always",
    temperature=0.4,
    max_tokens=512,
):
    text = (TEMPLATES / f"{name}.txt").read_text().strip()
    return dict(
        name=name,
        context=render_template(prompt, text),
        messages=build_augmented_messages(prompt, text, placement),
        acceptance=acceptance,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def teacher_candidates(benchmark, model, prompt, *, digest=None, prefix=None):
    if model not in {"qwen", "llama"}:
        raise ValueError("Select qwen or llama")
    if benchmark == "alfworld":
        return [_candidate(prompt, "alfworld")]
    if benchmark == "scienceworld":
        if digest is None:
            raise ValueError("ScienceWorld requires the experience built from its training trajectories")
        context = render_context(prompt, digest, model, prefix=prefix)
        return [
            dict(
                name="scienceworld",
                context=context,
                messages=[dict(role="user", content=prompt + "\n\n" + context)],
                acceptance="always",
                temperature=0.4,
                max_tokens=512,
            )
        ]
    if benchmark != "webshop":
        raise ValueError(benchmark)
    _, actions = _extract_webshop_actions(prompt)
    product = "click[buy now]" in [a.lower().strip() for a in actions]
    if not product:
        return [_candidate(prompt, f"webshop_{model}_default")]
    if model == "qwen":
        return [
            _candidate(
                prompt,
                "webshop_qwen_product",
                acceptance="directive_exact",
                temperature=0.001,
                max_tokens=160,
            )
        ]
    return [
        _candidate(prompt, "webshop_llama_default", acceptance="prompt_admissible"),
        _candidate(
            prompt,
            "webshop_llama_product",
            acceptance="directive_exact",
            temperature=0.001,
            max_tokens=96,
        ),
        _candidate(
            prompt,
            "webshop_llama_product",
            placement="system",
            acceptance="directive_exact",
            temperature=0.001,
            max_tokens=96,
        ),
    ]


def accepts(prompt, response, candidate):
    if candidate["acceptance"] == "always":
        return True
    actions = re.findall(r"<action>([\s\S]*?)</action>", response, re.I)
    thoughts = re.findall(r"<think>([\s\S]*?)</think>", response, re.I)
    if len(actions) != 1 or len(thoughts) != 1:
        return False
    action = actions[0].strip()
    _, available = _extract_webshop_actions(prompt)
    available = {a.strip().lower() for a in available}
    valid = action.lower() in available or (
        "search[<your query>]" in available
        and re.fullmatch(r"search\[[^\[\]\r\n]+\]", action, re.I) is not None
    )
    if candidate["acceptance"] == "prompt_admissible":
        return valid
    required = re.search(
        r"(?:(?:REQUIRED NOW: your action is|NEXT ACTION:)\s*`([^`]+)`|<action>(click\[[^\r\n<>]+\])</action>)",
        candidate["context"],
        re.I,
    )
    return bool(valid and required and action == (required[1] or required[2]).strip())
