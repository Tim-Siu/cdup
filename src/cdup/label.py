"""Offline teacher queries. Responses are never executed in an environment."""

from concurrent.futures import ThreadPoolExecutor
import os
import re
from .contexts.api import teacher_candidates, accepts

META = {
    "qwen": r"\b(?:next action|checkpoint|context|directive|instruction|supplied answer|required now|copying the required action|offline|distill(?:ation|ed)?|teacher|student|training response|frozen logged)\b",
    "llama": r"\b(?:checkpoint|directive|supplied answer|required now|copying the required action|offline|distill(?:ation|ed)?|teacher|student|training response|frozen logged)\b",
}


def valid_target(benchmark, model, state, response):
    if benchmark == "scienceworld":
        from .evaluation.scienceworld_env import project_actions

        _, valid = project_actions([response])
        return bool(valid[0]) and not re.search(META[model], response, re.I)
    if benchmark == "alfworld":
        lowered = response.lower()
        return (
            "<think>" in response
            and "</think>" in response
            and "<action>" in lowered
            and "</action>" in lowered
            and not re.search(r"[\u4e00-\u9fff]", response)
        )
    actions = re.findall(r"<action>(.*?)</action>", response, re.I | re.S)
    if len(actions) != 1:
        return False
    action = actions[0].strip().lower()
    if benchmark == "webshop":
        from .evaluation.webshop_prompt import webshop_projection_spark

        if not webshop_projection_spark([response])[1][0]:
            return False
        from .stages.webshop import actions_from_prompt

        available = actions_from_prompt(state["prompt"])
        return action in available or (
            "search[<your query>]" in available
            and re.fullmatch(r"search\[[^\[\]\n]+\]", action) is not None
        )
    return action in [a.lower() for a in state["available_actions"]]


def generate(
    states,
    benchmark,
    model,
    *,
    base_url,
    model_name,
    digest=None,
    workers=8,
    external_teacher=False,
):
    from openai import OpenAI

    if external_teacher and (benchmark != "webshop" or model != "qwen"):
        raise ValueError(
            "The paper external-teacher control uses WebShop with a Qwen student"
        )

    client = OpenAI(
        base_url=base_url,
        api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"),
        max_retries=2,
    )

    def query(state):
        candidates = (
            [
                dict(
                    name="external",
                    messages=[dict(role="user", content=state["prompt"])],
                    acceptance="always",
                    temperature=0.4,
                    max_tokens=512,
                )
            ]
            if external_teacher
            else teacher_candidates(
                benchmark,
                model,
                state["prompt"],
                digest=digest,
                prefix=state.get("prefix"),
            )
        )
        attempts = []
        for candidate in candidates:
            result = client.chat.completions.create(
                model=model_name,
                messages=candidate["messages"],
                temperature=candidate["temperature"],
                max_completion_tokens=candidate["max_tokens"],
                n=1,
            )
            response = result.choices[0].message.content
            if not isinstance(response, str) or not response.strip():
                raise ValueError("Teacher returned an empty response")
            accepted = accepts(state["prompt"], response, candidate)
            attempts.append(
                dict(candidate=candidate["name"], response=response, accepted=accepted)
            )
            if accepted:
                break
        valid = accepted and valid_target(benchmark, model, state, response)
        return dict(
            state_id=state["state_id"],
            prompt=state["prompt"],
            response=response,
            teacher_messages=candidate["messages"],
            accepted=valid,
            attempts=attempts,
            weight=1.0,
        )

    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(query, states))
