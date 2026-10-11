from __future__ import annotations
import re
from typing import List, Optional, Tuple, Sequence

_SKILL_TAGS = (
    "<planning>.*?</planning>",
    "<explore>.*?</explore>",
    "<think>.*?</think>",
)
_PLANNING_RE = re.compile("<planning>([\\s\\S]*?)</planning>", re.IGNORECASE)
_ACTION_RE = re.compile("<action>([\\s\\S]*?)</action>")
_CJK_RE = re.compile("[一-鿿]")


def webshop_projection_spark(
    actions: Sequence[str], action_pools: Optional[Sequence[Sequence[str]]] = None
) -> Tuple[List[str], List[int], List[Optional[str]], List[bool]]:
    """Spark's WebShop projection.

    A response is valid only when every one of these holds:

    1. exactly one ``<action>...</action>`` block;
    2. exactly one skill tag across ``<planning>``/``<explore>``/``<think>``;
    3. that skill tag appears before ``<action>``;
    4. the skill tag's inner text is non-empty;
    5. the response contains no CJK characters.

    Unlike SEED's projection this does not lowercase the extracted action, and
    it returns the model-authored plan plus whether the action was in the
    admissible pool.  Availability is reported separately from validity: a
    well-formed response naming an unavailable action is still ``valid``.
    """
    actions_out: List[str] = []
    valids: List[int] = []
    plannings: List[Optional[str]] = []
    action_available: List[bool] = [False] * len(actions)
    for i, output in enumerate(actions):
        output = "" if output is None else str(output)
        valid = 1
        act_str = ""
        planning_match = _PLANNING_RE.search(output)
        planning_content: Optional[str] = None
        if planning_match:
            inner = planning_match.group(1).strip()
            planning_content = inner if inner else None
        plannings.append(planning_content)
        if _CJK_RE.search(output):
            valid = 0
        matches = _ACTION_RE.findall(output)
        if len(matches) != 1:
            valid = 0
        else:
            act_candidate = matches[0].strip()
            act_str = act_candidate
            if action_pools is not None and i < len(action_pools):
                if act_candidate in action_pools[i]:
                    action_available[i] = True
        found_skill = False
        skill_count = 0
        min_action_pos = output.lower().find("<action>")
        for tag in _SKILL_TAGS:
            for tag_match in re.finditer(tag, output, re.IGNORECASE | re.DOTALL):
                skill_count += 1
                inner = re.sub("<.*?>", "", tag_match.group(0)).strip()
                if inner:
                    found_skill = True
                    if (
                        min_action_pos != -1
                        and output.find(tag_match.group(0)) > min_action_pos
                    ):
                        valid = 0
        if skill_count != 1 or not found_skill:
            valid = 0
        actions_out.append(act_str)
        valids.append(valid)
    return (actions_out, valids, plannings, action_available)


def build_spark_manager(envs, config, prompt_format: str = "spark"):
    """Construct the Spark environment manager, importing SEED lazily."""
    if prompt_format != "spark":
        raise ValueError(f"unsupported Spark-compatible prompt format: {prompt_format}")
    from agent_system.environments.env_manager import WebshopEnvironmentManager
    from agent_system.environments.env_manager import to_numpy

    class SparkWebshopEnvironmentManager(WebshopEnvironmentManager):
        """WebShop manager using Spark's prompt, projection, and plan state.

        SEED's ``step`` calls ``projection_f(text_actions)`` and unpacks two
        values; Spark's projection needs the admissible-action pool and returns
        four.  Both ``step`` and ``build_text_obs`` are therefore overridden
        outright rather than extended.
        """

        def __init__(self, envs, projection_f, config):
            super().__init__(envs, projection_f, config)
            self.plannings: List[str] = []
            self._last_action_pools: List[List[str]] = []
            self.history_dropped_steps = 0

        def reset(self, kwargs=None):
            observations, infos = super().reset(kwargs)
            self.plannings = [INITIAL_PLANNING for _ in range(len(infos))]
            return (observations, infos)

        def step(self, text_actions: List[str]):
            pools = self._last_action_pools or None
            actions, valids, plannings, available = webshop_projection_spark(
                text_actions, pools
            )
            try:
                text_actions[:] = actions
            except TypeError:
                pass
            for i, plan in enumerate(plannings):
                if plan and i < len(self.plannings):
                    self.plannings[i] = plan
            next_obs, rewards, dones, infos = self.envs.step(actions)
            next_obs = self.format_obs(next_obs)
            self.memory.store({"text_obs": self.pre_text_obs, "action": actions})
            self.pre_text_obs = next_obs
            full_text_obs = self.build_text_obs(next_obs, infos)
            next_observations = {
                "text": full_text_obs,
                "text_base": full_text_obs,
                "image": None,
                "anchor": next_obs.copy(),
            }
            for i, info in enumerate(infos):
                info["is_action_valid"] = to_numpy(valids[i])
                info["is_action_available"] = to_numpy(bool(available[i]))
                info["spark_planning"] = (
                    self.plannings[i] if i < len(self.plannings) else INITIAL_PLANNING
                )
            return (next_observations, to_numpy(rewards), to_numpy(dones), infos)

        def build_text_obs(self, text_obs, infos, init: bool = False) -> List[str]:
            memory_contexts = [""] * len(text_obs)
            valid_lens = [0] * len(text_obs)
            if not init and self.config.env.history_length > 0:
                memory_contexts, valid_lens = self.memory.fetch(
                    self.config.env.history_length,
                    obs_key="text_obs",
                    action_key="action",
                )
            if not self.plannings:
                self.plannings = [INITIAL_PLANNING for _ in range(len(text_obs))]
            self._last_action_pools = []
            rendered: List[str] = []
            for i in range(len(text_obs)):
                available_actions = self.format_avail_actions(
                    infos[i]["available_actions"]
                )
                self._last_action_pools.append(list(available_actions))
                admissible = ", ".join((f"'{s}'" for s in available_actions))
                prompt, dropped = render_spark_prompt(
                    task_description=self.tasks[i],
                    current_observation=text_obs[i],
                    admissible_actions=admissible,
                    planning=self.plannings[i]
                    if i < len(self.plannings)
                    else INITIAL_PLANNING,
                    step_count=0 if init else len(self.memory[i]),
                    history_length=valid_lens[i],
                    action_history=memory_contexts[i],
                    current_step=1 if init else len(self.memory[i]) + 1,
                    init=init,
                )
                if dropped:
                    self.history_dropped_steps += 1
                rendered.append(prompt)
            return rendered

    return SparkWebshopEnvironmentManager(envs, webshop_projection_spark, config)


WEBSHOP_TEMPLATE_SPARK = "\nYou are an expert autonomous agent operating in the WebShop e‑commerce environment.\nYour current task is: {task_description}\n\nPrior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} observaitons and the corresponding actions you took: {action_history}\nYou are now at step {current_step} and your current observation is: {current_observation}\nYour admissible actions of the current situation are: [{admissible_actions}].\nTo solve the problem, you have made the plan: [{planning}].\n\nYou have two reasoning modes:\n<explore>\nWhen results are unexpected or information is lacking, use current observations to think outside the box and list as many possible locations, items, or actions as possible.\n</explore>\n\n<think>\nContinuously track the current progress and history of reasoning and execution throughout the task.Typically used when task outcomes are as expected and no other mode of reasoning is required.\n</think>\n\nYou need to choose one of the two reasoning modes mentioned above as your reasoning mode, based on its definition and applicable situation.\n\nNow it's your turn to first reason and then take an action.\n1.You should first reason about the current situation in one concise, brief sentence. This reasoning process MUST be enclosed within ONLY ONE of the above reasoning tags, like: <tag> your reasoning process </tag>.\n2.Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.\n"
WEBSHOP_TEMPLATE_NO_HIS_SPARK = "\nYou are an expert autonomous agent operating in the WebShop e‑commerce environment.\nYour current task is: {task_description}\n\nYour current observation is: {current_observation}\nYour admissible actions of the current situation are: [{admissible_actions}].\n\nYou have two reasoning modes:\n<explore>\nWhen results are unexpected or information is lacking, use current observations to think outside the box and list as many possible locations, items, or actions as possible.\n</explore>\n\n<think>\nContinuously track the current progress and history of reasoning and execution throughout the task.Typically used when task outcomes are as expected and no other mode of reasoning is required.\n</think>\n\nYou need to choose one of the two reasoning modes mentioned above as your reasoning mode, based on its definition and applicable situation.\n\nNow it's your turn to first reason and then take an action.\n1.You should first reason about the current situation in one concise, brief sentence. This reasoning process MUST be enclosed within ONLY ONE of the above reasoning tags, like: <tag> your reasoning process </tag>.\n2.Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.\n"
INITIAL_PLANNING = "No plan."
MAX_OBS_CHARS = 20000


def render_spark_prompt(
    *,
    task_description: str,
    current_observation: str,
    admissible_actions: str,
    planning: str = INITIAL_PLANNING,
    step_count: int = 0,
    history_length: int = 0,
    action_history: str = "",
    current_step: int = 1,
    init: bool = False,
    max_obs_chars: int = MAX_OBS_CHARS,
) -> Tuple[str, bool]:
    """Render one Spark prompt.

    Returns ``(prompt, history_dropped)``.  ``history_dropped`` is True when the
    with-history render exceeded ``max_obs_chars`` and Spark's no-history
    fallback was applied, so callers can count rather than silently degrade.
    """
    no_history = WEBSHOP_TEMPLATE_NO_HIS_SPARK.format(
        task_description=task_description,
        current_observation=current_observation,
        admissible_actions=admissible_actions,
    )
    if init or history_length <= 0:
        return (no_history, False)
    obs = WEBSHOP_TEMPLATE_SPARK.format(
        task_description=task_description,
        step_count=step_count,
        history_length=history_length,
        action_history=action_history,
        current_step=current_step,
        current_observation=current_observation,
        admissible_actions=admissible_actions,
        planning=planning,
    )
    if len(obs) > max_obs_chars:
        return (no_history, True)
    return (obs, False)
