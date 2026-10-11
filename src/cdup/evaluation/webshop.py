"""Run SEED's local WebShop evaluator on one immutable goal manifest.

The public evaluator samples a new subset of test goals every time ``reset``
is called.  That makes repeated evaluation rounds incomparable.  This wrapper
keeps the public prompt, memory, action projection, and agent loop intact while
replacing only that sampling operation with an explicit tracked list.
"""

from __future__ import annotations
import os
import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SEED_ROOT = Path(
    os.environ.get("CDUP_SEED_ROOT", PROJECT_ROOT / "external" / "SEED")
)
if str(SEED_ROOT) not in sys.path:
    sys.path.insert(0, str(SEED_ROOT))
from .context_agent import CONTEXT_PLACEMENTS, ContextAgent, load_context

WEBSHOP_TEACHER_FORMAT_PREFIX = "Formatting requirement: return exactly one <think>...</think> block followed by exactly one <action>...</action> block. Never misspell, omit, or replace these angle-bracket tags. Put one executable WebShop search[...] or click[...] command inside the action tags."


class CanonicalizedResponse(str):
    """String response carrying the exact pre-repair teacher text for audit."""

    raw_model_response: str
    syntax_repaired: bool

    def __new__(cls, value: str, *, raw: str, repaired: bool):
        instance = super().__new__(cls, value)
        instance.raw_model_response = raw
        instance.syntax_repaired = repaired
        return instance


def canonicalize_webshop_react(text: str) -> tuple[str, bool]:
    """Repair only a malformed action-tag delimiter, never action semantics."""
    raw = str(text or "").strip()
    lowered = raw.lower()
    if all(
        (tag in lowered for tag in ("<think>", "</think>", "<action>", "</action>"))
    ):
        return (raw, False)
    think_start = lowered.find("<think>")
    think_end = lowered.find("</think>", think_start + 7)
    if think_start < 0 or think_end < 0:
        return (raw, False)
    closing_matches = list(re.finditer("</\\s*action\\s*[>\\]]", lowered))
    malformed_open = re.match(
        "\\s*[<\\[]\\s*action\\s*[>\\]]",
        raw[think_end + len("</think>") :],
        flags=re.IGNORECASE,
    )
    if not closing_matches and malformed_open:
        trailing_open = list(re.finditer("<\\s*action\\s*>", lowered))
        if trailing_open:
            closing_matches = [trailing_open[-1]]
    if not closing_matches:
        return (raw, False)
    action_end = closing_matches[-1].start()
    if action_end <= think_end + len("</think>"):
        return (raw, False)
    candidate = raw[think_end + len("</think>") : action_end].strip()
    candidate = re.sub(
        "^(?:[<\\[]\\s*)?action\\s*(?:[>\\]]\\s*)?",
        "",
        candidate,
        count=1,
        flags=re.IGNORECASE,
    ).strip()
    if not re.fullmatch(
        "(?:search|click)\\[[^\\r\\n]+\\]", candidate, flags=re.IGNORECASE
    ):
        return (raw, False)
    canonical = raw[: think_end + len("</think>")].rstrip()
    canonical += f"\n<action>{candidate}</action>"
    return (canonical, True)


def load_goal_manifest(path: str | Path) -> tuple[dict[str, Any], str]:
    manifest_path = Path(path).resolve()
    raw = manifest_path.read_bytes()
    payload = json.loads(raw)
    if payload.get("benchmark") != "webshop":
        raise ValueError("goal manifest benchmark must be 'webshop'")
    if payload.get("catalog") != "small_1000_products":
        raise ValueError("goal manifest must use the frozen small WebShop catalog")
    goal_pool = payload.get("goal_pool")
    if goal_pool == "test_0_499":
        lower, upper = (0, 500)
    elif goal_pool == "train_500_6909":
        lower, upper = (500, 6910)
    else:
        raise ValueError("unsupported WebShop goal_pool")
    indices = payload.get("session_indices")
    if not isinstance(indices, list) or not indices:
        raise ValueError("goal manifest session_indices must be a nonempty list")
    if any((type(index) is not int for index in indices)):
        raise ValueError("all WebShop session indices must be integers")
    if any((index < lower or index >= upper for index in indices)):
        raise ValueError(
            f"WebShop session indices for {goal_pool} must be in [{lower}, {upper - 1}]"
        )
    if len(set(indices)) != len(indices):
        raise ValueError("WebShop goal manifest contains duplicate session indices")
    selection = payload.get("selection", {})
    if selection.get("size") != len(indices):
        raise ValueError("goal manifest selection.size does not match session_indices")
    return (payload, hashlib.sha256(raw).hexdigest())


def build_fixed_env(args: argparse.Namespace):
    import ray

    if not ray.is_initialized():
        ray.init(
            num_cpus=max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))),
            num_gpus=0,
            include_dashboard=False,
            object_store_memory=int(
                os.environ.get("RAY_OBJECT_STORE_BYTES", str(1 << 30))
            ),
            _temp_dir=os.environ.get(
                "RAY_TMPDIR", f"/tmp/cdup_ray_{os.getpid()}"
            ),
        )
    from agent_system.environments.env_manager import WebshopEnvironmentManager
    from agent_system.environments.env_package.webshop import webshop_projection
    from agent_system.environments.env_package.webshop.envs import (
        WebshopMultiProcessEnv,
    )
    from examples.prompt_agent.local_vllm_alfworld import AttrDict

    payload, digest = load_goal_manifest(args.goal_manifest)
    session_indices = payload["session_indices"][
        args.goal_offset : args.goal_offset + args.goal_count
    ]
    if args.env_num != len(session_indices):
        raise ValueError(
            f"--env-num={args.env_num} but the fixed manifest contains {len(session_indices)} sessions"
        )
    if not args.use_small:
        raise ValueError("the frozen WebShop manifest requires --use-small")

    class FixedWebshopMultiProcessEnv(WebshopMultiProcessEnv):
        def reset(self):
            futures = [
                worker.reset.remote(index)
                for worker, index in zip(self._workers, session_indices, strict=True)
            ]
            results = ray.get(futures)
            return (
                [result[0] for result in results],
                [result[1] for result in results],
            )

    base_dir = (
        SEED_ROOT
        / "agent_system"
        / "environments"
        / "env_package"
        / "webshop"
        / "webshop"
        / "data"
    )
    env_kwargs = {
        "observation_mode": "text",
        "num_products": None,
        "human_goals": args.human_goals,
        "file_path": str(base_dir / "items_shuffle_1000.json"),
        "attr_path": str(base_dir / "items_ins_v2_1000.json"),
    }
    envs = FixedWebshopMultiProcessEnv(
        seed=args.seed + args.goal_offset,
        env_num=args.env_num,
        group_n=1,
        is_train=False,
        env_kwargs=env_kwargs,
        resources_per_worker={"num_cpus": 0.05, "num_gpus": 0.0},
    )
    envs.fixed_session_indices = list(session_indices)
    envs.goal_manifest_sha256 = digest
    config = AttrDict(
        {
            "env": AttrDict(
                {
                    "env_name": "webshop",
                    "history_length": args.history_length,
                    "use_skills_only_memory": False,
                }
            )
        }
    )
    time.sleep(max(args.startup_wait_seconds, args.env_num * 0.1))
    if getattr(args, "prompt_format", "original") in {"spark"}:
        from .webshop_prompt import build_spark_manager

        manager = build_spark_manager(envs, config, args.prompt_format)
    else:
        manager = WebshopEnvironmentManager(envs, webshop_projection, config)
    from examples.prompt_agent import local_vllm_webshop as _upstream

    _upstream._fixed_env_manager = manager
    return manager


def main() -> None:
    from examples.prompt_agent import local_vllm_webshop as upstream

    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--goal-manifest", required=True)
    pre_parser.add_argument("--goal-offset", type=int, default=0)
    pre_parser.add_argument("--goal-count", type=int)
    pre_parser.add_argument("--canonicalize-react", action="store_true")
    pre_parser.add_argument("--context-file", default="")
    pre_parser.add_argument(
        "--context-placement", choices=CONTEXT_PLACEMENTS, default="none"
    )
    pre_parser.add_argument(
        "--prompt-format",
        choices=("original", "spark"),
        default="spark",
        help="Spark prompt for all policies; the original prompt for the extra base-policy evaluation.",
    )
    pre_parser.add_argument("--teacher-model", choices=("qwen", "llama"))
    if "--help" in sys.argv and "--goal-manifest" not in sys.argv:
        pre_parser.print_help()
        return
    fixed_args, remaining = pre_parser.parse_known_args()
    context, context_provenance = load_context(
        fixed_args.context_file or None, fixed_args.context_placement
    )
    original_argv = list(sys.argv)
    sys.argv = [sys.argv[0], *remaining]
    original_parse_args = upstream.parse_args
    original_agent = upstream.LocalOpenAIAgent
    original_write_json = upstream.write_json
    original_write_trajectories = upstream.write_trajectories
    payload, digest = load_goal_manifest(fixed_args.goal_manifest)
    full_session_indices = payload["session_indices"]
    goal_count = fixed_args.goal_count
    if goal_count is None:
        goal_count = len(full_session_indices) - fixed_args.goal_offset
    if fixed_args.goal_offset < 0 or goal_count <= 0:
        raise ValueError("goal offset/count must select a nonempty manifest slice")
    if fixed_args.goal_offset + goal_count > len(full_session_indices):
        raise ValueError("goal offset/count extends beyond the manifest")
    session_indices = full_session_indices[
        fixed_args.goal_offset : fixed_args.goal_offset + goal_count
    ]
    parsed_args: argparse.Namespace | None = None

    def parse_args() -> argparse.Namespace:
        nonlocal parsed_args
        args = original_parse_args()
        args.goal_manifest = str(Path(fixed_args.goal_manifest).resolve())
        args.goal_manifest_sha256 = digest
        args.goal_offset = fixed_args.goal_offset
        args.goal_count = goal_count
        args.canonicalize_react = fixed_args.canonicalize_react
        args.prompt_format = fixed_args.prompt_format
        args.context_file = context_provenance["path"]
        args.context_placement = fixed_args.context_placement
        args.context_sha256 = context_provenance["sha256"]
        parsed_args = args
        return args

    class PromptAugmentedPolicyAgent(ContextAgent):
        def __init__(self, **kwargs: Any):
            super().__init__(
                **kwargs,
                context=context,
                context_placement=fixed_args.context_placement,
            )

    policy_agent = PromptAugmentedPolicyAgent if context else original_agent
    if fixed_args.teacher_model:
        from .webshop_teacher import make_teacher

        policy_agent = make_teacher(fixed_args.teacher_model)

    class FormattingStableTeacherAgent(policy_agent):
        def get_action(self, observation: str):
            raw, _, error = super().get_action(
                f"{WEBSHOP_TEACHER_FORMAT_PREFIX}\n\n{observation}"
            )
            if error is not None:
                return (raw, False, error)
            canonical, repaired = canonicalize_webshop_react(raw)
            wrapped = CanonicalizedResponse(canonical, raw=raw, repaired=repaired)
            return (
                wrapped,
                "<action>" in canonical.lower() and "</action>" in canonical.lower(),
                None,
            )

    def write_trajectories(path: str, trajectories: list[dict[str, Any]]) -> None:
        for trajectory in trajectories:
            env_idx = trajectory.get("env_idx")
            if type(env_idx) is not int or not 0 <= env_idx < len(session_indices):
                raise ValueError(f"invalid trajectory env_idx: {env_idx!r}")
            trajectory["webshop_session_index"] = session_indices[env_idx]
            if parsed_args is None:
                raise RuntimeError(
                    "WebShop arguments were not parsed before trajectory write"
                )
            worker_seed = parsed_args.seed + fixed_args.goal_offset + env_idx
            trajectory["webshop_worker_seed"] = worker_seed
            trajectory["webshop_task_instance_id"] = (
                f"worker_seed={worker_seed}|session={session_indices[env_idx]}"
            )
            trajectory["goal_manifest_sha256"] = digest
            trajectory["context_placement"] = fixed_args.context_placement
            trajectory["context_sha256"] = context_provenance["sha256"]
            for step in trajectory.get("steps", []):
                response = step.get("model_response")
                if isinstance(response, CanonicalizedResponse):
                    step["raw_model_response"] = response.raw_model_response
                    step["syntax_repaired"] = response.syntax_repaired
                    step["model_response"] = str(response)
        original_write_trajectories(path, trajectories)

    def write_json(path: str, result: dict[str, Any]) -> None:
        if result.get("dataset") == "webshop":
            expected = result["envs_per_test"] * result["total_tests"]
            if result.get("total_envs") != expected:
                raise RuntimeError("WebShop result coverage is internally inconsistent")
            if result["envs_per_test"] != len(session_indices):
                raise RuntimeError("WebShop result does not cover the frozen manifest")
            api_error = result.get("summary", {}).get("api_error_fallback", {})
            if api_error.get("mean") != 0.0:
                raise RuntimeError("WebShop evaluation used an API-error fallback")
            result["goal_manifest"] = {
                "path": str(Path(fixed_args.goal_manifest).resolve()),
                "sha256": digest,
                "session_indices": session_indices,
                "slice_offset": fixed_args.goal_offset,
                "slice_count": goal_count,
            }
            result["prompt_format"] = fixed_args.prompt_format
            result["context"] = context_provenance
            if fixed_args.prompt_format in {"spark"}:
                manager = getattr(upstream, "_fixed_env_manager", None)
                result["spark_history_dropped_steps"] = int(
                    getattr(manager, "history_dropped_steps", -1)
                )
        original_write_json(path, result)

    upstream.parse_args = parse_args
    upstream.build_env = build_fixed_env
    upstream.LocalOpenAIAgent = (
        FormattingStableTeacherAgent if fixed_args.canonicalize_react else policy_agent
    )
    upstream.write_trajectories = write_trajectories
    upstream.write_json = write_json
    try:
        upstream.main()
    finally:
        upstream.LocalOpenAIAgent = original_agent
        sys.argv = original_argv


if __name__ == "__main__":
    main()
