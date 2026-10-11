from __future__ import annotations
import json
import re
from pathlib import Path
from typing import List
import argparse
import logging
import os
import sys
import time
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SEED_ROOT = Path(
    os.environ.get("CDUP_SEED_ROOT", PROJECT_ROOT / "external" / "SEED")
)
sys.path.insert(0, str(SEED_ROOT))
from examples.prompt_agent.local_vllm_alfworld import (
    AttrDict,
    collect_actions_concurrently,
    has_action_format,
    json_safe,
    task_name_from_info,
)
from .context_agent import CONTEXT_PLACEMENTS, ContextAgent, load_context


ALF_CONFIG = (
    SEED_ROOT / "agent_system/environments/env_package/alfworld/configs/config_tw.yaml"
)
DATASETS = ["train", "eval_in_distribution", "eval_out_of_distribution"]
PROMPT_ACTION_LIST_RE = re.compile(
    "Your admissible actions of the current situation are:\\s*\\[(.*?)\\]\\.\\s*",
    re.IGNORECASE | re.DOTALL,
)
QUOTED_ACTION_RE = re.compile("'([^']+)'", re.DOTALL)


def prompt_admissible_actions(prompt: str) -> List[str]:
    """Parse the current action list already exposed in the policy query."""
    matches = PROMPT_ACTION_LIST_RE.findall(prompt or "")
    if not matches:
        return []
    return [
        action.strip()
        for action in QUOTED_ACTION_RE.findall(matches[-1])
        if action.strip()
    ]


def ray_job_temp_dir() -> str:
    """Return a job-private Ray root instead of the shared ``/tmp/ray``.

    Ray otherwise probes ``/tmp/ray/ray_current_cluster`` before starting a
    local cluster.  On shared Slurm nodes that file may belong to another user,
    causing environment initialization to fail with ``PermissionError``.
    """
    configured = os.environ.get("RAY_TMPDIR", "").strip()
    if configured:
        return configured
    owner = str(os.getuid())
    run_id = os.environ.get("SLURM_JOB_ID", "").strip() or str(os.getpid())
    return f"/tmp/ray_{owner}_{run_id}"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--base-url",
        default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:60001/v1"),
    )
    p.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    p.add_argument(
        "--model-name", default=os.environ.get("OPENAI_MODEL", "Qwen2.5-3B-Instruct")
    )
    p.add_argument("--dataset", choices=DATASETS, default="train")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--env-num", type=int, default=256)
    p.add_argument(
        "--env-index-offset",
        type=int,
        default=0,
        help="global game index for exhaustive shards and metadata offset for seed-sampled shards",
    )
    p.add_argument(
        "--traversal-mode",
        choices=["auto", "exhaustive", "seed_sampled"],
        default="auto",
        help="auto uses exhaustive assignment for evaluation and preserves seed sampling for training",
    )
    p.add_argument("--test-times", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=30)
    p.add_argument("--history-length", type=int, default=5)
    p.add_argument("--temperature", type=float, default=0.4)
    p.add_argument("--max-completion-tokens", type=int, default=512)
    p.add_argument("--request-workers", type=int, default=0)
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--retry-delay", type=float, default=2.0)
    p.add_argument("--fallback-action", default="look")
    p.add_argument("--context-file", default="")
    p.add_argument("--context-placement", choices=CONTEXT_PLACEMENTS, default="none")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--run-name", default=None)
    p.add_argument(
        "--teacher", action="store_true", help="Evaluate the in-context teacher"
    )
    args = p.parse_args()
    if args.teacher:
        from ..contexts.api import TEMPLATES

        args.context_file = str(TEMPLATES / "alfworld.txt")
        args.context_placement = "user_suffix"
    return args


def build_env(args: argparse.Namespace):
    import ray
    from agent_system.environments.env_manager import AlfWorldEnvironmentManager
    from agent_system.environments.env_package.alfworld import alfworld_projection
    from agent_system.environments.env_package.alfworld import build_alfworld_envs
    from .alfworld_traversal import build_exhaustive_alfworld_envs

    if not ray.is_initialized():
        allocated_cpus = max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
        object_store_bytes = int(os.environ.get("RAY_OBJECT_STORE_BYTES", str(1 << 30)))
        temp_dir = ray_job_temp_dir()
        Path(temp_dir).mkdir(parents=True, exist_ok=True)
        ray.init(
            num_cpus=allocated_cpus,
            num_gpus=0,
            include_dashboard=False,
            object_store_memory=object_store_bytes,
            _temp_dir=temp_dir,
        )
    is_train = args.dataset == "train"
    traversal_mode = args.traversal_mode
    if traversal_mode == "auto":
        traversal_mode = "seed_sampled" if is_train else "exhaustive"
    args.resolved_traversal_mode = traversal_mode
    env_kwargs = {} if is_train else {"eval_dataset": args.dataset}
    env_builder = (
        build_exhaustive_alfworld_envs
        if traversal_mode == "exhaustive"
        else build_alfworld_envs
    )
    env_builder_kwargs = {
        "alf_config_path": str(ALF_CONFIG),
        "seed": args.seed,
        "env_num": args.env_num,
        "group_n": 1,
        "is_train": is_train,
        "env_kwargs": env_kwargs,
        "resources_per_worker": {"num_cpus": 0.05, "num_gpus": 0.0},
    }
    if traversal_mode == "exhaustive":
        env_builder_kwargs["game_index_offset"] = args.env_index_offset
    envs = env_builder(**env_builder_kwargs)
    config = AttrDict(
        {
            "env": AttrDict(
                {
                    "env_name": "alfworld/AlfredTWEnv",
                    "history_length": args.history_length,
                    "use_skills_only_memory": False,
                    "use_retrieval_memory": False,
                }
            )
        }
    )
    return AlfWorldEnvironmentManager(envs, alfworld_projection, config)


def main() -> None:
    args = parse_args()
    if args.env_index_offset < 0:
        raise ValueError("env-index-offset must be nonnegative")
    None
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    context, context_provenance = load_context(
        args.context_file or None, args.context_placement
    )
    run_name = (
        args.run_name
        or f"collect_{args.dataset}_s{args.seed}_e{args.env_num}_x{args.test_times}"
    )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(out_dir / f"{run_name}.log", mode="w"),
        ],
    )
    logging.info("run_name=%s args=%s", run_name, vars(args))
    request_workers = args.request_workers if args.request_workers > 0 else args.env_num
    env_manager = build_env(args)
    manifest_path = out_dir / f"{run_name}.manifest.json"
    expected_game_files = getattr(env_manager.envs, "selected_game_files", None)
    manifest = {
        "run_name": run_name,
        "dataset": args.dataset,
        "traversal_mode": args.resolved_traversal_mode,
        "seed": args.seed,
        "game_index_offset": args.env_index_offset,
        "env_num": args.env_num,
        "test_times": args.test_times,
        "history_mode": "seed_recent",
        "history_length": args.history_length,
        "prompt_format": "seed",
        "context": context_provenance,
        "split_game_count": getattr(env_manager.envs, "total_game_count", None),
        "expected_game_files": expected_game_files,
        "actual_game_files_per_round": [],
    }
    with open(manifest_path, "w", encoding="utf-8") as manifest_file:
        json.dump(manifest, manifest_file, indent=2)
    logging.info("game manifest written to %s", manifest_path)
    agent = ContextAgent(
        base_url=args.base_url,
        api_key=args.api_key,
        model_name=args.model_name,
        temperature=args.temperature,
        max_completion_tokens=args.max_completion_tokens,
        timeout=args.timeout,
        retries=args.retries,
        retry_delay=args.retry_delay,
        fallback_action=args.fallback_action,
        extra_body=None,
        context=context,
        context_placement=args.context_placement,
    )
    traj_path = out_dir / f"{run_name}.trajectories.jsonl"
    generation_path = out_dir / f"{run_name}.generations.jsonl"
    all_success: List[float] = []
    n_written = 0
    api_error_requests = 0
    generation_file = open(generation_path, "w", encoding="utf-8")
    with open(traj_path, "w", encoding="utf-8") as traj_file:
        for test_idx in range(args.test_times):
            logging.info(
                "========== collection round %d/%d ==========",
                test_idx + 1,
                args.test_times,
            )
            start_time = time.time()
            obs, infos = env_manager.reset({})
            actual_game_files = [str(info.get("extra.gamefile", "")) for info in infos]
            if any((not path for path in actual_game_files)):
                raise RuntimeError("one or more reset infos lack extra.gamefile")
            if (
                expected_game_files is not None
                and actual_game_files != expected_game_files
            ):
                raise RuntimeError(
                    "reset game assignment does not match the exhaustive manifest"
                )
            if (
                expected_game_files is not None
                and len(set(actual_game_files)) != args.env_num
            ):
                raise RuntimeError(
                    f"exhaustive reset covered {len(set(actual_game_files))}/{args.env_num} unique games"
                )
            manifest["actual_game_files_per_round"].append(actual_game_files)
            with open(manifest_path, "w", encoding="utf-8") as manifest_file:
                json.dump(manifest, manifest_file, indent=2)
            env_dones = [False] * args.env_num
            success_flags = np.zeros(args.env_num, dtype=bool)
            previous_actions = [""] * args.env_num
            trajectories = [
                {
                    "run_name": run_name,
                    "dataset": args.dataset,
                    "seed": args.seed,
                    "traversal_mode": args.resolved_traversal_mode,
                    "history_mode": "seed_recent",
                    "prompt_format": "seed",
                    "round_idx": test_idx,
                    "env_idx": args.env_index_offset + env_idx,
                    "task": env_manager.tasks[env_idx]
                    if hasattr(env_manager, "tasks")
                    else "",
                    "task_type": task_name_from_info(infos[env_idx]),
                    "initial_info": json_safe(infos[env_idx]),
                    "context_placement": args.context_placement,
                    "context_sha256": context_provenance["sha256"],
                    "steps": [],
                }
                for env_idx in range(args.env_num)
            ]
            for step_idx in range(args.max_steps):
                current_observations = [
                    prompt if not env_dones[env_idx] else prompt
                    for env_idx, prompt in enumerate(obs["text"])
                ]
                obs["text"] = current_observations
                current_action_pools = [
                    [str(action) for action in pool if str(action) != "help"]
                    for pool in env_manager.envs.get_admissible_commands
                ]
                actions, model_responses, _, primary_error_flags = (
                    collect_actions_concurrently(
                        agent=agent,
                        observations=obs["text"],
                        env_dones=env_dones,
                        done_action="<think>The episode is done.</think><action>look</action>",
                        request_workers=request_workers,
                        log_responses=False,
                        format_checker=has_action_format,
                    )
                )
                api_error_requests += int(sum(primary_error_flags))
                actions_for_env = list(actions)
                next_obs, rewards, dones, infos = env_manager.step(actions_for_env)
                for env_idx in range(args.env_num):
                    if env_dones[env_idx]:
                        continue
                    step_record = {
                        "step_idx": step_idx,
                        "prompt": current_observations[env_idx],
                        "model_response": model_responses[env_idx],
                        "api_error": bool(primary_error_flags[env_idx]),
                        "executed_action": actions_for_env[env_idx],
                        "admissible_actions": current_action_pools[env_idx],
                        "action_in_admissible": actions_for_env[env_idx]
                        in current_action_pools[env_idx],
                        "format_ok": bool(has_action_format(model_responses[env_idx])),
                        "reward": json_safe(rewards[env_idx]),
                        "done": bool(dones[env_idx]),
                        "info": json_safe(infos[env_idx]),
                        "next_observation": next_obs["text"][env_idx],
                    }
                    trajectories[env_idx]["steps"].append(step_record)
                    generation_file.write(
                        json.dumps(
                            json_safe(
                                {
                                    "run_name": run_name,
                                    "dataset": args.dataset,
                                    "traversal_mode": args.resolved_traversal_mode,
                                    "history_mode": "seed_recent",
                                    "prompt_format": "seed",
                                    "round_idx": test_idx,
                                    "env_idx": args.env_index_offset + env_idx,
                                    "game_file": actual_game_files[env_idx],
                                    **step_record,
                                }
                            ),
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                generation_file.flush()
                obs = next_obs
                for env_idx in range(args.env_num):
                    if not env_dones[env_idx]:
                        previous_actions[env_idx] = actions_for_env[env_idx]
                for env_idx in range(args.env_num):
                    if env_dones[env_idx]:
                        continue
                    if dones[env_idx]:
                        env_dones[env_idx] = True
                        won = bool(infos[env_idx].get("won", False))
                        success_flags[env_idx] = won
                if step_idx % 5 == 0 or all(env_dones):
                    logging.info(
                        "step %d | dones %d/%d | success so far %.4f",
                        step_idx,
                        int(np.sum(env_dones)),
                        args.env_num,
                        float(success_flags.mean()),
                    )
                if all(env_dones):
                    break
            for env_idx in range(args.env_num):
                trajectories[env_idx]["success"] = bool(success_flags[env_idx])
                trajectories[env_idx]["num_steps"] = len(trajectories[env_idx]["steps"])
                traj_file.write(
                    json.dumps(json_safe(trajectories[env_idx]), ensure_ascii=False)
                    + "\n"
                )
                n_written += 1
            round_sr = float(success_flags.mean())
            all_success.append(round_sr)
            logging.info(
                "round %d done in %.1fs: success=%.4f (%d/%d)",
                test_idx,
                time.time() - start_time,
                round_sr,
                int(success_flags.sum()),
                args.env_num,
            )
    generation_file.close()
    summary = {
        "run_name": run_name,
        "args": vars(args),
        "episodes": n_written,
        "success_rate_mean": float(np.mean(all_success)),
        "success_rates_per_round": all_success,
        "api_error_fallback_requests": api_error_requests,
        "trajectory_path": str(traj_path),
        "generation_path": str(generation_path),
        "manifest_path": str(manifest_path),
        "prompt_format": "seed",
        "context": context_provenance,
        "unique_games_per_round": [
            len(set(paths)) for paths in manifest["actual_game_files_per_round"]
        ],
    }
    with open(out_dir / f"{run_name}.summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logging.info(
        "SUMMARY %s", json.dumps({k: v for k, v in summary.items() if k != "args"})
    )
    if api_error_requests:
        raise SystemExit(
            f"run had {api_error_requests} API-error fallback requests; refusing result"
        )


if __name__ == "__main__":
    main()
