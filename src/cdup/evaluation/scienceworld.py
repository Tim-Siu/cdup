"""Collect or evaluate ScienceWorld on an explicit manifest."""

from __future__ import annotations
import argparse
import hashlib
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SEED_ROOT = Path(
    os.environ.get("CDUP_SEED_ROOT", PROJECT_ROOT / "external" / "SEED")
)
for extra in (SEED_ROOT, PROJECT_ROOT / "src"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))
from examples.prompt_agent.local_vllm_alfworld import (
    LocalOpenAIAgent,
    has_action_format,
    resolve_extra_body,
)
from .context_agent import CONTEXT_PLACEMENTS, ContextAgent, load_context
from .scienceworld_env import (
    SCIWORLD_TEMPLATE,
    SCIWORLD_TEMPLATE_NO_HIS,
    SIMPLIFICATION_PRESETS,
    SciWorldFixedEnv,
    project_actions,
    render_prompt,
)
from .scienceworld_teacher import (
    CONTEXT_VARIANTS,
    PREFIX_CONTEXT_VARIANTS,
    ScienceWorldTeacher,
    load_digest,
)

DONE_ACTION = "<think>The episode is done.</think><action>look around</action>"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument(
        "--env-num", type=int, default=0, help="Workers per chunk; 0 = manifest size."
    )
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument(
        "--history-length",
        type=int,
        default=5,
        help="Number of past steps to retain (paper: five).",
    )
    parser.add_argument("--preset", choices=SIMPLIFICATION_PRESETS, default="easy")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--policy", choices=("model",), default="model")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--temperature", type=float, default=0.4)
    parser.add_argument("--max-completion-tokens", type=int, default=512)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--retry-delay", type=float, default=1.0)
    parser.add_argument("--request-workers", type=int, default=0)
    parser.add_argument("--fallback-action", default="look around")
    parser.add_argument("--extra-body-json", default=None)
    parser.add_argument("--context-file", default="")
    parser.add_argument(
        "--context-placement", choices=CONTEXT_PLACEMENTS, default="none"
    )
    parser.add_argument(
        "--context-router", choices=("none", "scienceworld"), default="none"
    )
    parser.add_argument("--experience", default="")
    parser.add_argument(
        "--teacher-model",
        dest="context_variant",
        choices=CONTEXT_VARIANTS,
        default="qwen",
    )
    parser.add_argument("--jar-path", default=None)
    parser.add_argument("--log-responses", action="store_true")
    parser.add_argument("--recipe", default="scienceworld")
    return parser.parse_args()


def load_manifest(path: str) -> Tuple[Dict[str, Any], str]:
    manifest_path = Path(path).resolve()
    raw = manifest_path.read_bytes()
    payload = json.loads(raw)
    if payload.get("benchmark") != "sciworld":
        raise ValueError("manifest benchmark must be 'sciworld'")
    episodes = payload.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError("manifest episodes must be a nonempty list")
    keys = [episode["episode_key"] for episode in episodes]
    if len(set(keys)) != len(keys):
        raise ValueError("manifest contains duplicate episode keys")
    if payload.get("selection", {}).get("size") != len(episodes):
        raise ValueError("manifest selection.size does not match episodes")
    return (payload, hashlib.sha256(raw).hexdigest())


def request_actions(
    *,
    agent: Any,
    prompts: List[str],
    episode_keys: List[str],
    agent_keys: List[str],
    active: List[bool],
    request_workers: int,
    log_responses: bool,
    episode_prefixes: Optional[List[List[Dict[str, Any]]]] = None,
) -> Tuple[List[str], List[float], List[float]]:
    responses = [DONE_ACTION for _ in prompts]
    format_flags = [0.0 for _ in prompts]
    error_flags = [0.0 for _ in prompts]
    indices = [i for i, flag in enumerate(active) if flag]
    if not indices:
        return (responses, format_flags, error_flags)

    def call(i: int) -> Tuple[str, bool, Optional[str]]:
        if (
            isinstance(agent, ScienceWorldTeacher)
            and agent.variant in PREFIX_CONTEXT_VARIANTS
        ):
            if episode_prefixes is None:
                raise ValueError(
                    "the in-context teacher with memory requires its own observed episode prefixes"
                )
            return agent.get_action(prompts[i], prefix=episode_prefixes[i])
        return agent.get_action(prompts[i])

    max_workers = max(1, min(request_workers, len(indices)))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(call, i): i for i in indices}
        for future in as_completed(futures):
            i = futures[future]
            try:
                text, _, error = future.result()
            except Exception as exc:
                text = f"<think>The local inference request failed, so I will take a safe fallback action.</think><action>{agent.fallback_action}</action>"
                error = f"{type(exc).__name__}: {exc}"
            responses[i] = text
            format_flags[i] = float(has_action_format(text))
            error_flags[i] = float(error is not None)
            if log_responses:
                logging.info(
                    "episode %s response: %s",
                    episode_keys[i],
                    text.replace("\n", "\\n"),
                )
            if error:
                logging.warning(
                    "episode %s API error fallback: %s", episode_keys[i], error
                )
    return (responses, format_flags, error_flags)


def run_chunk(
    *,
    env: SciWorldFixedEnv,
    agent: Any,
    episodes: List[Dict[str, Any]],
    round_index: int,
    args: argparse.Namespace,
    request_workers: int,
) -> List[Dict[str, Any]]:
    assignments = [(episode["task_name"], episode["variation"]) for episode in episodes]
    payloads = env.load(assignments, preset=args.preset)
    n = len(episodes)
    keys = [f"{episode['episode_key']}:r{round_index}" for episode in episodes]
    task_descriptions = [payload["task_description"] for payload in payloads]
    for episode, payload in zip(episodes, payloads):
        if payload["task_description"] != episode["task_description"]:
            raise RuntimeError(f"task description drift for {episode['episode_key']}")
    records: List[List[Dict[str, str]]] = [[] for _ in range(n)]
    rows: List[Dict[str, Any]] = []
    for i, episode in enumerate(episodes):
        rows.append(
            {
                "episode_key": keys[i],
                "manifest_episode_key": episode["episode_key"],
                "round": round_index,
                "task_name": episode["task_name"],
                "variation": episode["variation"],
                "task_description": task_descriptions[i],
                "initial_score": payloads[i]["score"],
                "simplifications_used": payloads[i]["simplifications_used"],
                "steps": [],
                "num_steps": 0,
                "termination_reason": "max_steps",
                "final_score": payloads[i]["score"],
                "max_score": payloads[i]["score"],
                "success": False,
                "seed_won": False,
                "wrong_focus_failure": False,
                "api_error_steps": 0,
                "format_valid_steps": 0,
            }
        )
    active = [True] * n
    current = payloads
    for step_idx in range(args.max_steps):
        if not any(active):
            break
        prompts = [
            render_prompt(
                task_description=task_descriptions[i],
                observation=current[i]["observation"],
                available_actions=current[i]["available_actions"],
                records=records[i],
                history_length=args.history_length,
                init=step_idx == 0,
            )
            for i in range(n)
        ]
        responses, format_flags, error_flags = request_actions(
            agent=agent,
            prompts=prompts,
            episode_keys=keys,
            agent_keys=[episode["episode_key"] for episode in episodes],
            active=active,
            request_workers=request_workers,
            log_responses=args.log_responses,
            episode_prefixes=[row["steps"] for row in rows],
        )
        projected, valids = project_actions(responses)
        env_actions = [projected[i] if active[i] else "look around" for i in range(n)]
        nxt = env.step(env_actions)
        for i in range(n):
            if not active[i]:
                continue
            rows[i]["steps"].append(
                {
                    "step_idx": step_idx,
                    "prompt": prompts[i],
                    "model_response": responses[i],
                    "projected_action": projected[i],
                    "projection_valid": int(valids[i]),
                    "format_valid": bool(format_flags[i]),
                    "api_error": bool(error_flags[i]),
                    "observation": current[i]["observation"],
                    "available_actions": current[i]["available_actions"],
                    "valid_actions": current[i]["valid_actions"],
                    "valid_objects": current[i]["valid_objects"],
                    "valid_combinations": current[i]["valid_combinations"],
                    "score_before": current[i]["score"],
                    "reward": nxt[i]["reward"],
                    "score": nxt[i]["score"],
                    "done": nxt[i]["done"],
                    "next_observation": nxt[i]["observation"],
                }
            )
            records[i].append(
                {"text_obs": current[i]["observation"], "action": projected[i]}
            )
            rows[i]["api_error_steps"] += int(error_flags[i])
            rows[i]["format_valid_steps"] += int(format_flags[i])
            rows[i]["final_score"] = nxt[i]["score"]
            rows[i]["max_score"] = max(rows[i]["max_score"], nxt[i]["score"])
            if nxt[i]["done"]:
                active[i] = False
                rows[i]["termination_reason"] = "done"
                rows[i]["success"] = bool(nxt[i]["score"] >= 100)
                rows[i]["seed_won"] = bool(nxt[i]["score"] > 0)
                rows[i]["wrong_focus_failure"] = bool(nxt[i]["score"] < 0)
        current = nxt
        logging.info(
            "round %d step %d | active %d/%d | successes %d",
            round_index,
            step_idx,
            sum(active),
            n,
            sum((row["success"] for row in rows)),
        )
    for row in rows:
        row["num_steps"] = len(row["steps"])
        row["progress"] = max(row["final_score"], 0) / 100.0
    return rows


def summarize(
    rows: List[Dict[str, Any]], rounds: int, manifest_size: int
) -> Dict[str, Any]:
    by_round: Dict[int, List[Dict[str, Any]]] = {}
    for row in rows:
        by_round.setdefault(row["round"], []).append(row)
    round_summaries = []
    for r in sorted(by_round):
        group = by_round[r]
        round_summaries.append(
            {
                "round": r,
                "episodes": len(group),
                "successes": sum((row["success"] for row in group)),
                "success_rate": float(np.mean([row["success"] for row in group])),
                "seed_won": sum((row["seed_won"] for row in group)),
                "mean_progress": float(np.mean([row["progress"] for row in group])),
                "mean_final_score": float(
                    np.mean([row["final_score"] for row in group])
                ),
                "wrong_focus_failures": sum(
                    (row["wrong_focus_failure"] for row in group)
                ),
                "max_step_terminations": sum(
                    (row["termination_reason"] == "max_steps" for row in group)
                ),
            }
        )
    families: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        entry = families.setdefault(
            row["task_name"],
            {"episodes": 0, "successes": 0, "progress_sum": 0.0, "wrong_focus": 0},
        )
        entry["episodes"] += 1
        entry["successes"] += int(row["success"])
        entry["progress_sum"] += row["progress"]
        entry["wrong_focus"] += int(row["wrong_focus_failure"])
    for entry in families.values():
        entry["success_rate"] = entry["successes"] / entry["episodes"]
        entry["mean_progress"] = entry["progress_sum"] / entry["episodes"]
        del entry["progress_sum"]
    total_steps = sum((row["num_steps"] for row in rows))
    return {
        "episodes": len(rows),
        "expected_episodes": rounds * manifest_size,
        "successes": sum((row["success"] for row in rows)),
        "success_rate": float(np.mean([row["success"] for row in rows]))
        if rows
        else 0.0,
        "seed_won": sum((row["seed_won"] for row in rows)),
        "mean_progress": float(np.mean([row["progress"] for row in rows]))
        if rows
        else 0.0,
        "task_family_macro_success": float(
            np.mean([f["success_rate"] for f in families.values()])
        )
        if families
        else 0.0,
        "wrong_focus_failures": sum((row["wrong_focus_failure"] for row in rows)),
        "max_step_terminations": sum(
            (row["termination_reason"] == "max_steps" for row in rows)
        ),
        "total_steps": total_steps,
        "api_error_steps": sum((row["api_error_steps"] for row in rows)),
        "format_valid_rate": sum((row["format_valid_steps"] for row in rows))
        / total_steps
        if total_steps
        else 0.0,
        "rounds": round_summaries,
        "families": families,
    }


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    manifest, manifest_sha = load_manifest(args.manifest)
    if manifest.get("preset") != args.preset:
        raise SystemExit(
            f"manifest preset {manifest.get('preset')!r} does not match --preset {args.preset!r}"
        )
    if args.max_steps <= 0 or args.rounds <= 0:
        raise SystemExit("--max-steps and --rounds must be positive")
    if args.history_length < 0:
        raise SystemExit("--history-length must be -1, 0, or positive")
    out_dir = Path(args.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(
            f"refusing to write into a nonempty output directory: {out_dir}"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    context_text, context_provenance = load_context(
        args.context_file or None, args.context_placement
    )
    digest: Optional[Dict[str, Any]] = None
    if args.context_router != "none":
        if context_text or not args.experience:
            raise SystemExit(
                "--context-router requires --experience and no --context-file"
            )
        digest, context_provenance = load_digest(args.experience)
        context_provenance["variant"] = args.context_variant
        context_provenance["placement"] = "user_suffix"
    elif args.experience:
        raise SystemExit("--experience requires --context-router")
    episodes = manifest["episodes"]
    env_num = args.env_num or len(episodes)
    if env_num <= 0 or env_num > len(episodes):
        raise SystemExit("--env-num must be in [1, manifest size]")
    request_workers = args.request_workers or env_num
    base_url = (
        args.base_url or os.environ.get("OPENAI_BASE_URL") or "http://127.0.0.1:8000/v1"
    )
    api_key = args.api_key or os.environ.get("OPENAI_API_KEY") or "EMPTY"
    model_name = (
        args.model_name or os.environ.get("OPENAI_MODEL") or "local-sciworld-model"
    )
    extra_body = resolve_extra_body(args.extra_body_json)
    agent_kwargs = dict(
        base_url=base_url,
        api_key=api_key,
        model_name=model_name,
        temperature=args.temperature,
        max_completion_tokens=args.max_completion_tokens,
        timeout=args.timeout,
        retries=args.retries,
        retry_delay=args.retry_delay,
        fallback_action=args.fallback_action,
        extra_body=extra_body,
    )
    if digest is not None:
        agent = ScienceWorldTeacher(
            digest=digest, variant=args.context_variant, **agent_kwargs
        )
    elif context_text:
        agent = ContextAgent(
            context=context_text,
            context_placement=args.context_placement,
            **agent_kwargs,
        )
    else:
        agent = LocalOpenAIAgent(**agent_kwargs)
    started = time.time()
    env = SciWorldFixedEnv(
        env_num,
        env_step_limit=int(manifest.get("env_step_limit", args.max_steps)),
        jar_path=args.jar_path,
    )
    traces_path = out_dir / "traces.jsonl"
    all_rows: List[Dict[str, Any]] = []
    try:
        with traces_path.open("w", encoding="utf-8") as handle:
            for round_index in range(args.rounds):
                for start in range(0, len(episodes), env_num):
                    chunk = episodes[start : start + env_num]
                    rows = run_chunk(
                        env=env,
                        agent=agent,
                        episodes=chunk,
                        round_index=round_index,
                        args=args,
                        request_workers=request_workers,
                    )
                    for row in rows:
                        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    handle.flush()
                    all_rows.extend(rows)
                    logging.info(
                        "round %d chunk %d-%d done | cumulative successes %d/%d",
                        round_index,
                        start,
                        start + len(chunk),
                        sum((r["success"] for r in all_rows)),
                        len(all_rows),
                    )
    finally:
        env.close()
    summary = summarize(all_rows, args.rounds, len(episodes))
    summary["elapsed_seconds"] = time.time() - started
    keys = [row["episode_key"] for row in all_rows]
    checks = {
        "complete_coverage": len(all_rows) == args.rounds * len(episodes),
        "unique_identities": len(set(keys)) == len(keys),
        "zero_api_error_fallback": summary["api_error_steps"] == 0,
    }
    summary["checks"] = checks
    summary["valid"] = all(checks.values())
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    contract = {
        "recipe": args.recipe,
        "benchmark": "sciworld",
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "manifest": str(Path(args.manifest).resolve()),
        "manifest_sha256": manifest_sha,
        "manifest_split": manifest.get("split"),
        "manifest_size": len(episodes),
        "scienceworld_version": manifest.get("scienceworld_version"),
        "preset": args.preset,
        "policy": args.policy,
        "model_name": model_name,
        "model_path": os.environ.get("MODEL_PATH"),
        "base_url": base_url if args.policy == "model" else None,
        "rounds": args.rounds,
        "env_num": env_num,
        "max_steps": args.max_steps,
        "history_length": args.history_length,
        "history_representation": "observation_and_projected_action_in_single_user_message",
        "server_max_model_len": os.environ.get("MAX_MODEL_LEN"),
        "seed": args.seed,
        "temperature": args.temperature,
        "max_completion_tokens": args.max_completion_tokens,
        "request_workers": request_workers,
        "extra_body": extra_body,
        "prompt_template_sha256": sha256_text(SCIWORLD_TEMPLATE),
        "prompt_template_no_history_sha256": sha256_text(SCIWORLD_TEMPLATE_NO_HIS),
        "experience_context": context_provenance,
        "evaluation_time_assistance": bool(context_text) or digest is not None,
        "environment_queries_beyond_logged_interaction": 0,
        "traces": str(traces_path),
        "traces_sha256": sha256_file(traces_path),
        "summary_sha256": sha256_file(out_dir / "summary.json"),
        "checks": checks,
        "valid": summary["valid"],
    }
    (out_dir / "run_contract.json").write_text(
        json.dumps(contract, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    logging.info(
        "SCIWORLD %s: %d/%d successes (%.2f%%), mean progress %.4f, api errors %d, valid=%s",
        args.policy,
        summary["successes"],
        summary["episodes"],
        100.0 * summary["success_rate"],
        summary["mean_progress"],
        summary["api_error_steps"],
        summary["valid"],
    )
    if not summary["valid"]:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
