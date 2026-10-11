"""Environment-free data preparation and analysis commands."""

import argparse
import json
import math
from pathlib import Path
from .io import read_jsonl, write_jsonl, write_json, sha256


def main():
    parser = argparse.ArgumentParser(prog="cdup")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser(
        "prepare", help="Census complete trajectories and export ordinary states"
    )
    p.add_argument("--trajectories", nargs="+", required=True)
    p.add_argument(
        "--benchmark", choices=("alfworld", "webshop", "scienceworld"), required=True
    )
    p.add_argument("--sample-count", type=int)
    p.add_argument("--sampling-seed", type=int, default=17)
    p.add_argument("--threshold", type=float, default=0.1)
    p.add_argument("--out", required=True)
    p = commands.add_parser(
        "experience", help="Build ScienceWorld experience from training trajectories"
    )
    p.add_argument("--trajectories", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p = commands.add_parser("label", help="Generate targets without executing them")
    p.add_argument("--states", required=True)
    p.add_argument(
        "--benchmark", choices=("alfworld", "webshop", "scienceworld"), required=True
    )
    p.add_argument("--model", choices=("qwen", "llama"), required=True)
    p.add_argument("--experience")
    p.add_argument("--base-url", required=True)
    p.add_argument("--model-name", required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--external-teacher", action="store_true")
    p.add_argument("--out", required=True)
    p = commands.add_parser(
        "allocate", help="Allocate training visits over a shared retained target pool"
    )
    p.add_argument("--states", required=True)
    p.add_argument("--targets", required=True)
    p.add_argument(
        "--method",
        choices=("uniform", "cdup", "random", "loss-weighting", "balanced"),
        required=True,
    )
    p.add_argument("--ratio", type=int, default=8)
    p.add_argument("--visits-per-row", type=int, default=2)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--out", required=True)
    p = commands.add_parser(
        "prefixes", help="Write OPCD parquet from visits with teacher messages"
    )
    p.add_argument("--visits", required=True)
    p.add_argument("--out", required=True)
    p = commands.add_parser(
        "compare", help="Paired tests on episode_id/success/score JSONL"
    )
    p.add_argument("--base", required=True)
    p.add_argument("--treatment", required=True)
    p.add_argument("--episodes", type=int, required=True)
    p.add_argument("--out", required=True)
    p = commands.add_parser(
        "trajectory-targets", help="Import WebShop teacher-trajectory responses"
    )
    p.add_argument("--trajectories", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p = commands.add_parser(
        "state-prefixes",
        help="ALFWorld OPCD prefixes on every sampled deployment state",
    )
    p.add_argument("--states", required=True)
    p.add_argument("--benchmark", choices=("alfworld",), required=True)
    p.add_argument("--model", choices=("qwen", "llama"), required=True)
    p.add_argument("--out", required=True)
    p = commands.add_parser(
        "normalize-results", help="Convert evaluator traces for paired statistics"
    )
    p.add_argument("--trajectories", nargs="+", required=True)
    p.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    if args.command == "prepare":
        from .data import prepare

        episodes = [e for p in args.trajectories for e in read_jsonl(p)]
        states, report = prepare(
            episodes,
            args.benchmark,
            threshold=args.threshold,
        )
        if args.sample_count:
            from .data import sample_states

            states = sample_states(states, args.sample_count, args.sampling_seed)
        write_jsonl(out / "states.jsonl", states)
        write_json(
            out / "census.json",
            dict(families=report, source_sha256=[sha256(p) for p in args.trajectories]),
        )
    elif args.command == "experience":
        from .contexts.scienceworld import build_digest

        write_json(out, build_digest([Path(p) for p in args.trajectories]))
    elif args.command == "label":
        from .label import generate

        digest = (
            json.loads(Path(args.experience).read_text()) if args.experience else None
        )
        if out.exists():
            raise FileExistsError(out)
        rows = generate(
            read_jsonl(args.states),
            args.benchmark,
            args.model,
            base_url=args.base_url,
            model_name=args.model_name,
            digest=digest,
            workers=args.workers,
            external_teacher=args.external_teacher,
        )
        write_jsonl(out / "responses.jsonl", rows)
        write_jsonl(
            out / "targets.jsonl",
            [
                {k: v for k, v in r.items() if k not in {"attempts", "accepted"}}
                for r in rows
                if r["accepted"]
            ],
        )
        write_json(
            out / "audit.json",
            dict(
                states=len(rows),
                retained=sum(r["accepted"] for r in rows),
                states_sha256=sha256(args.states),
                teacher_model=args.model_name,
                external_teacher=args.external_teacher,
            ),
        )
    elif args.command == "allocate":
        from .sampling import uniform, upsample, matched_random, balanced, loss_weights

        rows = read_jsonl(args.targets)
        state_rows = read_jsonl(args.states)
        by_id = {s["state_id"]: s for s in state_rows}
        if len(by_id) != len(state_rows):
            raise ValueError("Duplicate states")
        ids = [r["state_id"] for r in rows]
        states = [by_id[i] for i in ids]  # Missing joins fail closed.
        selected = [s["bottleneck"] for s in states]
        total = len(rows) * args.visits_per_row
        weights = [1.0] * len(rows)
        if args.method == "uniform":
            counts = uniform(ids, total, args.seed)
        elif args.method == "loss-weighting":
            # Keep the uniform visits and weight each state's loss by its
            # CDUP visits divided by its uniform visits.
            counts = uniform(ids, total, args.seed)
            weights = loss_weights(
                counts, upsample(ids, selected, total, args.ratio, args.seed)
            )
        elif args.method == "balanced":
            counts = balanced(
                ids, [s["balanced_stage"] for s in states], total, args.seed
            )
        else:
            counts = upsample(ids, selected, total, args.ratio, args.seed)
            if args.method == "random":
                counts = matched_random(ids, selected, counts, args.seed)
        write_jsonl(
            out / "visits.jsonl",
            (
                {**r, "weight": w}
                for r, n, w in zip(rows, counts, weights)
                for _ in range(n)
            ),
        )
        write_json(
            out / "allocation.json",
            dict(
                method=args.method,
                seed=args.seed,
                ratio=args.ratio,
                unique_rows=len(rows),
                total_visits=sum(counts),
                supervised_updates=math.ceil(total / 64),
                opcd_updates=total // 64,
                selected_rows=sum(selected),
                selected_visits=sum(n for n, s in zip(counts, selected) if s),
                selected_weight=sum(
                    n * w for n, w, s in zip(counts, weights, selected) if s
                ),
                targets_sha256=sha256(args.targets),
                states_sha256=sha256(args.states),
                counts=dict(zip(ids, counts)),
                weights=dict(zip(ids, weights)),
            ),
        )
    elif args.command == "prefixes":
        from .export import write_prefixes

        write_prefixes(read_jsonl(args.visits), out)
    elif args.command == "state-prefixes":
        from .export import write_prefixes
        from .contexts.api import teacher_candidates

        states = read_jsonl(args.states)
        rows = [
            dict(
                state_id=s["state_id"],
                prompt=s["prompt"],
                teacher_messages=teacher_candidates(
                    args.benchmark, args.model, s["prompt"]
                )[0]["messages"],
            )
            for s in states
        ]
        write_prefixes(rows, out)
    elif args.command == "trajectory-targets":
        from .export import trajectory_targets

        write_jsonl(
            out, trajectory_targets([e for p in args.trajectories for e in read_jsonl(p)])
        )
    elif args.command == "normalize-results":
        from .export import normalize_results

        write_jsonl(
            out, normalize_results([e for p in args.trajectories for e in read_jsonl(p)])
        )
    else:
        from .statistics import compare

        write_json(
            out,
            compare(read_jsonl(args.base), read_jsonl(args.treatment), args.episodes),
        )


if __name__ == "__main__":
    main()
