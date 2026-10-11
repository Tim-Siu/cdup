"""Export anonymous deployment episodes and run the paper's stage-segmentation agent."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from .io import read_jsonl, sha256, write_json, write_jsonl


def unpack_observation(text):
    """Extract the current view mechanically, without recognizing stages."""
    marker = "current observation is: "
    if marker not in text:
        return text, None
    segment = text.rsplit(marker, 1)[1]
    boundary = "\nYour admissible actions of the current situation are: "
    if boundary not in segment:
        raise ValueError("Unrecognized observation renderer")
    observation, rest = segment.split(boundary, 1)
    return observation.strip(), rest.split("\n", 1)[0].strip()


def export_episodes(paths, benchmark, out, seed=17):
    """Keep all transitions, omitting identities, reasoning, labels and outcomes."""
    if benchmark not in ("webshop", "scienceworld"):
        raise ValueError("Stage segmentation is used only for WebShop and ScienceWorld")
    out = Path(out)
    records, mapping, sources = [], [], []
    for source_index, path in enumerate(paths):
        path = Path(path)
        sources.append({"source_index": source_index, "sha256": sha256(path)})
        for row_index, episode in enumerate(read_jsonl(path)):
            eid = f"e{len(records):05d}"
            steps = []
            for i, step in enumerate(episode["steps"]):
                if benchmark == "webshop":
                    observation, actions = unpack_observation(step["observation"])
                    feedback, _ = unpack_observation(step["next_observation"])
                    action = step["executed_action"]
                else:
                    observation, actions = (
                        step["observation"],
                        step["available_actions"],
                    )
                    feedback, action = (
                        step["next_observation"],
                        step["projected_action"],
                    )
                steps.append(
                    dict(
                        step_index=i,
                        observation=observation,
                        available_actions=actions,
                        action=action,
                        feedback=feedback,
                        reward=step["reward"],
                    )
                )
            if not steps:
                raise ValueError("Empty deployment episode")
            task = episode["task" if benchmark == "webshop" else "task_description"]
            record = dict(episode_id=eid, task=task, steps=steps)
            text = re.sub(
                r"webshop|scienceworld|sciworld",
                "Environment",
                json.dumps(record, ensure_ascii=False),
                flags=re.I,
            )
            if re.search(r"qwen|llama-3", text, re.I):
                raise ValueError("Model identity remains in exported evidence")
            records.append(json.loads(text))
            mapping.append(
                dict(episode_id=eid, source_index=source_index, row_index=row_index)
            )
    if not records:
        raise ValueError("No deployment episodes supplied")
    records.sort(
        key=lambda row: hashlib.sha256(
            f"{seed}:{row['episode_id']}".encode()
        ).hexdigest()
    )
    out.mkdir(parents=True, exist_ok=False)
    write_jsonl(out / "episodes.jsonl", records)
    write_json(out / "mapping.json", mapping)
    write_json(
        out / "manifest.json",
        dict(
            sources=sources,
            seed=seed,
            episodes=len(records),
            steps=sum(len(row["steps"]) for row in records),
            data_sha256=sha256(out / "episodes.jsonl"),
        ),
    )


def discovery_command(workspace, model, executable="codex"):
    """The retained run's isolation options; unsupported options must fail."""
    return [
        executable,
        "exec",
        "--ignore-user-config",
        "--ephemeral",
        "--skip-git-repo-check",
        "--json",
        "-m",
        model,
        "-c",
        'model_reasoning_effort="medium"',
        "-c",
        "project_doc_max_bytes=0",
        "-c",
        'web_search="disabled"',
        "-c",
        'approval_policy="never"',
        "--sandbox",
        "workspace-write",
        "--disable",
        "memories",
        "--disable",
        "multi_agent",
        "--disable",
        "apps",
        "--disable",
        "plugins",
        "--disable",
        "hooks",
        "--enable",
        "skip_host_skill_discovery",
        "-C",
        str(workspace),
        "-o",
        str(workspace / "output/final.md"),
        "-",
    ]


def run_discovery(episodes, prompt, out, *, model="gpt-5.6-sol", executable="codex"):
    """One fresh call, first answer retained; never import the generated code."""
    episodes, prompt, out = Path(episodes), Path(prompt), Path(out)
    records = read_jsonl(episodes)
    # Keep domain evidence restricted to the export contract even with a custom input.
    for record in records:
        if set(record) != {"episode_id", "task", "steps"}:
            raise ValueError("Use the anonymous episode export, not the original trajectories")
        for step in record["steps"]:
            if set(step) != {
                "step_index",
                "observation",
                "available_actions",
                "action",
                "feedback",
                "reward",
            }:
                raise ValueError("Unexpected fields in discovery evidence")
    prompt_bytes = prompt.read_bytes()
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(episodes, out / "episodes.jsonl")
    (out / "prompt.txt").write_bytes(prompt_bytes)
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("CODEX_THREAD", "CODEX_INTERNAL", "CODEX_ROLLOUT"))
    }
    manifest = dict(
        model=model,
        reasoning_effort="medium",
        data_sha256=sha256(out / "episodes.jsonl"),
        prompt_sha256=sha256(out / "prompt.txt"),
        episodes=len(records),
        steps=sum(len(r["steps"]) for r in records),
        started_at_utc=datetime.now(timezone.utc).isoformat(),
    )

    def save():
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    # Domain evidence lives outside the code repository. The provenance, mapping,
    # prompt templates, released classifiers and previous results are not copied in.
    with tempfile.TemporaryDirectory(prefix="stage-discovery-") as folder:
        workspace = Path(folder)
        (workspace / "input").mkdir()
        (workspace / "output").mkdir()
        shutil.copyfile(episodes, workspace / "input/episodes.jsonl")
        command = discovery_command(workspace, model, executable)
        manifest["command"] = command
        save()
        try:
            version = subprocess.run(
                [executable, "--version"],
                check=True,
                capture_output=True,
                text=True,
                env=env,
            )
            manifest["cli_version"] = version.stdout.strip()
            save()
            with (
                (out / "events.jsonl").open("wb") as events,
                (out / "stderr.log").open("wb") as errors,
            ):
                result = subprocess.run(
                    command,
                    input=prompt_bytes,
                    stdout=events,
                    stderr=errors,
                    cwd=workspace,
                    env=env,
                )
            manifest["exit_code"] = result.returncode
            manifest["input_unchanged"] = (
                sha256(workspace / "input/episodes.jsonl") == manifest["data_sha256"]
            )
            required = ("classifier.py", "report.md", "final.md")
            manifest["missing_outputs"] = [
                name for name in required if not (workspace / "output" / name).is_file()
            ]
            if (
                result.returncode
                or not manifest["input_unchanged"]
                or manifest["missing_outputs"]
            ):
                raise RuntimeError(
                    "Stage discovery failed; inspect the saved manifest and logs"
                )
        except BaseException as exc:
            manifest["error"] = str(exc)
            raise
        finally:
            shutil.copytree(
                workspace / "output",
                out / "result",
                ignore=shutil.ignore_patterns("__pycache__"),
            )
            manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
            save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="Export all deployment training episodes")
    export.add_argument(
        "--benchmark", choices=("webshop", "scienceworld"), required=True
    )
    export.add_argument("--trajectories", nargs="+", type=Path, required=True)
    export.add_argument("--out", type=Path, required=True)
    export.add_argument("--seed", type=int, default=17)
    run = commands.add_parser("run", help="Make one isolated stage-discovery call")
    run.add_argument("--episodes", type=Path, required=True)
    run.add_argument("--prompt", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--model", default="gpt-5.6-sol")
    run.add_argument("--executable", default="codex")
    args = parser.parse_args()
    if args.command == "export":
        export_episodes(args.trajectories, args.benchmark, args.out, args.seed)
    else:
        run_discovery(
            args.episodes,
            args.prompt,
            args.out,
            model=args.model,
            executable=args.executable,
        )


if __name__ == "__main__":
    main()
