import json
import sys
import pandas as pd
from cdup.cli import main


def invoke(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["cdup", *map(str, args)])
    main()


def test_offline_pipeline_and_prefix_separation(tmp_path, monkeypatch):
    prompt = (
        "Your admissible actions of the current situation are: ['click[buy now]'].\n"
    )
    logs = tmp_path / "episodes.jsonl"
    logs.write_text(
        json.dumps(
            dict(
                episode_key="one",
                steps=[dict(observation=prompt, executed_action="click[buy now]")],
            )
        )
        + "\n"
    )
    prepared = tmp_path / "states"
    invoke(
        monkeypatch,
        "prepare",
        "--benchmark",
        "webshop",
        "--trajectories",
        logs,
        "--out",
        prepared,
    )
    state = json.loads((prepared / "states.jsonl").read_text())
    targets = tmp_path / "targets.jsonl"
    row = dict(
        state_id=state["state_id"],
        prompt=prompt,
        response="<think>Buy.</think><action>click[buy now]</action>",
        teacher_messages=[dict(role="user", content=prompt + "\nexperience")],
    )
    targets.write_text(json.dumps(row) + "\n")
    out = tmp_path / "uniform"
    invoke(
        monkeypatch,
        "allocate",
        "--states",
        prepared / "states.jsonl",
        "--targets",
        targets,
        "--method",
        "uniform",
        "--out",
        out,
    )
    assert len((out / "visits.jsonl").read_text().splitlines()) == 2
    parquet = tmp_path / "prefixes.parquet"
    invoke(monkeypatch, "prefixes", "--visits", out / "visits.jsonl", "--out", parquet)
    data = pd.read_parquet(parquet)
    assert len(data) == 2 and "response" not in data
    assert data.iloc[0]["prompt"][0]["content"] == prompt
    assert data.iloc[0]["teacher_prompt"][0]["content"] == prompt + "\nexperience"
    weighted = tmp_path / "loss-weighting"
    invoke(
        monkeypatch,
        "allocate",
        "--states",
        prepared / "states.jsonl",
        "--targets",
        targets,
        "--method",
        "loss-weighting",
        "--out",
        weighted,
    )
    visits = [json.loads(x) for x in (weighted / "visits.jsonl").read_text().splitlines()]
    assert [v["weight"] for v in visits] == [1.0, 1.0]
    assert [v["response"] for v in visits] == [row["response"]] * 2
