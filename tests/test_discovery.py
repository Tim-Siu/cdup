import json
from pathlib import Path
import subprocess

import pytest

from cdup.discovery import export_episodes, run_discovery
from cdup.io import read_jsonl, write_jsonl


def episode():
    return dict(
        task_description="ScienceWorld: find an object",
        success=True,
        model="hidden-model",
        teacher_target="hidden-target",
        steps=[
            dict(
                observation="A room",
                available_actions=["look around"],
                projected_action="look around",
                next_observation="A box",
                reward=0.5,
                reasoning="hidden-reasoning",
                stage="hidden-stage",
            )
        ],
    )


def test_export_removes_privileged_fields_and_preserves_transitions(tmp_path):
    source = tmp_path / "raw.jsonl"
    write_jsonl(source, [episode(), episode()])
    out = tmp_path / "export"
    export_episodes([source], "scienceworld", out)
    records = read_jsonl(out / "episodes.jsonl")
    assert len(records) == 2
    assert "hidden-" not in (out / "episodes.jsonl").read_text()
    assert records[0]["task"] == "Environment: find an object"
    assert records[0]["steps"][0] == dict(
        step_index=0,
        observation="A room",
        available_actions=["look around"],
        action="look around",
        feedback="A box",
        reward=0.5,
    )
    second = tmp_path / "second"
    export_episodes([source], "scienceworld", second)
    assert (second / "episodes.jsonl").read_bytes() == (
        out / "episodes.jsonl"
    ).read_bytes()
    with pytest.raises(FileExistsError):
        export_episodes([source], "scienceworld", out)


def test_webshop_export_excludes_prompt_history(tmp_path):
    prompt = (
        "Old reasoning. Your current observation is: WebShop results\n"
        "Your admissible actions of the current situation are: ['click[item]'].\n"
        "Respond with an action."
    )
    source = tmp_path / "raw.jsonl"
    write_jsonl(
        source,
        [
            dict(
                task="Buy an item",
                steps=[
                    dict(
                        observation=prompt,
                        next_observation="Done",
                        executed_action="click[item]",
                        reward=0,
                    )
                ],
            )
        ],
    )
    export_episodes([source], "webshop", tmp_path / "export")
    row = read_jsonl(tmp_path / "export/episodes.jsonl")[0]
    assert row["steps"][0]["observation"] == "Environment results"
    assert row["steps"][0]["available_actions"] == "['click[item]']."
    assert "Old reasoning" not in json.dumps(row)


@pytest.mark.parametrize("failure", [False, True])
def test_noninteractive_run_retains_first_result_and_failure(
    tmp_path, monkeypatch, failure
):
    source = tmp_path / "raw.jsonl"
    write_jsonl(source, [episode()])
    export_episodes([source], "scienceworld", tmp_path / "export")
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Read input/episodes.jsonl; write output/classifier.py")
    monkeypatch.setenv("CODEX_THREAD_ID", "must-not-inherit")
    calls = []

    def fake_run(command, **kwargs):
        assert "CODEX_THREAD_ID" not in kwargs["env"]
        if command[1:] == ["--version"]:
            return subprocess.CompletedProcess(command, 0, stdout="test-cli\n")
        calls.append(command)
        assert command[1] == "exec" and command[-1] == "-"
        assert "--ephemeral" in command and "--ignore-user-config" in command
        assert kwargs["input"] == prompt.read_bytes()
        workspace = Path(kwargs["cwd"])
        assert sorted(p.name for p in workspace.iterdir()) == ["input", "output"]
        assert list((workspace / "input").iterdir()) == [
            workspace / "input/episodes.jsonl"
        ]
        assert workspace == Path(command[command.index("-C") + 1])
        for name in ("classifier.py", "report.md", "final.md"):
            (workspace / "output" / name).write_text("first result")
        kwargs["stdout"].write(b'{"type":"test-event"}\n')
        return subprocess.CompletedProcess(command, 2 if failure else 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    out = tmp_path / "run"
    if failure:
        with pytest.raises(RuntimeError):
            run_discovery(tmp_path / "export/episodes.jsonl", prompt, out)
    else:
        run_discovery(tmp_path / "export/episodes.jsonl", prompt, out)
    assert len(calls) == 1
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["input_unchanged"]
    assert manifest["exit_code"] == (2 if failure else 0)
    assert manifest["missing_outputs"] == []
    assert (out / "result/classifier.py").read_text() == "first result"
    assert (out / "events.jsonl").read_text() == '{"type":"test-event"}\n'
    with pytest.raises(FileExistsError):
        run_discovery(tmp_path / "export/episodes.jsonl", prompt, out)
    assert len(calls) == 1


def test_runner_rejects_raw_outcomes_before_call(tmp_path):
    source = tmp_path / "raw.jsonl"
    write_jsonl(source, [episode()])
    with pytest.raises(ValueError, match="anonymous episode export"):
        run_discovery(source, tmp_path / "unused", tmp_path / "run")
    assert not (tmp_path / "run").exists()
