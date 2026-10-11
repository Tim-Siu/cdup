"""Convert stored interactions to paper training and analysis formats."""

from pathlib import Path
from .data import state_id


def trajectory_targets(episodes):
    from .evaluation.webshop_prompt import webshop_projection_spark, MAX_OBS_CHARS

    targets = []
    for ep in episodes:
        for index, step in enumerate(ep["steps"]):
            prompt = step.get("prompt", step.get("observation", ""))
            response = step.get("model_response", "")
            if not prompt or not response or len(prompt) > MAX_OBS_CHARS:
                continue
            actions, valid, _, _ = webshop_projection_spark([response])
            if not valid[0] or actions[0] != step.get(
                "executed_action", step.get("projected_action")
            ):
                continue
            targets.append(
                dict(
                    state_id=state_id(ep, index),
                    prompt=prompt,
                    response=response,
                    weight=1.0,
                )
            )
    if not targets:
        raise ValueError("No valid teacher trajectory targets")
    return targets


def write_prefixes(rows, path):
    import pandas as pd

    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    data = []
    for i, row in enumerate(rows):
        teacher = row["teacher_messages"]
        student = [dict(role="user", content=row["prompt"])]
        if teacher == student:
            raise ValueError(
                "OPCD requires a separate experience-conditioned teacher prompt"
            )
        data.append(
            dict(
                data_source="cdup",
                prompt=student,
                teacher_prompt=teacher,
                ability="agent",
                reward_model=dict(style="rule", ground_truth=""),
                extra_info=dict(index=i, state_id=row["state_id"]),
            )
        )
    if not data:
        raise ValueError("Empty prefix dataset")
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(data).to_parquet(path, index=False)


def normalize_results(episodes):
    result = []
    for ep in episodes:
        if "episode_key" in ep:
            key = ep["episode_key"]
        elif "webshop_task_instance_id" in ep:
            key = f"{ep['webshop_task_instance_id']}:round-{ep['test_idx']}"
        else:
            key = f"seed={ep['seed']}:round={ep['round_idx']}:env={ep['env_idx']}"
        error = bool(ep.get("api_error_steps", 0)) or any(
            s.get("api_error") for s in ep["steps"]
        )
        success = ep["success"]
        score = ep.get("progress", ep.get("final_task_score", float(success)))
        row = dict(episode_id=key, success=success, score=float(score), api_error=error)
        if ep.get("goal_manifest_sha256"):
            row["manifest_sha256"] = ep["goal_manifest_sha256"]
        result.append(row)
    return result
