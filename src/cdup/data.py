"""Turn complete deployment trajectories into ordinary steps and stage censuses."""

from collections import Counter
import re
from .stages import scienceworld, webshop
from .sampling import bottleneck

CLASSIFIERS = {"webshop": webshop, "scienceworld": scienceworld}


def step_id(episode, step):
    if "episode_key" in episode:
        return f"{episode['episode_key']}:s{step}"
    if "webshop_task_instance_id" in episode:
        return f"{episode['webshop_task_instance_id']}|attempt={episode['test_idx']}|step={step + 1}"
    if "round_idx" in episode:
        game = episode["initial_info"]["extra.gamefile"].replace("\\", "/")
        marker = "/json_2.1.1/"
        if marker in game:
            game = "json_2.1.1/" + game.split(marker, 1)[1]
        return f"seed={episode['seed']}|round={episode['round_idx']}|env={episode['env_idx']}|game={game}|step={step + 1}"
    return f"{episode.get('test_idx', 0)}:{episode.get('env_idx', 0)}:s{step}"


def normalized_step(step, index, benchmark=None):
    prompt = step.get("prompt", step.get("observation", ""))
    event = dict(
        step_index=index,
        observation=step.get("observation", prompt),
        available_actions=step.get(
            "available_actions", step.get("admissible_actions", [])
        ),
        action=step.get("projected_action", step.get("executed_action", "")),
        feedback=step.get("next_observation", ""),
        reward=step.get("reward", 0),
    )
    if benchmark == "webshop":
        event["available_actions"] = webshop.actions_from_prompt(prompt)
        match = re.search(
            r"your current observation is:\s*(.*?)\nYour admissible actions",
            prompt,
            re.I | re.S,
        )
        event["observation"] = match[1] if match else prompt
    return event


def _stage_labels(episode, benchmark):
    """Stage of every decision step and the furthest stage the episode reached."""
    steps = episode["steps"]
    if benchmark == "alfworld":
        return [{"stage": "interaction"} for _ in steps], "household", ("interaction",), 0
    classifier = CLASSIFIERS[benchmark]
    task = episode.get("task_description", episode.get("task", ""))
    labels, history, reached = [], [], []
    for i, step in enumerate(steps):
        event = normalized_step(step, i, benchmark)
        label = classifier.classify_prefix(
            task, event["observation"], event["available_actions"], history
        )
        labels.append(label)
        reached.append(label["stage"])
        history.append(event)
        # Stages entered by an action count toward reach, including the final one.
        reached.append(classifier.action_stage(task, history))
    family = labels[0]["family"]
    if any(x["family"] != family for x in labels):
        raise ValueError("Task family changed within an episode")
    order = classifier.STAGE_ORDERS[family]
    furthest = max((order.index(x) for x in reached if x is not None), default=-1)
    return labels, family, order, furthest


def prepare(episodes, benchmark, *, threshold=0.1):
    """Census uses every episode, independently of later target retention."""
    rows, counts, denominators, orders = [], {}, Counter(), {}
    classifier = CLASSIFIERS.get(benchmark)
    balanced_stages = getattr(classifier, "BALANCED_STAGES", {})
    for ep in episodes:
        steps = ep["steps"]
        if not steps:
            raise ValueError("Empty episode")
        labels, family, order, furthest = _stage_labels(ep, benchmark)
        orders[family] = list(order)
        denominators[family] += 1
        counts.setdefault(family, [0] * len(order))
        for j in range(len(order)):
            counts[family][j] += int(furthest >= j)
        prefix = []
        for i, (step, label) in enumerate(zip(steps, labels)):
            prompt = step["prompt"] if "prompt" in step else step["observation"]
            rows.append(
                dict(
                    step_id=step_id(ep, i),
                    prompt=prompt,
                    family=family,
                    stage=label["stage"],
                    balanced_stage=balanced_stages.get(label["stage"], label["stage"]),
                    prefix=list(prefix),
                    available_actions=step.get(
                        "available_actions", step.get("admissible_actions", [])
                    ),
                )
            )
            prefix.append(
                {
                    k: step.get(k, "" if k != "reward" else 0)
                    for k in (
                        "observation",
                        "projected_action",
                        "next_observation",
                        "reward",
                    )
                }
            )
    ids = [s["step_id"] for s in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(
            "Duplicate step IDs across trajectories; assign unique episode_key values"
        )
    cutoffs = {f: bottleneck(counts[f], denominators[f], threshold) for f in orders}
    for family, leader in getattr(classifier, "FOLLOWS", {}).items():
        if family in cutoffs:
            lead = cutoffs.get(leader)
            stage = orders[leader][lead] if lead is not None else None
            cutoffs[family] = (
                orders[family].index(stage) if stage in orders[family] else None
            )
    for row in rows:
        cutoff, order = cutoffs[row["family"]], orders[row["family"]]
        row["bottleneck"] = (
            cutoff is not None
            and row["stage"] is not None
            and order.index(row["stage"]) >= cutoff
        )
    report = {
        f: dict(
            stages=orders[f],
            episodes=denominators[f],
            reach=counts[f],
            bottleneck=cutoffs[f],
        )
        for f in orders
    }
    return rows, report


def sample_steps(rows, count, seed=17):
    """One hashed step per episode, then a global uniform hash sample."""
    import hashlib

    def rank(row):
        return hashlib.sha256(f"{seed}|{row['step_id']}".encode()).digest()

    groups = {}
    for row in rows:
        key = (
            row["step_id"].rsplit("|step=", 1)[0]
            if "|step=" in row["step_id"]
            else row["step_id"].rsplit(":s", 1)[0]
        )
        groups.setdefault(key, []).append(row)
    if not len(groups) <= count <= len(rows):
        raise ValueError("Sample budget cannot cover every episode")
    coverage = [min(rows, key=rank) for _, rows in sorted(groups.items())]
    selected = {s["step_id"] for s in coverage}
    remainder = sorted((s for s in rows if s["step_id"] not in selected), key=rank)
    return sorted(
        coverage + remainder[: count - len(coverage)], key=lambda s: s["step_id"]
    )
