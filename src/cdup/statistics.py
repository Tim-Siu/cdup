"""Paired exact tests over a complete common episode manifest."""

import math


def exact_binomial(wins, losses):
    n = wins + losses
    return (
        min(1.0, 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)
        if n
        else 1.0
    )


def compare(left, right, expected):
    def index(rows):
        result = {}
        for row in rows:
            key = row["episode_id"]
            if key in result:
                raise ValueError("Duplicate evaluation episode")
            if row.get("api_error"):
                raise ValueError("Evaluation contains an API error")
            if not isinstance(row["success"], bool) or not math.isfinite(row["score"]):
                raise ValueError("Invalid success or score")
            result[key] = row
        return result

    a, b = index(left), index(right)
    if set(a) != set(b) or len(a) != expected:
        raise ValueError("Incomplete or mismatched evaluation coverage")
    wins = sum(b[k]["success"] and not a[k]["success"] for k in a)
    losses = sum(a[k]["success"] and not b[k]["success"] for k in a)
    score_wins = sum(b[k]["score"] > a[k]["score"] for k in a)
    score_losses = sum(b[k]["score"] < a[k]["score"] for k in a)
    return dict(
        episodes=expected,
        success_wins=wins,
        success_losses=losses,
        mcnemar_p=exact_binomial(wins, losses),
        score_wins=score_wins,
        score_losses=score_losses,
        sign_p=exact_binomial(score_wins, score_losses),
        success_delta=sum(int(b[k]["success"]) - int(a[k]["success"]) for k in a)
        / expected,
        score_delta=sum(b[k]["score"] - a[k]["score"] for k in a) / expected,
    )
