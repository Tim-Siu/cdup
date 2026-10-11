"""Fixed-budget, row-preserving visit allocations for CD, CDUP and ablations."""

from collections import Counter
import hashlib
import random


def _rank(value, seed, group):
    return hashlib.sha256(f"{seed}:{group}:{value}".encode()).digest()


def _validate(ids, total):
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("State IDs must be nonempty and unique")
    if not isinstance(total, int) or total < len(ids):
        raise ValueError("Budget must preserve every row")


def _spread(ids, indices, budget, counts, seed, group):
    quotient, remainder = divmod(budget, len(indices))
    for rank, index in enumerate(
        sorted(indices, key=lambda i: _rank(ids[i], seed, group))
    ):
        counts[index] = quotient + int(rank < remainder)


def uniform(ids, total, seed=17):
    _validate(ids, total)
    counts = [0] * len(ids)
    _spread(ids, list(range(len(ids))), total, counts, seed, "uniform")
    return counts


def upsample(ids, selected, total, ratio=8, seed=17):
    _validate(ids, total)
    if len(selected) != len(ids) or ratio < 1:
        raise ValueError("Invalid selection or ratio")
    yes = [i for i, flag in enumerate(selected) if flag]
    no = [i for i, flag in enumerate(selected) if not flag]
    if not yes or not no:
        return uniform(ids, total, seed)
    budget = round(total * ratio * len(yes) / (ratio * len(yes) + len(no)))
    budget = max(len(yes), min(budget, total - len(no)))
    counts = [0] * len(ids)
    _spread(ids, yes, budget, counts, seed, "decision")
    _spread(ids, no, total - budget, counts, seed, "other")
    return counts


def matched_random(ids, selected, counts, seed=17):
    _validate(ids, sum(counts))
    if len(counts) != len(ids) or len(selected) != len(ids) or min(counts) < 1:
        raise ValueError("Invalid counts or selection")
    yes = [i for i, flag in enumerate(selected) if flag]
    no = [i for i, flag in enumerate(selected) if not flag]
    if len(yes) > len(no):
        raise ValueError("Not enough non-bottleneck states for disjoint random control")
    rng = random.Random(seed)
    pseudo = rng.sample(no, len(yes))
    rng.shuffle(yes)
    result = list(counts)
    for src, dst in zip(yes, pseudo):
        result[src], result[dst] = counts[dst], counts[src]
    if Counter(result) != Counter(counts):
        raise AssertionError("Random control changed the visit multiset")
    return result


def loss_weights(uniform_counts, upsampled_counts):
    """Per-state loss weights that give uniform visits the upsampled total weight."""
    if len(uniform_counts) != len(upsampled_counts) or min(uniform_counts) < 1:
        raise ValueError("Invalid visit counts")
    if sum(uniform_counts) != sum(upsampled_counts):
        raise ValueError("Loss weighting needs allocations with equal total visits")
    return [b / a for a, b in zip(uniform_counts, upsampled_counts)]


def balanced(ids, stages, total, seed=17):
    _validate(ids, total)
    if len(ids) != len(stages) or any(s is None for s in stages):
        raise ValueError("Every balanced-sampling row needs a stage")
    groups = {}
    for index, stage in enumerate(stages):
        groups.setdefault(stage, []).append(index)
    remaining = {stage: len(indices) for stage, indices in groups.items()}
    budgets = {}
    budget = total
    while remaining:
        capped = [s for s, size in remaining.items() if size > budget / len(remaining)]
        if not capped:
            quotient, remainder = divmod(budget, len(remaining))
            for i, stage in enumerate(
                sorted(remaining, key=lambda s: _rank(s, seed, "stage"))
            ):
                budgets[stage] = quotient + int(i < remainder)
            break
        for stage in capped:
            budgets[stage] = remaining.pop(stage)
            budget -= budgets[stage]
    counts = [0] * len(ids)
    for stage, indices in groups.items():
        _spread(ids, indices, budgets[stage], counts, seed, stage)
    return counts


def bottleneck(reach, episodes, threshold=0.1):
    if episodes <= 0 or not 0 < threshold < 1:
        raise ValueError("Invalid episode count or reach threshold")
    if any(n < 0 or n > episodes for n in reach) or any(
        a < b for a, b in zip(reach, reach[1:])
    ):
        raise ValueError("Reach must be cumulative episode counts in stage order")
    return next((i for i, n in enumerate(reach) if n / episodes < threshold), None)
