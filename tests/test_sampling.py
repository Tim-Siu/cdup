from collections import Counter
import pytest
from cdup.sampling import (
    uniform,
    upsample,
    matched_random,
    balanced,
    bottleneck,
    loss_weights,
)


@pytest.mark.parametrize(
    "rows,selected,expected",
    [
        (9562, 53, 816),
        (3176, 29, 436),
        (13125, 384, 5100),
        (4058, 157, 1977),
        (16032, 50, 783),
    ],
)
def test_paper_budgets(rows, selected, expected):
    ids = [str(i) for i in range(rows)]
    flags = [i < selected for i in range(rows)]
    counts = upsample(ids, flags, 2 * rows)
    assert sum(counts) == 2 * rows
    assert min(counts) >= 1
    assert sum(counts[:selected]) == expected
    control = matched_random(ids, flags, counts)
    assert Counter(control) == Counter(counts)
    assert min(control) >= 1


@pytest.mark.parametrize(
    "rows,selected", [(9562, 53), (3176, 29), (13125, 384), (4058, 157)]
)
def test_loss_weighting_matches_cdup_totals(rows, selected):
    ids = [str(i) for i in range(rows)]
    flags = [i < selected for i in range(rows)]
    base = uniform(ids, 2 * rows)
    cdup = upsample(ids, flags, 2 * rows)
    weights = loss_weights(base, cdup)
    assert all(6 <= w <= 8 for w in weights[:selected])
    assert set(weights[selected:]) <= {0.5, 1.0}
    assert sum(n * w for n, w in zip(base, weights)) == 2 * rows
    assert sum(n * w for n, w in zip(base[:selected], weights)) == sum(cdup[:selected])


@pytest.mark.parametrize(
    "rows,selected,expected", [(16032, 50, 2918)]
)
def test_ratio_32_budgets(rows, selected, expected):
    ids = [str(i) for i in range(rows)]
    counts = upsample(ids, [i < selected for i in range(rows)], 2 * rows, ratio=32)
    assert sum(counts[:selected]) == expected


def test_empty_bottleneck_stays_uniform():
    assert upsample(["a", "b"], [False, False], 4) == [2, 2]
    assert bottleneck([100, 10], 100) is None
    assert bottleneck([100, 9], 100) == 1


def test_capped_balanced_sampling():
    ids = [str(i) for i in range(10)]
    labels = ["results_page"] * 8 + ["search", "product_page"]
    counts = balanced(ids, labels, 20)
    assert counts[:8] == [1] * 8
    assert counts[8:] == [6, 6]


def test_invalid_budget_and_duplicate_rows_fail():
    with pytest.raises(ValueError):
        uniform(["a", "b"], 1)
    with pytest.raises(ValueError):
        uniform(["a", "a"], 4)
    with pytest.raises(ValueError):
        bottleneck([5, 6], 10)
