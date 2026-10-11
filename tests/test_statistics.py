import pytest
from cdup.statistics import compare, exact_binomial


def test_paired_success_and_score():
    a = [dict(episode_id=str(i), success=False, score=0.0) for i in range(8)]
    b = [dict(episode_id=str(i), success=True, score=1.0) for i in range(8)]
    result = compare(a, b, 8)
    assert result["mcnemar_p"] == 2 / 256
    assert result["sign_p"] == 2 / 256
    assert exact_binomial(0, 0) == 1


def test_missing_or_duplicate_episode_is_rejected():
    a = [dict(episode_id="a", success=True, score=1.0)]
    with pytest.raises(ValueError):
        compare(a, [], 1)
    with pytest.raises(ValueError):
        compare(a, a + a, 1)
