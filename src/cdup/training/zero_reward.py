"""Zero task reward for environment-free OPD on recorded prefixes."""

from __future__ import annotations

from typing import Any


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict[str, Any] | None = None,
) -> float:
    """Return no outcome signal; teacher token log-probabilities drive OPD."""
    del data_source, solution_str, ground_truth, extra_info
    return 0.0
