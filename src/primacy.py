"""Primacy/recency-ratio computation. Aligned with §5.7 of the plan and
ifscale-original/src/analysis.py:84.
"""

from __future__ import annotations

import math

from .grader import Status


def primacy_ratio(grading: dict[str, Status], ordered_keywords: list[str]) -> float:
    """Late-third error rate divided by early-third error rate.

    A value > 1 means later instructions are more likely to be violated.
    """
    n = len(ordered_keywords)
    if n < 3:
        return math.nan

    bucket = max(1, n // 3)
    early = ordered_keywords[:bucket]
    late = ordered_keywords[-bucket:]

    early_errors = sum(1 for k in early if grading[k] != "hit")
    late_errors = sum(1 for k in late if grading[k] != "hit")
    early_rate = early_errors / len(early)
    late_rate = late_errors / len(late)

    if early_rate == 0:
        return math.inf if late_rate > 0 else math.nan
    return late_rate / early_rate
