"""Per-keyword grading: hit | modification | omission.

Aligned with ifscale-original/src/analysis.py:_analyse_constraint, with
documented deviations (see IFSCALE_REPLICATION.md §5.6).
"""

from __future__ import annotations

import re
from typing import Literal

Status = Literal["hit", "modification", "omission"]


def extract_report_body(response: str) -> str:
    """Pull text inside <report>...</report> tags. Multiple blocks concatenate.
    Falls back to the full response if no tags are present.
    """
    matches = re.findall(r"<report>(.*?)</report>", response, re.DOTALL | re.IGNORECASE)
    if matches:
        return "\n".join(matches)
    return response


def grade_keyword(keyword: str, body_lower: str) -> Status:
    """Classify a single keyword against an already-lowercased report body."""
    kw = keyword.lower()

    # Exact match — word boundary regex (matches the original's analysis.py).
    if re.search(rf"\b{re.escape(kw)}\b", body_lower):
        return "hit"

    # Modification: ≥80% prefix (min 3 chars) appears as the start of a word.
    # The 3-char floor mirrors the original; without it, short terms like
    # ROI/ESG would accept any single-letter-prefix word as a modification.
    prefix_len = max(3, int(len(kw) * 0.8))
    prefix = kw[:prefix_len]
    if re.search(rf"\b{re.escape(prefix)}[a-z]*\b", body_lower):
        return "modification"

    return "omission"


def grade(report: str, required_keywords: list[str]) -> dict[str, Status]:
    """Grade every required keyword. Returns {keyword: status}."""
    body_lower = extract_report_body(report).lower()
    return {kw: grade_keyword(kw, body_lower) for kw in required_keywords}


def accuracy(grading: dict[str, Status]) -> float:
    """Fraction of keywords classified as 'hit'."""
    if not grading:
        return 0.0
    return sum(1 for s in grading.values() if s == "hit") / len(grading)


def error_breakdown(grading: dict[str, Status]) -> dict[str, float]:
    """Omission and modification rates as fractions of *errors* (not of total).

    Matches ifscale-original/src/analysis.py:_evaluate_row, where the original
    publishes percentages relative to total errors rather than total constraints.
    """
    counts = {"hit": 0, "modification": 0, "omission": 0}
    for s in grading.values():
        counts[s] += 1
    errors = counts["modification"] + counts["omission"]
    if errors == 0:
        return {"omission_rate": 0.0, "modification_rate": 0.0}
    return {
        "omission_rate": counts["omission"] / errors,
        "modification_rate": counts["modification"] / errors,
    }
