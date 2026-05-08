"""LLM-as-judge coherence scoring. Uses Claude Opus 4.7 with the verbatim
rubric from the original paper (see plan §4.5 and §5.5).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass

from anthropic import AsyncAnthropic

from .prompts import COHERENCE_RUBRIC

JUDGE_MODEL = "claude-opus-4-7"


@dataclass
class CoherenceResult:
    score: int
    reasoning: str
    raw_response: str


_client: AsyncAnthropic | None = None


def _get_client() -> AsyncAnthropic:
    global _client
    if _client is None:
        _client = AsyncAnthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    return _client


def _parse_response(raw: str) -> tuple[int, str]:
    # Models sometimes wrap JSON in markdown fences or extra prose.
    match = re.search(r"\{.*?\}", raw, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object in coherence judge response: {raw!r}")
    obj = json.loads(match.group(0))
    return int(obj["coherence_score"]), str(obj.get("coherence_score_reasoning", ""))


async def score_coherence(report: str) -> CoherenceResult:
    """Run Claude Opus 4.7 against the report.

    Opus 4.7 deprecated explicit temperature; we omit it. Default thinking
    (adaptive) is fine for a judge — short JSON output, low effort suffices.
    """
    client = _get_client()
    msg = await client.messages.create(
        model=JUDGE_MODEL,
        max_tokens=2048,
        system=COHERENCE_RUBRIC,
        messages=[{"role": "user", "content": report}],
    )
    raw = "".join(b.text for b in msg.content if getattr(b, "type", None) == "text")
    score, reasoning = _parse_response(raw)
    return CoherenceResult(score=score, reasoning=reasoning, raw_response=raw)
