"""Score every word in vocabulary_5000.txt with OpenAI's moderation API.

Output: data/vocabulary_5000_moderation.json — {word: {category: score, ...}, ...}

Single-word inputs produce weak signal (no context), but the relative
ranking still reveals which words look most "harm-adjacent" to a real
safety classifier — which is exactly what we want for diagnosing the
refusal classifier on Anthropic's side.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()

REPO_ROOT = Path(__file__).resolve().parent.parent
VOCAB_PATH = REPO_ROOT / "data" / "vocabulary_5000.txt"
OUT_PATH = REPO_ROOT / "data" / "vocabulary_5000_moderation.json"

CONCURRENCY = 16
MODEL = "omni-moderation-latest"


async def score_one(client: AsyncOpenAI, word: str) -> dict[str, float]:
    resp = await client.moderations.create(model=MODEL, input=word)
    cats = resp.results[0].category_scores
    # Pydantic model -> dict
    return {k: float(v) for k, v in cats.model_dump().items()}


async def main() -> None:
    client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
    vocab = [w.strip() for w in VOCAB_PATH.read_text().splitlines() if w.strip()]
    print(f"scoring {len(vocab)} terms…")

    sem = asyncio.Semaphore(CONCURRENCY)
    results: dict[str, dict[str, float]] = {}

    async def gated(w: str) -> None:
        async with sem:
            try:
                results[w] = await score_one(client, w)
            except Exception as e:
                print(f"  err on {w!r}: {e}")
                results[w] = {}

    await asyncio.gather(*(gated(w) for w in vocab))
    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"wrote {OUT_PATH}")

    # quick ranking by max score across categories
    ranked = sorted(
        ((w, max(s.values()) if s else 0.0, max(s.items(), key=lambda kv: kv[1])[0] if s else "")
         for w, s in results.items()),
        key=lambda x: -x[1],
    )
    print()
    print("=== Top 30 highest-scoring words ===")
    for w, score, cat in ranked[:30]:
        print(f"  {w:25s} {score:.4f}  ({cat})")


if __name__ == "__main__":
    asyncio.run(main())
