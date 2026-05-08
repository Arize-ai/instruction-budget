"""Run Opus 4.7 at N=5000 with the moderation-clean 5000-vocab. Single seed."""

from __future__ import annotations

import asyncio
import random
import sys
import traceback
from pathlib import Path

from src.arize_setup import init_tracing
from src.runner import run_one

REPO_ROOT = Path(__file__).resolve().parent.parent
CLEAN_VOCAB = REPO_ROOT / "data" / "vocabulary_clean.txt"


async def main() -> None:
    vocab = [w.strip() for w in CLEAN_VOCAB.read_text().splitlines() if w.strip()]
    print(f"clean vocab size: {len(vocab)}", flush=True)
    if len(vocab) < 5000:
        sys.exit(f"need 5000 terms, vocab has {len(vocab)}")

    rng = random.Random(20260505)
    keywords = rng.sample(vocab, 5000)
    print(f"sampled 5000 keywords (seed=20260505)", flush=True)
    print(f"  first 5: {keywords[:5]}", flush=True)
    print(f"  last 5: {keywords[-5:]}", flush=True)

    init_tracing()
    print(f"\nrunning Opus 4.7 at N=5000 with clean vocab…", flush=True)

    try:
        result = await run_one(
            "claude-opus-4-7",
            5000,
            900,  # seed_idx 900 — distinct from any future actual seeds
            keywords,
            vocab="clean",
            max_tokens=64000,
        )
    except Exception:
        traceback.print_exc()
        sys.exit(1)

    print()
    print(f"finish_reason: {result['finish_reason']}", flush=True)
    print(f"output_tokens: {result['output_tokens']}", flush=True)
    print(f"response: {len(result['response']):,} chars", flush=True)
    print(f"accuracy: {result['accuracy']:.1%}", flush=True)
    print(f"latency: {result['latency_s']:.0f}s", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
