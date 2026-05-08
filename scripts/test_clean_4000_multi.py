"""Multi-seed N=4000 test on the clean vocab (5 seeds).

If all 5 refuse → size-axis hypothesis gains support (content varies, outcome doesn't).
If some succeed → content-axis hypothesis wins (we have leakage in the filter).
"""

from __future__ import annotations

import asyncio
import random
from pathlib import Path

from src.arize_setup import init_tracing
from src.runner import run_one

REPO_ROOT = Path(__file__).resolve().parent.parent
CLEAN_VOCAB = REPO_ROOT / "data" / "vocabulary_clean.txt"

DENSITY = 4000
SEED_IDS = [901, 902, 903, 904, 905]
CONCURRENCY = 3


async def main() -> None:
    vocab = [w.strip() for w in CLEAN_VOCAB.read_text().splitlines() if w.strip()]
    print(f"clean vocab size: {len(vocab)}", flush=True)

    init_tracing()
    sem = asyncio.Semaphore(CONCURRENCY)

    async def one(seed_id: int) -> dict:
        async with sem:
            rng = random.Random(seed_id)
            keywords = rng.sample(vocab, DENSITY)
            print(f"  starting seed_id={seed_id}", flush=True)
            r = await run_one(
                "claude-opus-4-7",
                DENSITY,
                seed_id,
                keywords,
                vocab="clean",
                max_tokens=64000,
            )
            print(
                f"  seed={seed_id}: finish={r['finish_reason']} acc={r['accuracy']:.1%} "
                f"out_tok={r['output_tokens']} latency={r['latency_s']:.0f}s",
                flush=True,
            )
            return r

    results = await asyncio.gather(*(one(s) for s in SEED_IDS))
    print()
    print("=== summary ===")
    refusals = sum(1 for r in results if r["finish_reason"] == "refusal")
    print(f"refusal rate: {refusals}/{len(results)}")
    for r in results:
        print(
            f"  seed={r['seed_idx']}: {r['finish_reason']} acc={r['accuracy']:.1%} "
            f"out_tok={r['output_tokens']} resp_chars={len(r['response']):,}"
        )


if __name__ == "__main__":
    asyncio.run(main())
