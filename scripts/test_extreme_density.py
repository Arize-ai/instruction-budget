"""Run GPT-5.5 and Gemini 3.1 Pro at densities 6000-10000 (huge vocab),
filling gaps so each (model, density) has at least 5 records."""

from __future__ import annotations

import asyncio
import random
import sys
import traceback
from collections import defaultdict
from pathlib import Path

from src.arize_setup import init_tracing
from src.runner import run_one

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "results" / "raw"
VOCAB_PATH = REPO_ROOT / "data" / "vocabulary_huge.txt"

MODELS = ["gpt-5.5", "gemini-3.1-pro-preview"]
DENSITIES = [6000, 7000, 8000, 9000, 10000]
TARGET = 5
SEED_BASE = 700
CONCURRENCY = 8


def count_existing(model: str, density: int) -> int:
    return len(list(RAW_DIR.glob(f"{model}__huge__{density}__*.json")))


async def main() -> None:
    vocab = [w.strip() for w in VOCAB_PATH.read_text().splitlines() if w.strip()]
    print(f"vocab size: {len(vocab)}", flush=True)

    todo: list[tuple[str, int, int]] = []
    for model in MODELS:
        for density in DENSITIES:
            have = count_existing(model, density)
            need = max(0, TARGET - have)
            print(f"  {model} N={density}: have {have}, need {need}", flush=True)
            for i in range(need):
                todo.append((model, density, SEED_BASE + i))

    if not todo:
        print("nothing to do")
        return
    print(f"\nscheduling {len(todo)} cells with concurrency={CONCURRENCY}", flush=True)

    init_tracing()
    sem = asyncio.Semaphore(CONCURRENCY)

    async def one(model: str, density: int, seed_idx: int) -> None:
        async with sem:
            rng = random.Random(seed_idx + density * 7919)
            keywords = rng.sample(vocab, density)
            try:
                r = await run_one(
                    model, density, seed_idx, keywords, vocab="huge", max_tokens=64000
                )
                print(
                    f"  ✓ {model} N={density} seed={seed_idx}: "
                    f"finish={r['finish_reason']} acc={r['accuracy']:.1%} "
                    f"out_tok={r['output_tokens']} latency={r['latency_s']:.0f}s",
                    flush=True,
                )
            except Exception:
                print(f"  ✗ {model} N={density} seed={seed_idx}", flush=True)
                traceback.print_exc()

    await asyncio.gather(*(one(*c) for c in todo))


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        sys.exit(1)
