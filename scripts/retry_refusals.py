"""Re-run any (model, vocab, density) cell that had refusals, until we have
TARGET_SUCCESSES non-refused seeds.

Refusals are partly stochastic — same density on the huge vocab can refuse
for one keyword draw and succeed on another. Once we accept that the
refusal classifier is a separate phenomenon (it's not capability-driven),
the cleanest way to characterize the underlying accuracy curve is to
discard refused attempts and keep drawing fresh keyword sets.

Original refused records are preserved (we want them — they document the
classifier behavior). Retries are saved with seed offsets +100/+200/...
so that rmaining gracefully:

  - seeds 0..4: canonical draws from samples_huge.json[N][0..4]
  - seeds 100..104: first retry batch (fresh rng draws)
  - seeds 200..204: second retry batch, etc.

Aggregation should pick the first TARGET_SUCCESSES non-refused records
per (model, vocab, density) sorted by seed_idx.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
from collections import defaultdict
from pathlib import Path

from src.aggregation import effective_finish_reason
from src.arize_setup import init_tracing
from src.runner import MODEL_REGISTRY, run_one
from src.sampling import UNIVERSES

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "results" / "raw"

DEFAULT_TARGET = 5
DEFAULT_MAX_RETRIES = 4  # at most 4 extra rounds of 5 seeds = 25 retry attempts per cell


def load_vocab(vocab_name: str) -> list[str]:
    universe = UNIVERSES[vocab_name]
    return [w.strip() for w in universe.vocab_path.read_text().splitlines() if w.strip()]


def scan_records(model: str, vocab: str, density: int) -> tuple[int, int]:
    """Return (n_total_records, n_successful_records) for a cell."""
    pat = f"{model}__{vocab}__{density}__*.json"
    total = 0
    success = 0
    for p in RAW_DIR.glob(pat):
        rec = json.loads(p.read_text())
        total += 1
        # A "success" is non-refused AND not output-budget-truncated. Truncation
        # produces a low-accuracy cell that's not a real capability signal.
        if effective_finish_reason(rec) != "refusal" and not rec.get("truncated"):
            success += 1
    return total, success


def next_seed_idx(model: str, vocab: str, density: int) -> int:
    """Find the next available seed_idx for a retry batch.

    Convention: 0..4 = canonical, 100..104 = retry round 1, 200..204 = round 2…
    Returns the next free retry batch's first seed_idx.
    """
    pat = f"{model}__{vocab}__{density}__*.json"
    used = set()
    for p in RAW_DIR.glob(pat):
        seed = int(p.stem.split("__")[3])
        used.add(seed)

    # find lowest round number not yet used
    for round_n in range(1, 100):
        first = round_n * 100
        if not any(s in used for s in range(first, first + 5)):
            return first
    raise RuntimeError(f"too many retry rounds used for {model}/{vocab}/{density}")


async def retry_cell(
    model: str,
    vocab: str,
    density: int,
    target: int,
    max_retries: int,
) -> None:
    """Drive retries for a single (model, vocab, density) until target met or capped."""
    cfg = MODEL_REGISTRY[model]
    vocab_words = load_vocab(vocab)
    rng = random.Random(20260507 + density + hash(model) % 10000)

    for retry_round in range(1, max_retries + 1):
        total, success = scan_records(model, vocab, density)
        if success >= target:
            return
        n_to_run = target - success
        seed_base = next_seed_idx(model, vocab, density)
        print(
            f"  [{model}/{vocab}/N={density}] success={success}/{target}, "
            f"retrying {n_to_run} cells with seed_idx {seed_base}..{seed_base + n_to_run - 1}",
            flush=True,
        )

        coros = []
        for i in range(n_to_run):
            keywords = rng.sample(vocab_words, density)
            seed_idx = seed_base + i
            # max_tokens=64000 matches the runner CLI default (the function-level
            # default of 8192 silently truncates anything past N≈250 on reasoning
            # models, masquerading as a low-accuracy "success").
            coros.append(run_one(model, density, seed_idx, keywords, vocab=vocab, max_tokens=64000))
        await asyncio.gather(*coros, return_exceptions=True)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", help="Restrict to one model")
    parser.add_argument("--vocab", default="huge")
    parser.add_argument("--target", type=int, default=DEFAULT_TARGET)
    parser.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES)
    parser.add_argument("--concurrency", type=int, default=4,
                        help="parallel cells (each cell runs target-success calls)")
    args = parser.parse_args()

    init_tracing()

    # Find all (model, vocab, density) cells with refusals
    needing_retry: dict[tuple[str, str, int], int] = {}
    for p in RAW_DIR.glob(f"*__{args.vocab}__*__*.json"):
        parts = p.stem.split("__")
        # filename: {model}__{vocab}__{density}__{seed}.json
        # but model can contain "__" safely since we're splitting fixed columns from the right
        model = "__".join(parts[:-3])
        if args.model and model != args.model:
            continue
        vocab = parts[-3]
        density = int(parts[-2])
        seed = int(parts[-1])
        cell = (model, vocab, density)
        if cell not in needing_retry:
            total, success = scan_records(model, vocab, density)
            if success < args.target:
                needing_retry[cell] = success

    if not needing_retry:
        print("no cells need retry — every (model, vocab, density) already has target successes")
        return

    print(f"cells needing retry: {len(needing_retry)}")
    for (m, v, d), s in sorted(needing_retry.items()):
        print(f"  {m} {v} N={d}: {s}/{args.target} successes")

    sem = asyncio.Semaphore(args.concurrency)

    async def run_cell(cell):
        async with sem:
            await retry_cell(*cell, target=args.target, max_retries=args.max_retries)

    await asyncio.gather(*(run_cell(c) for c in needing_retry))

    # Final summary
    print()
    print("=== final state ===")
    for cell in sorted(needing_retry):
        m, v, d = cell
        total, success = scan_records(m, v, d)
        print(f"  {m} {v} N={d}: {success}/{args.target} successes ({total} total records)")


if __name__ == "__main__":
    asyncio.run(main())
