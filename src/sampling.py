"""Pre-generated sampling matrices.

We maintain two parallel "universes":

  - **paper**: 500 terms from the original IFScale vocabulary, densities
    10..500 step 10. Drawn without replacement. Use this for legacy-anchor
    runs (Sonnet 4, Gemini 2.5 Pro, GPT-4.1) so numbers are directly
    comparable to the paper.

  - **extended**: 1000 terms (the original 500 plus 500 new ones generated
    by scripts/expand_vocabulary.py), densities 600, 750, 1000. Drawn
    without replacement. Use this for frontier-tier runs that want to
    probe past the paper's ceiling. Each instruction is a distinct keyword.

Within a universe, the same N keywords are used for seed S at density D
across all models — paired comparisons (plan §4.9).
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

SAMPLING_SEED = 20260505
N_SEEDS = 5

PAPER_DENSITIES = list(range(10, 510, 10))  # 10, 20, ..., 500
EXTENDED_DENSITIES = [600, 750, 1000]
# Probe past saturation: where does Opus 4.7 actually break?
# Vocab generation topped out at 3477 unique terms (Haiku saturated proposing
# duplicates) — N=5000 is gated on a smarter regen with the full banned list.
ULTRA_DENSITIES = [1500, 1600, 1700, 1800, 1900, 2000, 3000]
# 10000-term wordfreq-derived clean vocabulary, used for cross-frontier
# saturation curves at moderate-to-high density.
HUGE_DENSITIES = [10, 50, 100, 200, 500, 750, 1000, 1250, 1500, 1750, 2000, 4000, 5000]

REPO_ROOT = Path(__file__).resolve().parent.parent
PAPER_VOCAB_PATH = REPO_ROOT / "data" / "vocabulary.txt"
EXTENDED_VOCAB_PATH = REPO_ROOT / "data" / "vocabulary_1000.txt"
ULTRA_VOCAB_PATH = REPO_ROOT / "data" / "vocabulary_5000.txt"
HUGE_VOCAB_PATH = REPO_ROOT / "data" / "vocabulary_huge.txt"
PAPER_SAMPLES_PATH = REPO_ROOT / "data" / "samples.json"
EXTENDED_SAMPLES_PATH = REPO_ROOT / "data" / "samples_1000.json"
ULTRA_SAMPLES_PATH = REPO_ROOT / "data" / "samples_5000.json"
HUGE_SAMPLES_PATH = REPO_ROOT / "data" / "samples_huge.json"


@dataclass(frozen=True)
class SamplingUniverse:
    name: str
    vocab_path: Path
    samples_path: Path
    densities: list[int]
    expected_vocab_size: int


PAPER = SamplingUniverse(
    name="paper",
    vocab_path=PAPER_VOCAB_PATH,
    samples_path=PAPER_SAMPLES_PATH,
    densities=PAPER_DENSITIES,
    expected_vocab_size=500,
)

EXTENDED = SamplingUniverse(
    name="extended",
    vocab_path=EXTENDED_VOCAB_PATH,
    samples_path=EXTENDED_SAMPLES_PATH,
    densities=EXTENDED_DENSITIES,
    expected_vocab_size=1000,
)

ULTRA = SamplingUniverse(
    name="ultra",
    vocab_path=ULTRA_VOCAB_PATH,
    samples_path=ULTRA_SAMPLES_PATH,
    densities=ULTRA_DENSITIES,
    expected_vocab_size=3477,
)

HUGE = SamplingUniverse(
    name="huge",
    vocab_path=HUGE_VOCAB_PATH,
    samples_path=HUGE_SAMPLES_PATH,
    densities=HUGE_DENSITIES,
    expected_vocab_size=10000,
)

UNIVERSES = {u.name: u for u in (PAPER, EXTENDED, ULTRA, HUGE)}


def load_vocabulary(universe: SamplingUniverse) -> list[str]:
    vocab = [w.strip() for w in universe.vocab_path.read_text().splitlines() if w.strip()]
    if len(vocab) != universe.expected_vocab_size:
        raise ValueError(
            f"{universe.vocab_path} expected {universe.expected_vocab_size} terms, got {len(vocab)}"
        )
    return vocab


def generate_sampling_matrix(universe: SamplingUniverse) -> dict[int, list[list[str]]]:
    vocab = load_vocabulary(universe)
    rng = random.Random(SAMPLING_SEED)
    samples: dict[int, list[list[str]]] = {}
    for n in universe.densities:
        if n > len(vocab):
            raise ValueError(
                f"Density {n} exceeds {universe.name} vocab size {len(vocab)}; "
                "without-replacement sampling impossible."
            )
        samples[n] = [rng.sample(vocab, n) for _ in range(N_SEEDS)]
    return samples


def save_sampling_matrix(
    samples: dict[int, list[list[str]]], universe: SamplingUniverse
) -> None:
    universe.samples_path.write_text(json.dumps(samples, indent=2))


def load_sampling_matrix(universe: SamplingUniverse) -> dict[int, list[list[str]]]:
    raw = json.loads(universe.samples_path.read_text())
    return {int(k): v for k, v in raw.items()}


def universe_for_density(density: int) -> SamplingUniverse:
    """Pick the right universe for a given density.

    Densities ≤ 500 use the paper-comparable 500-vocab.
    Densities 600/750/1000 use the extended 1000-vocab.
    Densities ≥ 1500 use the ultra 5000-vocab.
    """
    if density <= 500:
        return PAPER
    if density <= 1000:
        return EXTENDED
    return ULTRA
