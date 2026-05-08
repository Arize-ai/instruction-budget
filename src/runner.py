"""Main experiment loop. Runs (model, density, seed) cells and persists each
generation as a JSON record under results/raw/. See plan §5.8.

No retries on first-attempt outputs — that's deliberate (plan §4.4).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from .arize_setup import get_tracer, init_tracing
from .coherence import score_coherence
from .grader import accuracy, error_breakdown, grade
from .primacy import primacy_ratio
from .prompts import build_prompt
from .providers import get_provider
from .sampling import UNIVERSES, load_sampling_matrix, universe_for_density

load_dotenv()

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "results" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)


# Per-model defaults. The "tier" controls the default density grid:
#   legacy  → full paper grid, step 10 (50 densities), for paper comparability
#   frontier → coarser step-50 grid (11 paper-range densities) + extended
#               densities (600/750/1000), for ceiling exploration
PAPER_DENSITIES_FINE = list(range(10, 510, 10))  # 10..500 step 10
PAPER_DENSITIES_COARSE = [10] + list(range(50, 550, 50))  # 10, 50, 100, ..., 500
EXTENDED_DENSITIES = [600, 750, 1000]

DENSITIES_BY_TIER: dict[str, list[int]] = {
    "legacy": PAPER_DENSITIES_FINE,
    "frontier": PAPER_DENSITIES_COARSE + EXTENDED_DENSITIES,
}

MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    # Frontier tier.
    # Opus 4.7 at effort="max" spends all output_tokens on adaptive thinking at
    # high density and emits zero report text — empirically unusable above N≈250.
    # "high" produced 92.2% at N=500 in week-1 smoke; "max" gave 0%. We use "high".
    "claude-opus-4-7": {"provider": "anthropic", "reasoning_effort": "high", "tier": "frontier"},
    "gpt-5.5": {"provider": "openai", "reasoning_effort": "xhigh", "tier": "frontier"},
    "gemini-3.1-pro-preview": {"provider": "google", "reasoning_effort": "max", "tier": "frontier"},
    "deepseek-v4-pro": {"provider": "deepseek", "reasoning_effort": "high", "tier": "frontier"},
    # Legacy anchors. Sonnet 4 deprecates 2026-06-15, Gemini 2.5 Pro 2026-06-17.
    "claude-sonnet-4-20250514": {"provider": "anthropic", "reasoning_effort": "high", "tier": "legacy"},
    "gemini-2.5-pro": {"provider": "google", "reasoning_effort": "high", "tier": "legacy"},
    "gpt-4.1": {"provider": "openai", "reasoning_effort": None, "tier": "legacy"},
}


def record_path(model: str, vocab: str, density: int, seed_idx: int) -> Path:
    """Filename schema: {model}__{vocab}__{density}__{seed}.json.

    vocab tracks which vocabulary universe the keywords were sampled from
    (paper / extended / ultra / clean / strict / etc.) — without this,
    same-density records from different vocabularies are indistinguishable.
    """
    safe_model = model.replace("/", "__")
    return RAW_DIR / f"{safe_model}__{vocab}__{density}__{seed_idx}.json"


async def run_one(
    model: str,
    density: int,
    seed_idx: int,
    keywords: list[str],
    *,
    vocab: str | None = None,
    temperature: float = 0.7,
    max_tokens: int = 8192,
) -> dict[str, Any]:
    if vocab is None:
        # autodetect from density when caller didn't supply (CLI runner does)
        vocab = universe_for_density(density).name
    cfg = MODEL_REGISTRY[model]
    provider = get_provider(cfg["provider"])
    prompt = build_prompt(keywords)

    tracer = get_tracer()
    with tracer.start_as_current_span("ifscale.cell") as span:
        span.set_attribute("ifscale.model", model)
        span.set_attribute("ifscale.density", density)
        span.set_attribute("ifscale.seed_idx", seed_idx)
        span.set_attribute("ifscale.provider", cfg["provider"])
        span.set_attribute("ifscale.keywords", json.dumps(keywords))

        t0 = time.monotonic()
        gen = await provider.generate(
            model=model,
            prompt=prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_effort=cfg.get("reasoning_effort"),
        )
        wall_latency = time.monotonic() - t0

        grading = grade(gen.text, keywords)
        acc = accuracy(grading)
        err = error_breakdown(grading)
        prim = primacy_ratio(grading, keywords)

        try:
            coh = await score_coherence(gen.text)
            coherence_score = coh.score
            coherence_reasoning = coh.reasoning
        except Exception as e:
            coherence_score = None
            coherence_reasoning = f"judge_error: {e}"

        span.set_attribute("ifscale.accuracy", acc)
        span.set_attribute("ifscale.omission_rate", err["omission_rate"])
        span.set_attribute("ifscale.modification_rate", err["modification_rate"])
        span.set_attribute("ifscale.primacy_ratio", prim if prim == prim else -1.0)
        span.set_attribute("ifscale.output_tokens", gen.output_tokens)
        span.set_attribute("ifscale.input_tokens", gen.input_tokens)
        if gen.reasoning_tokens is not None:
            span.set_attribute("ifscale.reasoning_tokens", gen.reasoning_tokens)
        span.set_attribute("ifscale.truncated", gen.truncated)
        if coherence_score is not None:
            span.set_attribute("ifscale.coherence_score", coherence_score)

    record = {
        "model": model,
        "vocab": vocab,
        "density": density,
        "seed_idx": seed_idx,
        "keywords": keywords,
        "prompt": prompt,
        "response": gen.text,
        "input_tokens": gen.input_tokens,
        "output_tokens": gen.output_tokens,
        "reasoning_tokens": gen.reasoning_tokens,
        "latency_s": gen.latency_s,
        "wall_latency_s": wall_latency,
        "finish_reason": gen.finish_reason,
        "truncated": gen.truncated,
        "raw_params": gen.raw_params,
        "grading": grading,
        "accuracy": acc,
        "omission_rate": err["omission_rate"],
        "modification_rate": err["modification_rate"],
        "primacy_ratio": prim if prim == prim else None,  # NaN -> None for JSON
        "coherence_score": coherence_score,
        "coherence_reasoning": coherence_reasoning,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    record_path(model, vocab, density, seed_idx).write_text(json.dumps(record, indent=2))
    return record


async def main() -> None:
    parser = argparse.ArgumentParser(description="IFScale-2026 experiment runner.")
    parser.add_argument("--model", required=True, help=f"One of: {list(MODEL_REGISTRY)}")
    parser.add_argument(
        "--densities",
        default=None,
        help="Comma-separated density list. If omitted, uses the model's tier "
        "default — full step-10 grid for legacy anchors, step-50 + extended "
        "for frontier. Pass '10,100,250,500' for a quick smoke.",
    )
    parser.add_argument(
        "--vocab",
        default=None,
        choices=sorted(UNIVERSES),
        help="Override the auto-selected vocabulary universe. By default each "
        "density picks its canonical universe via universe_for_density().",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=1,
        help="Number of seed indices to run (uses samples[:seeds]).",
    )
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=64000,
        help="Output cap per request. 64k accommodates legitimate ~50k-char reports "
        "at N=1000 plus reasoning. 32k truncates and produces a fake 23.7% result. "
        "65536 exceeds Sonnet 4's API ceiling (64000), so we cap at 64000 here.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="Max in-flight generations per model.",
    )
    args = parser.parse_args()

    if args.model not in MODEL_REGISTRY:
        raise SystemExit(f"Unknown model {args.model}. Known: {list(MODEL_REGISTRY)}")

    init_tracing()

    if args.densities is None:
        tier = MODEL_REGISTRY[args.model].get("tier", "legacy")
        densities = DENSITIES_BY_TIER[tier]
        print(f"Using {tier} tier defaults: {len(densities)} densities ({min(densities)}..{max(densities)})")
    else:
        densities = [int(d) for d in args.densities.split(",") if d.strip()]

    # Each density has a single canonical universe (paper vs extended) — see
    # sampling.universe_for_density. Load each universe lazily.
    samples_by_universe: dict[str, dict[int, list[list[str]]]] = {}

    todo: list[tuple[str, int, int, list[str]]] = []
    for d in densities:
        if args.vocab:
            universe = UNIVERSES[args.vocab]
        else:
            universe = universe_for_density(d)
        if universe.name not in samples_by_universe:
            samples_by_universe[universe.name] = load_sampling_matrix(universe)
        samples = samples_by_universe[universe.name]
        if d not in samples:
            raise SystemExit(
                f"Density {d} not in {universe.samples_path}. "
                f"Run scripts.generate_samples to regenerate."
            )
        for s_idx in range(args.seeds):
            if record_path(args.model, universe.name, d, s_idx).exists():
                continue
            todo.append((universe.name, d, s_idx, samples[d][s_idx]))

    print(f"Running {len(todo)} cells for {args.model} ({args.concurrency} concurrent)")

    sem = asyncio.Semaphore(args.concurrency)

    async def gated(vocab_name: str, d: int, s_idx: int, kws: list[str]) -> None:
        async with sem:
            try:
                await run_one(
                    args.model,
                    d,
                    s_idx,
                    kws,
                    vocab=vocab_name,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                )
                print(f"  ✓ {vocab_name} density={d} seed={s_idx}")
            except Exception as e:
                print(f"  ✗ {vocab_name} density={d} seed={s_idx}: {type(e).__name__}: {e}")

    await asyncio.gather(*(gated(v, d, s, kws) for v, d, s, kws in todo))


if __name__ == "__main__":
    asyncio.run(main())
