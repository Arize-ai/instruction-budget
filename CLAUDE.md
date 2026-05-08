# CLAUDE.md — Operational guide for this repo

This file is for whoever (Claude or human) needs to operate the IFScale-2026 replication harness. The methodology and findings live in [IFSCALE_REPLICATION.md](IFSCALE_REPLICATION.md) — that file's §0 has the TLDR.

## Quick orientation

- Plan: [IFSCALE_REPLICATION.md](IFSCALE_REPLICATION.md) — TLDR is §0; methodology is §2-§5; experimental findings are §4.7.x.
- Original paper repo: [ifscale-original/](ifscale-original/) — read-only reference.

## Layout

```
data/
  vocabulary.txt              500-term paper vocab (verbatim)
  vocabulary_1000.txt         500 paper + 500 Haiku (extended runs)
  vocabulary_5000.txt         3477-term Haiku-saturated vocab
  vocabulary_clean.txt        5000-term moderation-filtered (clean)
  vocabulary_strict.txt       4292-term clean filtered at 0.005
  vocabulary_huge.txt         10000-term wordfreq-derived (cross-frontier comparison)
  samples.json                paper-vocab samples (densities 10..500)
  samples_1000.json           extended samples (600/750/1000)
  samples_5000.json           ultra samples (1500..3000 + 1600/1700/1800/1900)
  samples_huge.json           huge samples (10..2000, 4000, 5000)
  vocabulary_clean_moderation.json   per-word moderation scores for clean vocab
  vocabulary_5000_moderation.json    per-word moderation scores for original 3477
  vocabulary_huge_moderation.json    per-word max moderation scores for huge vocab
  baseline/paper_per_sample.csv      original IFScale paper raw per-sample data

src/
  prompts.py             prompt template + coherence rubric (verbatim from paper)
  grader.py              regex grader (matches original analysis.py logic)
  primacy.py             recency_ratio computation
  sampling.py            UNIVERSES = {paper, extended, ultra, huge}; universe_for_density picks by N
  coherence.py           Opus 4.7 LLM-as-judge with verbatim rubric
  aggregation.py         load_records, aggregate (groups by model+vocab+density)
  arize_setup.py         OpenInference + OTLP -> AX
  runner.py              CLI: --model --densities --seeds --vocab --concurrency --max-tokens
  providers/
    base.py              Provider abstract base
    anthropic.py         Adaptive thinking (Opus 4.7+ uses output_config.effort)
    openai.py            Responses API; reasoning models use reasoning.effort
    google.py            ThinkingConfig; max_output_tokens covers BOTH thinking + visible
    deepseek.py          OpenAI-compatible at https://api.deepseek.com/v1

scripts/
  generate_samples.py            (re)build all samples_*.json from current universes
  expand_vocabulary.py           Haiku-based generation (for vocabulary_1000 era)
  expand_clean_vocabulary.py     Opus-based generation w/ moderation pre-filter
  expand_clean_vocabulary_v2.py  Opus + prompt caching + full banned list (gets you to 5000)
  build_huge_vocab.py            Pulls from wordfreq, applies moderation. Got us to 10000.
  score_vocab_safety.py          Score every word in a vocab via OpenAI moderation
  clean_vocabulary.py            Apply moderation+Opus-review filter to a vocab
  aggregate.py                   Wrapper around src/aggregation
  compare_to_paper.py            Side-by-side vs paper baseline (paper-vocab only)
  retry_refusals.py              Top up cells to N successes by re-rolling keywords
  backfill_vocab_in_records.py   One-off migration: rename old records to include vocab tag
  test_clean_3000.py / test_clean_4000_multi.py / test_clean_5000.py / test_extreme_density.py
                                  ad-hoc inline tests; pass `vocab=` explicitly when calling run_one

results/
  raw/                   {model}__{vocab}__{density}__{seed}.json — every generation
  aggregated/            per-model summary CSVs (regenerate via scripts.aggregate)

ifscale-original/        shallow clone of the paper authors' repo
```

## Filename convention (records)

`{model}__{vocab}__{density}__{seed_idx}.json`

`vocab` is the universe name (`paper` | `extended` | `ultra` | `clean` | `strict` | `huge`).

`seed_idx` ranges:
- **0–4**: canonical samples from `samples_*.json[density][seed_idx]` (drawn with `random.Random(20260505)`).
- **100, 101, 102, 103, 104**: first retry round (fresh keyword draws via `random.Random(20260507 + density + hash(model) % 10000)`).
- **200, 201, 202, …**: second retry round.
- **300, 400, …**: subsequent retry rounds.
- **600+**: ad-hoc test scripts (`test_extreme_density.py` uses 700+; `test_clean_*` used 900+; surgical decapitation tests used 991-999).

The aggregator (`src/aggregation.py:aggregate`) sorts by `seed_idx` and takes the first 5 non-refused, non-truncated records per `(model, vocab, density)`. Retries fill in canonical-seed gaps.

## Running things

### Smoke a model quickly

```bash
.venv/bin/python -m src.runner --model claude-opus-4-7 --densities 10 --seeds 1 --vocab huge --concurrency 1
```

### Run a full grid

```bash
.venv/bin/python -m src.runner --model gpt-5.5 --densities 10,50,100,200,500,750,1000,1250,1500,1750,2000 --seeds 5 --vocab huge --concurrency 6
```

If you omit `--densities`, the runner uses the model's tier default (legacy → step-10 paper grid; frontier → step-50 paper-range + extended). Override with `--vocab` to force a specific universe.

### Retry refused cells

```bash
.venv/bin/python -m scripts.retry_refusals --vocab huge --target 5 --max-retries 4 --concurrency 4
```

This re-rolls keywords for cells where `n_non_refused_non_truncated < target`. Idempotent — safe to re-run.

### Aggregate

```bash
.venv/bin/python -m scripts.aggregate
.venv/bin/python -m scripts.compare_to_paper
```

## Provider gotchas

These were learned the hard way; preserve them.

- **Anthropic Opus 4.7 / Sonnet 4.6** use the *adaptive* thinking API: `thinking={"type": "adaptive"}` + `output_config={"effort": "..."}`. Older Sonnet 4 and prior use legacy `thinking={"type": "enabled", "budget_tokens": ...}`. The provider in `src/providers/anthropic.py` branches on `_uses_adaptive_thinking(model)`.
- **Opus 4.7 deprecated explicit `temperature`.** The provider omits it for adaptive-thinking models. Don't try to set it.
- **Anthropic `max_tokens` ceiling** is **64000 for `claude-sonnet-4-20250514`**, **65536 for `claude-opus-4-7`**. The runner default is now **64000** to be safe across both. (We had it at 65536 briefly; Sonnet 4 rejects.)
- **`effort="max"` is dangerous** on both Opus 4.7 (Anthropic adaptive) and Gemini 3.1 Pro (Google extended). The model spends its entire output budget on thinking and emits little/no visible report. Use `effort="high"` instead. See §6.1 of the plan.
- **Google's `thinking_budget` is a soft hint, not a hard cap.** Gemini 3.1 Pro at effort=max routinely consumed 60k reasoning tokens despite a 32k configured budget.
- **OpenAI Responses API** is the right entry point for GPT-5.5 (`reasoning={"effort": "..."}`). GPT-4.1 uses temperature instead.
- **DeepSeek V4 Pro** uses the OpenAI-compatible endpoint but is slower than other providers; cap concurrency at 2 to avoid hung connections. Reasoning content lives in `message.reasoning_content` (separate from main `content`); set `max_tokens` high enough for both.
- **DeepSeek model ID is `deepseek-v4-pro`** (NOT `deepseek-v4-pro-think-max` — that errors).
- **GPT-5.5 has a "graceful give-up" mode at very high N.** Writes a coherent shorter document covering ~10-50% of constraints. `finish_reason: completed`, real prose. Different from in-output self-refusal at edge densities (where the body literally apologizes).

## Refusal detection

`src/aggregation.py:effective_finish_reason(rec)` rolls together:
- API-level `finish_reason: refusal` (Anthropic Opus 4.7 classifier)
- In-output self-refusals (regex match on response body + accuracy < 10%)

A record is a "success" for aggregation purposes iff:
- `effective_finish_reason != "refusal"` AND
- `not record["truncated"]` (excludes Gemini reasoning-budget MAX_TOKENS truncations)

The aggregator caps at first 5 successes per cell.

## Critical bug history (don't reintroduce)

- **`retry_refusals.py` initially called `run_one()` without `max_tokens`**, so retries used the function-level default of 8192. At density ≥ 500 this silently truncates and produces a low-accuracy cell that *looks* like a real attempt. Fixed: pass `max_tokens=64000` explicitly. Sweep raw records for `truncated=True AND raw_params.max_tokens=8192 AND seed_idx >= 100` if you suspect the bug came back.
- **The runner's `record_path` schema changed mid-project** from 3 underscores to 4 (added vocab segment). The `scripts/backfill_vocab_in_records.py` migration script handled the rename. If new records appear with 3-underscore names, something in the call chain is calling old code.
- **`scripts/expand_vocabulary.py` was originally hardcoded for 500→1000.** The v2 (with prompt caching) is `expand_clean_vocabulary_v2.py` and is parametric.
- **`vocabulary_clean.txt` was overwritten in place** as we expanded it from 3210 → 5000. Records with `vocab=clean` predating that expansion sampled from the smaller version. Their keyword sets are still in their JSON records, so this is recoverable — but the vocab file alone doesn't tell you which version a record used.

## How to add a new vocabulary universe

1. Generate or curate the vocabulary file at `data/vocabulary_NEW.txt` (one term per line).
2. Add `NEW_VOCAB_PATH`, `NEW_SAMPLES_PATH`, `NEW_DENSITIES`, and a `SamplingUniverse(name="new", ...)` to `src/sampling.py`.
3. Append the new universe to `UNIVERSES`.
4. Decide whether `universe_for_density` should auto-route any density to it (or leave as `--vocab` override only).
5. Run `python -m scripts.generate_samples` to produce `data/samples_NEW.json`.

## Environment

`.env` has all credentials:
```
ANTHROPIC_API_KEY=...
OPENAI_API_KEY=...
GEMINI_API_KEY=...
DEEPSEEK_API_KEY=...
ARIZE_SPACE_ID=...
ARIZE_API_KEY=...
```

Arize tracing is REQUIRED — the runner refuses to start without `ARIZE_SPACE_ID`/`ARIZE_API_KEY`. This is intentional; the AX project is part of the artifact (`ifscale-2026` project).

## Concurrency notes

- Anthropic / OpenAI / Google: concurrency=6-8 is fine on tier-1 keys.
- DeepSeek: concurrency=2 max. Higher leads to hung connections.
- Vocab expansion (`expand_clean_vocabulary_v2.py`): concurrency=3-4 is the sweet spot with prompt caching.

## What's still pending in flight

At time of writing this file:
- `retry_refusals.py` round 2 (Opus refused cells, with the max_tokens=64000 fix) is running in background as task `barvv05qr`. When it completes, run aggregation again.
- A potential round 3 may be needed to catch GPT-5.5 N=4000 seed=100 (truncated retry artifact) once round 2 finishes.

## Background process tracking

Active tasks (as of pre-compaction):
- `barvv05qr`: retry_refusals round 2 (in progress)
- `bm4jh8my3`: until-loop monitor for round 2 completion
- `bj48zavh3`: DeepSeek round-2 progress monitor (DeepSeek is done at 55/55, monitor will exit)

## Aggregation conventions

`results/aggregated/per_model_summary.csv` columns:
- `model, vocab, density, n_attempts, n_successes`
- `refusal_rate` (over n_attempts; includes effective refusals — API-level + in-output)
- `accuracy_mean, accuracy_std` (over first 5 successes — non-refused AND non-truncated)
- `omission_rate_mean, modification_rate_mean, omission_modification_ratio`
- `primacy_ratio_mean`
- `coherence_mean, coherence_std`
- `latency_mean_s`
- `input_tokens_mean, output_tokens_mean`
- `truncation_rate` (separate signal — Gemini's reasoning-budget exhaustion etc.)
