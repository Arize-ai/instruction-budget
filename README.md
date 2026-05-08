# instruction-budget

IFScale benchmark replication on the May 2026 frontier models, instrumented with Arize AX.

The full plan is in [IFSCALE_REPLICATION.md](IFSCALE_REPLICATION.md). Read it before running anything.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .

# 1. Generate the (model, density, seed) -> keywords sampling matrix
python -m scripts.generate_samples

# 2. Run the smoke grid against Claude Opus 4.7 (week-1 self-validation)
python -m src.runner --model claude-opus-4-7 --densities 10,100,250,500 --seeds 1
```

## Required env vars

In `.env` (already gitignored):

```
ANTHROPIC_API_KEY=...
OPENAI_API_KEY=...
GEMINI_API_KEY=...
DEEPSEEK_API_KEY=...

# Arize AX — required. The runner will refuse to start without these.
ARIZE_SPACE_ID=...
ARIZE_API_KEY=...
```

## Layout

See §5.1 of [IFSCALE_REPLICATION.md](IFSCALE_REPLICATION.md). Reference code from the paper authors lives in [ifscale-original/](ifscale-original/).
