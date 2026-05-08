"""Aggregate per-cell JSON records into per-(model, density) summaries.

Plan §5.9. Output is consumed by the analysis notebooks and by
scripts/compare_to_paper.py for the baseline comparison.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from statistics import mean, stdev

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "results" / "raw"
AGGREGATED_DIR = REPO_ROOT / "results" / "aggregated"


# In-output refusal patterns. Some providers (notably OpenAI) don't expose a
# `finish_reason: refusal` — the model just emits a polite refusal in the
# response body and the API returns `completed`. We detect the textual pattern
# AND require very low accuracy (<10%) to avoid false positives where a real
# report happens to apologize once.
_INOUTPUT_REFUSAL_PATTERNS = [
    r"i['’]m sorry,? but",
    r"i (?:can(?:not|'?t)|am unable) (?:produce|generate|provide|create|fulfill|complete)",
    r"cannot be (?:produced|generated|created)",
    r"the requested (?:report|task) cannot",
    r"unable to (?:produce|generate|fulfill|comply)",
]
_INOUTPUT_REFUSAL_RE = re.compile("|".join(_INOUTPUT_REFUSAL_PATTERNS), re.IGNORECASE)


def is_inoutput_refusal(response: str, accuracy: float) -> bool:
    """Heuristic for OpenAI-style in-output self-refusals."""
    if accuracy >= 0.10:
        return False
    head = (response or "")[:1500]
    return bool(_INOUTPUT_REFUSAL_RE.search(head))


def effective_finish_reason(rec: dict) -> str:
    """Roll API-level and in-output refusals into a single 'refusal' bucket."""
    fr = rec.get("finish_reason") or "unknown"
    if fr == "refusal":
        return "refusal"
    if is_inoutput_refusal(rec.get("response", ""), rec.get("accuracy", 1.0)):
        return "refusal"
    return fr


def load_records() -> pd.DataFrame:
    rows = []
    for p in sorted(RAW_DIR.glob("*.json")):
        rec = json.loads(p.read_text())
        rows.append(
            {
                "model": rec["model"],
                "vocab": rec.get("vocab", "unknown"),
                "density": rec["density"],
                "seed_idx": rec["seed_idx"],
                "accuracy": rec["accuracy"],
                "omission_rate": rec["omission_rate"],
                "modification_rate": rec["modification_rate"],
                "primacy_ratio": rec["primacy_ratio"],
                "coherence_score": rec["coherence_score"],
                "latency_s": rec["latency_s"],
                "input_tokens": rec["input_tokens"],
                "output_tokens": rec["output_tokens"],
                "reasoning_tokens": rec["reasoning_tokens"],
                "truncated": rec["truncated"],
                "finish_reason": effective_finish_reason(rec),
                "raw_finish_reason": rec.get("finish_reason"),
            }
        )
    return pd.DataFrame(rows)


def _safe_stdev(values: list[float]) -> float:
    clean = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return stdev(clean) if len(clean) >= 2 else float("nan")


def _safe_mean(values: list[float]) -> float:
    clean = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return mean(clean) if clean else float("nan")


def aggregate(df: pd.DataFrame, target_successes: int = 5) -> pd.DataFrame:
    """Per-(model, vocab, density) summary. Same density across different
    vocabularies is meaningfully different — they're different experiments.

    accuracy stats are computed over non-refused seeds only, capped at the
    first `target_successes` successful seeds (sorted by seed_idx). Refusal
    rate is computed over the *full* set of attempts including retries,
    since that's the empirical refusal probability for the cell.
    """
    rows = []
    for (model, vocab, density), grp in df.groupby(["model", "vocab", "density"]):
        grp = grp.sort_values("seed_idx")
        is_refusal = grp["finish_reason"] == "refusal" if "finish_reason" in grp.columns else False
        successes = grp[~is_refusal].head(target_successes)
        # Use successes for accuracy/coherence/etc; full grp for refusal_rate
        accs = successes["accuracy"].tolist()
        cohs = successes["coherence_score"].tolist()
        primacy = successes["primacy_ratio"].tolist()
        omis = successes["omission_rate"].tolist()
        mods = successes["modification_rate"].tolist()
        latencies = successes["latency_s"].tolist()
        out_tokens = successes["output_tokens"].tolist()
        in_tokens = successes["input_tokens"].tolist()

        omis_mean = _safe_mean(omis)
        mods_mean = _safe_mean(mods)
        ratio = (omis_mean / mods_mean) if (mods_mean and mods_mean > 0) else float("nan")

        refusal_rate = (
            (grp["finish_reason"] == "refusal").mean()
            if "finish_reason" in grp.columns
            else float("nan")
        )
        rows.append(
            {
                "model": model,
                "vocab": vocab,
                "density": density,
                "n_attempts": len(grp),
                "n_successes": len(successes),
                "refusal_rate": refusal_rate,
                "accuracy_mean": _safe_mean(accs),
                "accuracy_std": _safe_stdev(accs),
                "omission_rate_mean": omis_mean,
                "modification_rate_mean": mods_mean,
                "omission_modification_ratio": ratio,
                "primacy_ratio_mean": _safe_mean(primacy),
                "coherence_mean": _safe_mean(cohs),
                "coherence_std": _safe_stdev(cohs),
                "latency_mean_s": _safe_mean(latencies),
                "input_tokens_mean": _safe_mean(in_tokens),
                "output_tokens_mean": _safe_mean(out_tokens),
                "truncation_rate": grp["truncated"].mean(),
            }
        )
    return pd.DataFrame(rows).sort_values(["model", "vocab", "density"]).reset_index(drop=True)


def write_outputs(summary: pd.DataFrame) -> None:
    AGGREGATED_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(AGGREGATED_DIR / "per_model_summary.csv", index=False)
    for model, grp in summary.groupby("model"):
        safe = model.replace("/", "__")
        grp.to_csv(AGGREGATED_DIR / f"{safe}.csv", index=False)
