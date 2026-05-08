"""Compare our aggregated results to the paper's baseline.

The paper reports per-sample accuracy for each (model, num_rules, seed) cell
in data/baseline/paper_per_sample.csv. We aggregate to per-(model, density)
mean and std-dev, then place ours alongside paper-baseline at the densities
the paper highlighted (10, 50, 100, 250, 500). For models that overlap
with the paper's lineup (Gemini 2.5 Pro, GPT-4.1) we report deltas.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
PAPER_BASELINE = REPO_ROOT / "data" / "baseline" / "paper_per_sample.csv"
OUR_SUMMARY = REPO_ROOT / "results" / "aggregated" / "per_model_summary.csv"

# Map our internal model IDs to the paper's model IDs. We compare against the
# paper's "-high-reasoning" variants where applicable since we run effort=high.
PAPER_ID_MAP = {
    "claude-sonnet-4-20250514": "anthropic/claude-sonnet-4-high-reasoning",
    "gemini-2.5-pro": "google/gemini-2.5-pro-preview-high-reasoning",
    "gpt-4.1": "openai/gpt-4.1",  # GPT-4.1 isn't a reasoning model
}

HEADLINE_DENSITIES = [10, 50, 100, 250, 500]


def paper_accuracy_at(df: pd.DataFrame, model_id: str, density: int) -> tuple[float, float] | None:
    """Mean and std of paper accuracy at the given (model, density)."""
    rows = df[(df["model"] == model_id) & (df["num_rules"] == density)]
    if rows.empty:
        return None
    return rows["accuracy"].mean(), rows["accuracy"].std()


def main() -> None:
    if not OUR_SUMMARY.exists():
        raise SystemExit("Run scripts/aggregate.py first.")

    ours = pd.read_csv(OUR_SUMMARY)
    paper = pd.read_csv(PAPER_BASELINE)

    # Paper comparison only makes sense for paper-vocab runs.
    ours = ours[ours["vocab"] == "paper"]

    print("=== Per-density accuracy (ours vs paper) ===")
    print()
    for our_id, paper_id in PAPER_ID_MAP.items():
        ours_model = ours[ours["model"] == our_id]
        if ours_model.empty:
            print(f"{our_id}: no records yet — skip")
            continue
        print(f"{our_id}  vs  paper:{paper_id}")
        print(f"  {'N':>5s} {'ours':>14s} {'paper':>14s} {'delta':>10s}")
        for d in HEADLINE_DENSITIES:
            our_row = ours_model[ours_model["density"] == d]
            paper_data = paper_accuracy_at(paper, paper_id, d)
            our_val = our_row["accuracy_mean"].iloc[0] * 100 if not our_row.empty else None
            our_std = our_row["accuracy_std"].iloc[0] * 100 if not our_row.empty else 0.0
            paper_val = paper_data[0] if paper_data else None
            paper_std = paper_data[1] if paper_data else 0.0

            our_str = f"{our_val:5.1f}±{our_std:4.1f}%" if our_val is not None else "    n/a"
            paper_str = f"{paper_val:5.1f}±{paper_std:4.1f}%" if paper_val is not None else "    n/a"
            delta = (
                f"+{our_val - paper_val:+5.1f}pp" if (our_val is not None and paper_val is not None) else ""
            )
            print(f"  {d:>5d} {our_str:>14s} {paper_str:>14s} {delta:>10s}")
        print()

    # Models we have but the paper doesn't — show alongside the closest paper anchor.
    extra = sorted(set(ours["model"]) - set(PAPER_ID_MAP.keys()))
    if extra:
        print("=== Our models without a direct paper counterpart ===")
        for our_id in extra:
            grp = ours[ours["model"] == our_id]
            print(f"  {our_id}: {len(grp)} densities")
            for d in HEADLINE_DENSITIES:
                row = grp[grp["density"] == d]
                if row.empty:
                    continue
                print(
                    f"    N={d:>4d}: acc={row['accuracy_mean'].iloc[0]*100:5.1f}% "
                    f"coh={row['coherence_mean'].iloc[0]:.1f} "
                    f"latency={row['latency_mean_s'].iloc[0]:5.1f}s"
                )


if __name__ == "__main__":
    main()
