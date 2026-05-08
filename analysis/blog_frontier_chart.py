"""Callout chart: just the four 2026 frontier models on the huge vocab.

Sister chart to blog_legacy_chart.py. Same styling family so the two read
as a pair when placed side-by-side in the post.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

REPO = Path(__file__).resolve().parent.parent
SUMMARY = REPO / "results" / "aggregated" / "per_model_summary.csv"
OUT = REPO / "analysis" / "blog_frontier_chart.png"

FRONTIER = {
    "gpt-5.5": {"label": "GPT-5.5", "color": "#10a37f"},
    "claude-opus-4-7": {"label": "Claude Opus 4.7", "color": "#d97757"},
    "gemini-3.1-pro-preview": {"label": "Gemini 3.1 Pro", "color": "#4285f4"},
    "deepseek-v4-pro": {"label": "DeepSeek V4 Pro", "color": "#7e57c2"},
}


def logistic_logx(x: np.ndarray, lmin: float, lmax: float, x0: float, k: float) -> np.ndarray:
    return lmin + (lmax - lmin) / (1 + (x / x0) ** k)


def fit_curve(densities: np.ndarray, accs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p0 = [0.0, 1.0, float(np.median(densities)), 2.0]
    bounds = ([0.0, 0.5, densities.min() / 2, 0.5],
              [0.5, 1.05, densities.max() * 4, 12.0])
    try:
        popt, _ = curve_fit(logistic_logx, densities, accs, p0=p0, bounds=bounds, maxfev=10000)
    except (RuntimeError, ValueError):
        popt = p0
    grid = np.geomspace(densities.min(), densities.max(), 200)
    return grid, logistic_logx(grid, *popt)


def main() -> None:
    df = pd.read_csv(SUMMARY)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    fig.patch.set_facecolor("white")

    for model, style in FRONTIER.items():
        sub = df[(df.model == model) & (df.vocab == "huge")].sort_values("density")
        if sub.empty:
            continue
        x = sub["density"].to_numpy(dtype=float)
        y = sub["accuracy_mean"].to_numpy(dtype=float)
        ax.scatter(
            x, y, color=style["color"], s=28, alpha=0.55,
            edgecolor="white", linewidth=0.6, zorder=3,
        )
        gx, gy = fit_curve(x, y)
        ax.plot(
            gx, gy,
            color=style["color"], linewidth=2.5, linestyle="-",
            label=style["label"],
            zorder=4,
        )

    # Mark the 2025 paper's old ceiling for context
    ax.axvline(500, color="#666666", linestyle=":", linewidth=1, alpha=0.55, zorder=1)
    ax.text(
        510, 0.04, "old paper ceiling",
        fontsize=8.5, color="#555555", style="italic", va="bottom", ha="left",
    )

    ax.set_xscale("log")
    ax.set_xlim(8, 12000)
    ax.set_ylim(0, 1.02)

    xticks = [10, 100, 500, 1000, 10000]
    ax.set_xticks(xticks)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    for tick in ax.get_xticklabels():
        if tick.get_text() == "500":
            tick.set_fontweight("bold")
            tick.set_color("#444444")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))

    ax.set_xlabel("number of constraint keywords (N)", fontsize=11)
    ax.set_ylabel("accuracy (mean of 5 seeds)", fontsize=11)
    ax.set_title(
        "2026 frontier: how far past the old ceiling can each model go?",
        fontsize=12.5, pad=12, weight="semibold",
    )

    ax.grid(True, which="major", axis="y", linestyle="-", alpha=0.2)
    ax.grid(True, which="major", axis="x", linestyle="-", alpha=0.15)
    ax.set_axisbelow(True)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    ax.legend(loc="lower left", frameon=True, fontsize=10, framealpha=0.95, edgecolor="none")

    fig.text(
        0.99, 0.01,
        "measured May 2026 · huge vocab (10k unique terms)",
        fontsize=8, color="#666666", ha="right", style="italic",
    )

    fig.tight_layout()
    fig.savefig(OUT, dpi=180, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
