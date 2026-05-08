"""Callout chart: just the three 2025 paper anchors we re-ran.

For the replication-validation section of the blog post. Same styling family
as the main chart but the legacy trio gets to be the foreground here.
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
OUT = REPO / "analysis" / "blog_legacy_chart.png"

LEGACY = {
    "gpt-4.1": {"label": "GPT-4.1", "color": "#9aa0a6"},
    "claude-sonnet-4-20250514": {"label": "Claude Sonnet 4", "color": "#b8a4c9"},
    "gemini-2.5-pro": {"label": "Gemini 2.5 Pro", "color": "#a8c5b3"},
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

    for model, style in LEGACY.items():
        sub = df[(df.model == model) & (df.vocab == "paper")].sort_values("density")
        if sub.empty:
            continue
        x = sub["density"].to_numpy(dtype=float)
        y = sub["accuracy_mean"].to_numpy(dtype=float)
        ax.scatter(
            x, y, color=style["color"], s=26, alpha=0.55,
            edgecolor="white", linewidth=0.6, zorder=3,
        )
        gx, gy = fit_curve(x, y)
        ax.plot(
            gx, gy,
            color=style["color"], linewidth=2.4, linestyle="-",
            label=style["label"],
            zorder=4,
        )

    ax.set_xscale("log")
    ax.set_xlim(8, 600)
    ax.set_ylim(0, 1.02)

    xticks = [10, 50, 100, 250, 500]
    ax.set_xticks(xticks)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))

    ax.set_xlabel("number of constraint keywords (N)", fontsize=11)
    ax.set_ylabel("accuracy (mean of 5 seeds)", fontsize=11)
    ax.set_title(
        "2025 anchors, re-run: replicating the original IFScale finding",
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
        "measured May 2026 · paper vocab (500 terms) · same step-10 grid as the original paper",
        fontsize=8, color="#666666", ha="right", style="italic",
    )

    fig.tight_layout()
    fig.savefig(OUT, dpi=180, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
