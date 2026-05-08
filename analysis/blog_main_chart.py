"""Main blog-post chart: legacy anchors + frontier models on one axis.

Legacy anchors (paper vocab, N=10..500): faded background lines, set the
context — these are the still-extant models from the original paper.

Frontier models (huge vocab, N=10..10000): bold foreground lines that show
how much further the new generation can go before instruction-following
degrades.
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
OUT = REPO / "analysis" / "blog_main_chart.png"

LEGACY = {
    "gpt-4.1": {"label": "GPT-4.1", "color": "#9aa0a6"},
    "claude-sonnet-4-20250514": {"label": "Claude Sonnet 4", "color": "#b8a4c9"},
    "gemini-2.5-pro": {"label": "Gemini 2.5 Pro", "color": "#a8c5b3"},
}

FRONTIER = {
    "gpt-5.5": {"label": "GPT-5.5", "color": "#10a37f"},
    "claude-opus-4-7": {"label": "Claude Opus 4.7", "color": "#d97757"},
    "gemini-3.1-pro-preview": {"label": "Gemini 3.1 Pro", "color": "#4285f4"},
    "deepseek-v4-pro": {"label": "DeepSeek V4 Pro", "color": "#7e57c2"},
}


def logistic_logx(x: np.ndarray, lmin: float, lmax: float, x0: float, k: float) -> np.ndarray:
    """4-parameter logistic in log-x. Smooth monotonic decay from lmax→lmin
    with inflection at x0 (density) and steepness k."""
    return lmin + (lmax - lmin) / (1 + (x / x0) ** k)


def fit_curve(densities: np.ndarray, accs: np.ndarray) -> np.ndarray:
    """Fit logistic; return predictions on a dense grid spanning the input range."""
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

    fig, ax = plt.subplots(figsize=(12, 7))
    fig.patch.set_facecolor("white")

    # Legacy anchors first (background)
    for model, style in LEGACY.items():
        sub = df[(df.model == model) & (df.vocab == "paper")].sort_values("density")
        if sub.empty:
            continue
        x = sub["density"].to_numpy(dtype=float)
        y = sub["accuracy_mean"].to_numpy(dtype=float)
        ax.scatter(x, y, color=style["color"], s=12, alpha=0.4, zorder=2)
        gx, gy = fit_curve(x, y)
        ax.plot(
            gx, gy,
            color=style["color"], linewidth=1.6, linestyle="--", alpha=0.85,
            label=f"{style['label']} (paper anchor, our re-run)",
            zorder=3,
        )

    # Frontier models (foreground)
    for model, style in FRONTIER.items():
        sub = df[(df.model == model) & (df.vocab == "huge")].sort_values("density")
        if sub.empty:
            continue
        x = sub["density"].to_numpy(dtype=float)
        y = sub["accuracy_mean"].to_numpy(dtype=float)
        ax.scatter(
            x, y, color=style["color"], s=28, alpha=0.55,
            edgecolor="white", linewidth=0.6, zorder=4,
        )
        gx, gy = fit_curve(x, y)
        ax.plot(
            gx, gy,
            color=style["color"], linewidth=2.6, linestyle="-",
            label=style["label"],
            zorder=5,
        )

    # Reference line: original paper's ceiling
    ax.axvline(500, color="#666666", linestyle=":", linewidth=1, alpha=0.6, zorder=1)
    ax.text(
        510, 0.08, "original paper's\nceiling",
        fontsize=9, color="#555555", style="italic", va="bottom", ha="left",
    )

    ax.set_xscale("log")
    ax.set_xlim(8, 12000)
    ax.set_ylim(0, 1.02)

    xticks = [10, 100, 500, 1000, 10000]
    ax.set_xticks(xticks)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    # Emphasize N=500 — the original paper's ceiling
    for tick in ax.get_xticklabels():
        if tick.get_text() == "500":
            tick.set_fontweight("bold")
            tick.set_color("#444444")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))

    ax.set_xlabel("number of constraint keywords (N)", fontsize=12)
    ax.set_ylabel("accuracy (mean of 5 seeds)", fontsize=12)
    ax.set_title(
        "IFScale-2026: how many constraints can a frontier model satisfy at once?",
        fontsize=14, pad=16, weight="semibold",
    )

    ax.grid(True, which="major", axis="y", linestyle="-", alpha=0.2)
    ax.grid(True, which="major", axis="x", linestyle="-", alpha=0.15)
    ax.set_axisbelow(True)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    leg = ax.legend(
        loc="lower left", frameon=True, fontsize=10,
        framealpha=0.95, edgecolor="none",
    )
    leg.set_zorder(10)

    fig.text(
        0.99, 0.01,
        "all data measured in May 2026 · frontier: huge vocab (10k terms) · "
        "paper anchors: paper vocab (500 terms), re-run against the original 2025 model releases",
        fontsize=8, color="#666666", ha="right", style="italic",
    )

    fig.tight_layout()
    fig.savefig(OUT, dpi=180, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
