"""Aggregate raw records and emit per-model summary CSVs."""

from __future__ import annotations

from src.aggregation import aggregate, load_records, write_outputs


def main() -> None:
    df = load_records()
    if df.empty:
        print("no records found in results/raw/")
        return
    summary = aggregate(df)
    write_outputs(summary)
    print(f"wrote {len(summary)} (model, density) summaries to results/aggregated/")
    for model, grp in summary.groupby("model"):
        ds = grp["density"].tolist()
        seeds = grp["n_seeds"].max()
        print(f"  {model}: {len(grp)} densities ({min(ds)}..{max(ds)}), max seeds/cell={seeds}")


if __name__ == "__main__":
    main()
