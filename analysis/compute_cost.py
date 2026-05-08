"""Pull every span in the ifscale-2026 AX project and total up what this
experiment cost. AX has cost tracking configured for all the providers we
used, so each LLM span carries `attributes.llm.cost.total` directly — we
just sum and group.

Outputs a JSON summary at analysis/cost_summary.json and prints a table.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "analysis" / "cost_summary.json"

# AX doesn't have built-in pricing for DeepSeek V4 Pro yet, so we apply it
# manually. Rates from DeepSeek's pricing page (the model is in a 75%-off
# promo running through 2026-05-31, which covers our experiment window).
# https://api-docs.deepseek.com/quick_start/pricing
MANUAL_PRICING = {
    "deepseek-v4-pro": {"input_per_M": 0.435, "output_per_M": 0.87},
}


def main() -> None:
    load_dotenv()
    from arize import ArizeClient

    client = ArizeClient()
    space_id = os.environ["ARIZE_SPACE_ID"]

    end = datetime.now(timezone.utc)
    start = end - timedelta(days=45)  # covers the whole experiment window

    df = client.spans.export_to_df(
        space_id=space_id,
        project_name="ifscale-2026",
        start_time=start,
        end_time=end,
    )
    print(f"\npulled {len(df):,} spans")

    # Apply manual pricing for any model AX doesn't price natively (DeepSeek).
    for model, rates in MANUAL_PRICING.items():
        mask = (df["attributes.llm.model_name"] == model) & (df["attributes.llm.cost.total"].isna())
        if not mask.any():
            continue
        prompt_tok = df.loc[mask, "attributes.llm.token_count.prompt"].fillna(0)
        compl_tok = df.loc[mask, "attributes.llm.token_count.completion"].fillna(0)
        df.loc[mask, "attributes.llm.cost.prompt"] = prompt_tok * rates["input_per_M"] / 1e6
        df.loc[mask, "attributes.llm.cost.completion"] = compl_tok * rates["output_per_M"] / 1e6
        df.loc[mask, "attributes.llm.cost.total"] = (
            df.loc[mask, "attributes.llm.cost.prompt"] + df.loc[mask, "attributes.llm.cost.completion"]
        )
        print(f"  applied manual pricing for {model}: {int(mask.sum())} spans")

    # LLM spans only — parent ifscale.cell spans don't carry cost
    llm = df[df["attributes.llm.cost.total"].notna()].copy()
    print(f"  of which {len(llm):,} are LLM spans with cost")

    # Per-model breakdown by llm.model_name (auto-instrumented).
    # Note: Opus 4.7 entries lump together (a) the main IFScale generations
    # being tested and (b) the coherence judge that scored every report.
    grouped = llm.groupby("attributes.llm.model_name").agg(
        n_calls=("attributes.llm.cost.total", "size"),
        cost_total=("attributes.llm.cost.total", "sum"),
        cost_prompt=("attributes.llm.cost.prompt", "sum"),
        cost_completion=("attributes.llm.cost.completion", "sum"),
        tok_prompt=("attributes.llm.token_count.prompt", "sum"),
        tok_completion=("attributes.llm.token_count.completion", "sum"),
    ).sort_values("cost_total", ascending=False)

    grand_total = float(llm["attributes.llm.cost.total"].sum())
    grand_prompt_tok = int(llm["attributes.llm.token_count.prompt"].fillna(0).sum())
    grand_compl_tok = int(llm["attributes.llm.token_count.completion"].fillna(0).sum())

    print("\nper-model cost breakdown:")
    print(f"  {'model':<40} {'calls':>7} {'in tokens':>14} {'out tokens':>14} {'cost USD':>12}")
    for model, row in grouped.iterrows():
        print(
            f"  {str(model)[:40]:<40} "
            f"{int(row['n_calls']):>7,} "
            f"{int(row['tok_prompt'] or 0):>14,} "
            f"{int(row['tok_completion'] or 0):>14,} "
            f"${float(row['cost_total']):>11,.2f}"
        )
    print(f"  {'─' * 95}")
    print(
        f"  {'TOTAL':<40} {len(llm):>7,} "
        f"{grand_prompt_tok:>14,} {grand_compl_tok:>14,} "
        f"${grand_total:>11,.2f}"
    )

    summary = {
        "pulled_at": datetime.now(timezone.utc).isoformat(),
        "n_spans_total": int(len(df)),
        "n_llm_spans": int(len(llm)),
        "grand_total_usd": grand_total,
        "grand_total_input_tokens": grand_prompt_tok,
        "grand_total_output_tokens": grand_compl_tok,
        "per_model": [
            {
                "model": str(model),
                "n_calls": int(row["n_calls"]),
                "cost_total_usd": float(row["cost_total"]),
                "cost_prompt_usd": float(row["cost_prompt"] or 0),
                "cost_completion_usd": float(row["cost_completion"] or 0),
                "input_tokens": int(row["tok_prompt"] or 0),
                "output_tokens": int(row["tok_completion"] or 0),
            }
            for model, row in grouped.iterrows()
        ],
    }
    OUT.write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
