"""Robustness checks vs main on the same 300 GSM8K items (PLAN.md, Dec 4-8).

    python scripts/score.py --experiment robust_long      # and robust_seed1..3, robust_llama_fp16
    python scripts/robustness.py

Writes results/tables/robustness/accuracy.csv (per check, model, condition) and
effects.csv (order and constraint effects per check and model). Checks not scored yet are
skipped. The fp16 Llama reference is reported under the model name llama31-8b.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from brace.config import DATA_DIR, RESULTS_DIR

CORE = [f"{c}_{o}" for c in ("free", "prompted", "enforced") for o in ("ra", "ar")]
CHECKS = {
    "robust_long": "2,048 tokens",
    "robust_seed1": "T=0.7 seed 1",
    "robust_seed2": "T=0.7 seed 2",
    "robust_seed3": "T=0.7 seed 3",
    "robust_llama_fp16": "Llama bf16",
}
BASELINE = "main (greedy, 1,024 tokens)"
EFFECTS = {
    "order_enforced": ("enforced_ar", "enforced_ra"),
    "order_free": ("free_ar", "free_ra"),
    "constraint_ra": ("enforced_ra", "free_ra"),
}


def load_scored(experiment: str) -> pd.DataFrame:
    rows = []
    for path in sorted((RESULTS_DIR / "scored" / experiment).rglob("*.jsonl")):
        with path.open(encoding="utf-8") as handle:
            rows += [json.loads(line) for line in handle if line.strip()]
    return pd.DataFrame(rows)


def robustness_tables(frames: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Accuracy per (check, model, condition) and the effects built from it, in points."""
    df = pd.concat([f.assign(check=name) for name, f in frames.items()], ignore_index=True)
    df["model"] = df["model"].replace({"llama31-8b-fp16": "llama31-8b"})
    df["format_fail"] = df["bucket"] == "format_fail"
    accuracy = (
        df.groupby(["check", "model", "condition"], sort=False)
        .agg(n=("correct", "size"), accuracy=("correct", "mean"),
             truncation_rate=("truncated", "mean"), format_fail_rate=("format_fail", "mean"))
        .reset_index()
    )
    wide = accuracy.pivot_table(index=["check", "model"], columns="condition", values="accuracy")
    effects = pd.DataFrame(
        {name: (wide[a] - wide[b]) * 100 for name, (a, b) in EFFECTS.items()
         if {a, b} <= set(wide.columns)}
    ).reset_index()
    return accuracy, effects


def is_complete(scored: pd.DataFrame, gsm8k_ids: set[str]) -> bool:
    """Every model has all 6 core conditions on exactly the 300 robustness items."""
    if scored.empty:
        return False
    for _, group in scored.groupby("model"):
        for condition in CORE:
            items = set(group.loc[group["condition"] == condition, "item_id"])
            if items != gsm8k_ids:
                return False
    return True


def main() -> None:
    ids = set(json.loads((DATA_DIR / "processed" / "neutral_key_subset.json").read_text()))
    base = load_scored("main")
    keep = (base["task"] == "gsm8k") & base["condition"].isin(CORE) & base["item_id"].isin(ids)
    base = base[keep]
    gsm8k_ids = set(base["item_id"])
    if len(gsm8k_ids) != 300 or not is_complete(base, gsm8k_ids):
        raise SystemExit("main is missing some of the 300 robustness items")
    frames = {BASELINE: base}
    for experiment, label in CHECKS.items():
        scored = load_scored(experiment)
        if not is_complete(scored, gsm8k_ids):
            # Effects compare means over the same items, so a partial check would be unpaired.
            print(f"skip {experiment}: not scored yet or incomplete")
            continue
        frames[label] = scored

    accuracy, effects = robustness_tables(frames)
    out = RESULTS_DIR / "tables" / "robustness"
    out.mkdir(parents=True, exist_ok=True)
    accuracy.to_csv(out / "accuracy.csv", index=False)
    effects.to_csv(out / "effects.csv", index=False)

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(effects.round(1).to_string(index=False))
    print(f"Tables: {Path(out)}")


if __name__ == "__main__":
    main()
