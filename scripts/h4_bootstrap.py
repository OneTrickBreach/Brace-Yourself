
"""H4: Compare enforced-JSON order penalties across tasks.

    python scripts/h4_bootstrap.py

Paired resampling within tasks preserves the reasoning-first/
answer-first pairing for each question. Holm correction is applied
across the eight model-by-task comparisons.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import load_scored  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/tables/main+topup/h4_bootstrap.csv"

N_BOOTSTRAP = 10_000
SEED = 6180


def main():
    df = pd.concat(
        [
            load_scored(ROOT / "results/scored/main"),
            load_scored(ROOT / "results/scored/topup"),
        ],
        ignore_index=True,
    )

    df = df[df["condition"].isin(["enforced_ra", "enforced_ar"])]

    rng = np.random.default_rng(SEED)
    rows = []

    for model, group in df.groupby("model"):
        pivot = group.pivot(
            index=["task", "item_id"],
            columns="condition",
            values="correct",
        ).dropna()

        penalties = {}
        for task in ["gsm8k", "last_letter", "sports_understanding"]:
            sub = pivot.xs(task, level="task")
            penalties[task] = (
                sub["enforced_ra"].astype(float).to_numpy()
                - sub["enforced_ar"].astype(float).to_numpy()
            )

        sports = penalties["sports_understanding"]

        for task in ["gsm8k", "last_letter"]:
            other = penalties[task]
            effect = other.mean() - sports.mean()

            # Resample paired-question penalties within each task.
            samples = np.empty(N_BOOTSTRAP)
            for b in range(N_BOOTSTRAP):
                sampled_other = rng.choice(
                    other, size=len(other), replace=True
                ).mean()
                sampled_sports = rng.choice(
                    sports, size=len(sports), replace=True
                ).mean()
                samples[b] = sampled_other - sampled_sports

            low, high = np.percentile(samples, [2.5, 97.5])

            # Approximate two-sided bootstrap p-value based on the
            # centered distribution under the zero-effect null.
            centered = samples - effect
            pvalue = min(
                1.0,
                (np.count_nonzero(
                    np.abs(centered) >= abs(effect)
                ) + 1) / (N_BOOTSTRAP + 1),
            )

            rows.append(
                {
                    "model": model,
                    "comparison": f"{task} minus sports",
                    "difference_pp": effect * 100,
                    "ci_low_pp": low * 100,
                    "ci_high_pp": high * 100,
                    "pvalue": pvalue,
                }
            )

    result = pd.DataFrame(rows)

    # Holm correction across all eight H4 comparisons.
    from statsmodels.stats.multitest import multipletests

    reject, adjusted, _, _ = multipletests(
        result["pvalue"].to_numpy(),
        alpha=0.05,
        method="holm",
    )

    result["pvalue_holm"] = adjusted
    result["reject_holm"] = reject

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT, index=False)

    print(result.round(4).to_string(index=False))
    print(f"\nSaved: {OUTPUT}")


if __name__ == "__main__":
    main()
