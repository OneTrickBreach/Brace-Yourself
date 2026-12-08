"""Generate Brace Yourself analysis tables and poster figures.

Usage:
    python3 scripts/analyze.py --demo
    python3 scripts/analyze.py --experiment main
    python3 scripts/analyze.py --experiment main topup    # pooled: all 1,319 GSM8K items
    python3 scripts/analyze.py --experiment main --fit-mixed

Demo output is synthetic and must not be reported as experimental evidence.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from brace.analysis.stats import (
    holm,
    mcnemar_paired,
    mixed_effects_logit,
    tost_paired,
    wilson_ci,
)
from brace.config import RESULTS_DIR

CORE = [
    "free_ra", "free_ar",
    "prompted_ra", "prompted_ar",
    "enforced_ra", "enforced_ar",
]
BUCKETS = ["correct", "wrong", "format_fail", "truncated"]
COLORS = {
    "correct": "#27865B",
    "wrong": "#D99A36",
    "format_fail": "#C84B4B",
    "truncated": "#747D94",
}


def load_scored(directory: Path) -> pd.DataFrame:
    rows = []
    files = sorted(directory.rglob("*.jsonl"))
    if not files:
        raise FileNotFoundError(
            f"No scored JSONL files found in {directory}"
        )

    for path in files:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))

    if not rows:
        raise ValueError(f"No scored records in {directory}")

    df = pd.DataFrame(rows)
    if "pass" in df.columns and "condition" in df.columns:
        df = df.loc[
            (df["condition"] != "two_pass")
            | (df["pass"] == 2)
        ].copy()
    return df


def make_demo() -> pd.DataFrame:
    """Produce deterministic, explicitly synthetic analysis inputs."""
    rng = np.random.default_rng(6180)
    rows = []
    models = [
        "gemma3-4b", "llama31-8b",
        "phi4-mini", "qwen3-4b",
    ]
    tasks = [
        "gsm8k", "sports_understanding", "last_letter"
    ]
    conditions = CORE + [
        "enforced_ra_neutral",
        "enforced_ar_neutral",
    ]

    for model_i, model in enumerate(models):
        for task in tasks:
            for item_i in range(40):
                item_id = f"{task}-demo-{item_i:04d}"
                difficulty = rng.normal(0, 0.25)

                for condition in conditions:
                    if (
                        "neutral" in condition
                        and task == "sports_understanding"
                    ):
                        continue

                    base = 0.69 - 0.035 * model_i
                    penalty = {
                        "free_ra": 0.00,
                        "free_ar": -0.025,
                        "prompted_ra": -0.04,
                        "prompted_ar": -0.055,
                        "enforced_ra": -0.02,
                        "enforced_ar": -0.035,
                        "enforced_ra_neutral": -0.025,
                        "enforced_ar_neutral": -0.04,
                    }[condition]

                    p = np.clip(base + penalty + difficulty, 0.05, 0.95)
                    truncated = bool(rng.random() < 0.02)
                    format_fail = (
                        not truncated
                        and condition.startswith("prompted")
                        and rng.random() < 0.08
                    )
                    correct = (
                        not truncated
                        and not format_fail
                        and rng.random() < p
                    )

                    if truncated:
                        bucket = "truncated"
                    elif format_fail:
                        bucket = "format_fail"
                    elif correct:
                        bucket = "correct"
                    else:
                        bucket = "wrong"

                    rows.append({
                        "model": model,
                        "task": task,
                        "item_id": item_id,
                        "condition": condition,
                        "correct": bool(correct),
                        "usable": bool(correct),
                        "bucket": bucket,
                        "truncated": bool(truncated),
                        "lenient_correct": bool(correct),
                        "n_output_tokens": int(rng.integers(20, 180)),
                        "latency_s": float(rng.uniform(0.2, 2.0)),
                    })

    return pd.DataFrame(rows)


def validate_scored(df: pd.DataFrame) -> None:
    required = {
        "model", "task", "item_id", "condition",
        "correct", "bucket",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing scoring columns: {sorted(missing)}"
        )

    invalid = set(df["bucket"].dropna()) - set(BUCKETS)
    if invalid:
        raise ValueError(f"Unexpected buckets: {sorted(invalid)}")

    keys = ["model", "task", "item_id", "condition"]
    if df.duplicated(keys).any():
        raise ValueError(
            "Duplicate model/task/item/condition records"
        )


def write_accuracy_table(
    df: pd.DataFrame, output: Path
) -> None:
    rows = []
    for (model, task, condition), group in df.groupby(
        ["model", "task", "condition"], sort=True
    ):
        n = len(group)
        successes = int(group["correct"].sum())
        low, high = wilson_ci(successes, n)

        rows.append({
            "model": model,
            "task": task,
            "condition": condition,
            "n": n,
            "correct": successes,
            "accuracy": successes / n,
            "ci_low": low,
            "ci_high": high,
            "usable_rate": (
                float(group["usable"].mean())
                if "usable" in group else np.nan
            ),
            "format_fail_rate": float(
                (group["bucket"] == "format_fail").mean()
            ),
            "truncation_rate": float(
                (group["bucket"] == "truncated").mean()
            ),
            "mean_output_tokens": (
                float(group["n_output_tokens"].mean())
                if "n_output_tokens" in group else np.nan
            ),
        })

    pd.DataFrame(rows).to_csv(output, index=False)


def write_paired_tests(
    df: pd.DataFrame, output: Path
) -> None:
    rows = []
    core = df.loc[df["condition"].isin(CORE)]

    for (model, task), group in core.groupby(
        ["model", "task"]
    ):
        pivot = group.pivot(
            index="item_id",
            columns="condition",
            values="correct",
        )

        available = [c for c in CORE if c in pivot]

        for a, b in combinations(available, 2):
            paired = pivot[[a, b]].dropna()
            if paired.empty:
                continue

            result = mcnemar_paired(
                paired[a].astype(bool).to_numpy(),
                paired[b].astype(bool).to_numpy(),
            )

            rows.append({
                "model": model,
                "task": task,
                "condition_a": a,
                "condition_b": b,
                **result,
            })

    table = pd.DataFrame(rows)

    if not table.empty:
        reject, adjusted = holm(table["pvalue"].tolist())
        table["pvalue_holm"] = adjusted
        table["reject_holm"] = reject

    table.to_csv(output, index=False)


def write_neutral_key_tests(
    df: pd.DataFrame, output: Path
) -> None:
    """Compare neutral versus standard JSON keys per model and order."""
    rows = []

    for model, group in df.groupby("model"):
        for order in ("ra", "ar"):
            standard = f"enforced_{order}"
            neutral = f"enforced_{order}_neutral"

            subset = group.loc[
                group["condition"].isin([standard, neutral])
            ]

            if subset.empty:
                continue

            pivot = subset.pivot(
                index=["task", "item_id"],
                columns="condition",
                values="correct",
            )

            if not {standard, neutral}.issubset(pivot.columns):
                continue

            paired = pivot[[standard, neutral]].dropna()

            if paired.empty:
                continue

            result = tost_paired(
                paired[standard].astype(bool).to_numpy(),
                paired[neutral].astype(bool).to_numpy(),
                task_labels=paired.index.get_level_values("task"),
            )

            rows.append({
                "model": model,
                "order": order,
                "condition_a": standard,
                "condition_b": neutral,
                **result,
            })

    pd.DataFrame(rows).to_csv(output, index=False)



def write_h2_tests(df: pd.DataFrame, output: Path) -> None:
    """H2: enforced JSON vs free text, R->A, pooled across tasks."""
    rows = []

    for model, group in df.groupby("model"):
        subset = group.loc[
            group["condition"].isin(["enforced_ra", "free_ra"])
        ]

        pivot = subset.pivot(
            index=["task", "item_id"],
            columns="condition",
            values="correct",
        )

        if not {"enforced_ra", "free_ra"}.issubset(pivot.columns):
            continue

        paired = pivot[["enforced_ra", "free_ra"]].dropna()

        if paired.empty:
            continue

        result = tost_paired(
            paired["enforced_ra"].astype(bool).to_numpy(),
            paired["free_ra"].astype(bool).to_numpy(),
            task_labels=paired.index.get_level_values("task"),
        )

        rows.append({
            "model": model,
            "condition_a": "enforced_ra",
            "condition_b": "free_ra",
            **result,
        })

    pd.DataFrame(rows).to_csv(output, index=False)


def write_h3_tests(df: pd.DataFrame, output: Path) -> None:
    """H3: paired neutral-key interaction with stratified bootstrap."""
    conditions = [
        "enforced_ra",
        "enforced_ar",
        "enforced_ra_neutral",
        "enforced_ar_neutral",
    ]
    rows = []
    rng = np.random.default_rng(6180)
    n_bootstrap = 10000

    for model, group in df.groupby("model"):
        subset = group.loc[group["condition"].isin(conditions)]

        if subset.empty:
            continue

        pivot = subset.pivot(
            index=["task", "item_id"],
            columns="condition",
            values="correct",
        )

        if not set(conditions).issubset(pivot.columns):
            continue

        paired = pivot[conditions].dropna()

        if paired.empty:
            continue

        values = paired.astype(float)

        standard = (
            values["enforced_ar"] - values["enforced_ra"]
        )
        neutral = (
            values["enforced_ar_neutral"]
            - values["enforced_ra_neutral"]
        )
        interaction = neutral - standard

        # Resample matched items within each task.
        task_labels = paired.index.get_level_values("task")
        task_groups = [
            interaction.to_numpy()[task_labels == task]
            for task in sorted(task_labels.unique())
        ]

        samples = np.empty(n_bootstrap)

        for b in range(n_bootstrap):
            total = 0.0

            for values_task in task_groups:
                indices = rng.integers(
                    0, len(values_task), size=len(values_task)
                )
                total += values_task[indices].sum()

            samples[b] = total / len(paired)

        low, high = np.percentile(samples, [2.5, 97.5])

        rows.append({
            "model": model,
            "n": len(paired),
            "standard_order_effect": float(standard.mean()),
            "neutral_order_effect": float(neutral.mean()),
            "interaction": float(interaction.mean()),
            "ci_low": float(low),
            "ci_high": float(high),
            "n_bootstrap": n_bootstrap,
        })

    pd.DataFrame(rows).to_csv(output, index=False)


def plot_failure_breakdown(
    df: pd.DataFrame, output: Path
) -> None:
    """Four-panel 100%-stacked outcome chart, one panel per model."""
    core = df.loc[df["condition"].isin(CORE)]
    models = sorted(core["model"].unique())

    if not models:
        raise ValueError("No core conditions available for plotting")

    fig, axes = plt.subplots(
        len(models),
        1,
        figsize=(14, max(4, len(models) * 3.4)),
        sharex=True,
        squeeze=False,
    )

    for row_index, model in enumerate(models):
        ax = axes[row_index, 0]
        subset = core.loc[core["model"] == model]

        counts = pd.crosstab(
            subset["condition"],
            subset["bucket"],
        ).reindex(
            index=CORE,
            columns=BUCKETS,
            fill_value=0,
        )

        totals = counts.sum(axis=1)
        fractions = counts.div(
            totals.replace(0, np.nan),
            axis=0,
        ).fillna(0) * 100

        bottom = np.zeros(len(CORE))

        for bucket in BUCKETS:
            values = fractions[bucket].to_numpy()
            ax.bar(
                CORE,
                values,
                bottom=bottom,
                label=bucket.replace("_", " ").title(),
                color=COLORS[bucket],
                width=0.7,
            )
            bottom += values

        ax.set_ylim(0, 100)
        ax.set_ylabel("Outputs (%)")
        ax.set_title(model, loc="left", fontweight="bold")
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)

    axes[-1, 0].tick_params(axis="x", rotation=25)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.5, 1.0),
    )
    fig.suptitle(
        "Outcome breakdown by model and condition",
        y=1.035,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(
        output,
        dpi=220,
        bbox_inches="tight",
    )
    plt.close(fig)


def write_mixed_models(
    df: pd.DataFrame,
    output_dir: Path,
) -> None:
    for task in sorted(df["task"].unique()):
        try:
            result = mixed_effects_logit(df, task)
            output = output_dir / f"mixed_effects_{task}.txt"
            output.write_text(
                "BinomialBayesMixedGLM, variational Bayes\n\n"
                + str(result.summary())
                + f"\n\nOptimization successful: {result.optim_retvals.success}\n",
                encoding="utf-8",
            )
            print(f"Mixed-effects model fitted: {task}")
        except Exception as exc:
            raise RuntimeError(
                f"Mixed-effects fit failed for {task}"
            ) from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment", nargs="+", default=["main"],
        help="scored experiment(s); several are pooled, e.g. main topup",
    )
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--fit-mixed", action="store_true")
    args = parser.parse_args()

    if args.demo:
        df = make_demo()
        name = "demo"
    else:
        name = "+".join(args.experiment)
        df = pd.concat(
            [load_scored(RESULTS_DIR / "scored" / e) for e in args.experiment],
            ignore_index=True,
        )

    validate_scored(df)

    tables = RESULTS_DIR / "tables" / name
    figures = RESULTS_DIR / "figures" / name
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    write_accuracy_table(
        df, tables / "accuracy_summary.csv"
    )
    write_paired_tests(
        df, tables / "mcnemar_holm.csv"
    )
    write_h2_tests(
        df, tables / "h2_tost.csv"
    )
    write_neutral_key_tests(
        df, tables / "neutral_vs_standard_tost.csv"
    )
    write_h3_tests(
        df, tables / "h3_order_interaction.csv"
    )
    plot_failure_breakdown(
        df, figures / "failure_breakdown_by_model.png"
    )

    if args.fit_mixed:
        write_mixed_models(df, tables)

    print(f"PASS: Analyzed {len(df)} records")
    print(f"Tables: {tables}")
    print(f"Figure: {figures / 'failure_breakdown_by_model.png'}")

    if args.demo:
        print("DEMO ONLY: Results contain synthetic data.")


if __name__ == "__main__":
    main()
