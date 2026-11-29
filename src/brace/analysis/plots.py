"""Figures for the Brace Yourself M2 poster and M3 paper."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from brace.analysis.stats import wilson_ci


CORE_CONDITIONS = [
    "free_ra", "free_ar",
    "prompted_ra", "prompted_ar",
    "enforced_ra", "enforced_ar",
]

LABELS = {
    "free_ra": "Free\nR→A",
    "free_ar": "Free\nA→R",
    "prompted_ra": "Prompted\nR→A",
    "prompted_ar": "Prompted\nA→R",
    "enforced_ra": "Enforced\nR→A",
    "enforced_ar": "Enforced\nA→R",
}


def plot_accuracy_grid(summary: pd.DataFrame, out_path: Path) -> None:
    """Plot accuracy and Wilson 95% CIs for each model/task combination.

    Accepts either item-level scored records with a 'correct' column,
    or aggregated records containing 'n' and 'n_correct'.
    """
    required = {"model", "task", "condition"}
    if not required.issubset(summary.columns):
        raise ValueError(f"Missing columns: {required - set(summary.columns)}")

    if "correct" in summary.columns:
        grouped = (
            summary.groupby(["model", "task", "condition"], as_index=False)
            .agg(n=("correct", "size"), n_correct=("correct", "sum"))
        )
    else:
        grouped = summary.copy()
        if not {"n", "n_correct"}.issubset(grouped.columns):
            raise ValueError("Expected 'correct' or both 'n' and 'n_correct'")

    models = sorted(grouped["model"].unique())
    tasks = sorted(grouped["task"].unique())

    if not models or not tasks:
        raise ValueError("No model/task data available")

    fig, axes = plt.subplots(
        len(tasks),
        len(models),
        figsize=(5 * len(models), 3.5 * len(tasks)),
        squeeze=False,
        sharey=True,
    )

    for row, task in enumerate(tasks):
        for col, model in enumerate(models):
            ax = axes[row, col]
            subset = grouped[
                (grouped["task"] == task) &
                (grouped["model"] == model)
            ].set_index("condition")

            for index, condition in enumerate(CORE_CONDITIONS):
                if condition not in subset.index:
                    continue

                record = subset.loc[condition]
                n = int(record["n"])
                successes = int(record["n_correct"])

                if n == 0:
                    continue

                accuracy = successes / n
                lower, upper = wilson_ci(successes, n)

                ax.bar(index, accuracy * 100)
                ax.errorbar(
                    index,
                    accuracy * 100,
                    yerr=[
                        [(accuracy - lower) * 100],
                        [(upper - accuracy) * 100],
                    ],
                    fmt="none",
                    capsize=3,
                    ecolor="black",
                )

            # Reference lines for controls, where available
            for condition, linestyle, label in [
                ("answer_only", "--", "Answer only"),
                ("two_pass", ":", "Two pass"),
            ]:
                if condition in subset.index:
                    rec = subset.loc[condition]
                    reference_accuracy = (
                        rec["n_correct"] / rec["n"] * 100
                    )
                    ax.axhline(
                        reference_accuracy,
                        linestyle=linestyle,
                        linewidth=1.5,
                        label=label,
                    )

            ax.set_title(f"{model} | {task}")
            ax.set_xticks(range(len(CORE_CONDITIONS)))
            ax.set_xticklabels(
                [LABELS[c] for c in CORE_CONDITIONS],
                fontsize=8,
            )
            ax.set_ylim(0, 100)
            ax.set_ylabel("Accuracy (%)")
            ax.grid(axis="y", alpha=0.2)

            if ax.get_legend_handles_labels()[1]:
                ax.legend(fontsize=8)

    fig.suptitle("Accuracy by Output Format and Field Order", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.97))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_failure_breakdown(scored: pd.DataFrame, out_path: Path) -> None:
    """Plot failure categories by condition, separately for each model and task."""
    required = {"model", "task", "condition", "bucket"}
    if not required.issubset(scored.columns):
        raise ValueError(f"Missing columns: {required - set(scored.columns)}")

    buckets = ["correct", "wrong", "format_fail", "truncated"]

    grouped = (
        scored.groupby(["model", "task", "condition", "bucket"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=buckets, fill_value=0)
    )

    models = sorted(scored["model"].unique())
    tasks = sorted(scored["task"].unique())

    fig, axes = plt.subplots(
        len(tasks), len(models),
        figsize=(5 * len(models), 3.5 * len(tasks)),
        squeeze=False,
        sharey=True,
    )

    for row, task in enumerate(tasks):
        for col, model in enumerate(models):
            ax = axes[row, col]
            x = np.arange(len(CORE_CONDITIONS))
            bottom = np.zeros(len(CORE_CONDITIONS))

            for bucket in buckets:
                values = []
                for condition in CORE_CONDITIONS:
                    key = (model, task, condition)
                    if key in grouped.index:
                        counts = grouped.loc[key]
                        total = counts.sum()
                        values.append(
                            counts[bucket] / total * 100 if total else 0
                        )
                    else:
                        values.append(0)

                values = np.array(values)
                ax.bar(
                    x, values, bottom=bottom,
                    label=bucket.replace("_", " ").title()
                )
                bottom += values

            ax.set_title(f"{model} | {task}")
            ax.set_xticks(x)
            ax.set_xticklabels(
                [LABELS[c] for c in CORE_CONDITIONS],
                fontsize=8,
            )
            ax.set_ylim(0, 100)
            ax.set_ylabel("Responses (%)")
            ax.grid(axis="y", alpha=0.2)

            if row == 0 and col == len(models) - 1:
                ax.legend(fontsize=8, loc="upper left",
                          bbox_to_anchor=(1.02, 1))

    fig.suptitle("Failure Analysis by Output Format and Field Order",
                 fontsize=14)
    fig.tight_layout(rect=(0, 0, 0.88, 0.97))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

def plot_output_length(scored: pd.DataFrame, out_path: Path) -> None:
    """Plot average output token length by condition, separately for each model and task."""
    required = {"model", "task", "condition", "n_output_tokens"}
    if not required.issubset(scored.columns):
        raise ValueError(f"Missing columns: {required - set(scored.columns)}")

    grouped = (
        scored.groupby(["model", "task", "condition"], as_index=False)
        .agg(mean_tokens=("n_output_tokens", "mean"))
    )

    models = sorted(grouped["model"].unique())
    tasks = sorted(grouped["task"].unique())

    fig, axes = plt.subplots(
        len(tasks),
        len(models),
        figsize=(5 * len(models), 3.5 * len(tasks)),
        squeeze=False,
        sharey=True,
    )

    for row, task in enumerate(tasks):
        for col, model in enumerate(models):
            ax = axes[row, col]
            subset = grouped[
                (grouped["task"] == task) & (grouped["model"] == model)
            ].set_index("condition")

            values = []
            for condition in CORE_CONDITIONS:
                if condition in subset.index:
                    values.append(float(subset.loc[condition, "mean_tokens"]))
                else:
                    values.append(0.0)

            x = np.arange(len(CORE_CONDITIONS))
            ax.bar(x, values)

            ax.set_title(f"{model} | {task}")
            ax.set_xticks(x)
            ax.set_xticklabels([LABELS[c] for c in CORE_CONDITIONS], fontsize=8)
            ax.set_ylabel("Average output tokens")
            ax.grid(axis="y", alpha=0.2)

    fig.suptitle("Output Length by Output Format and Field Order", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.97))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_neutral_key_comparison(
    scored: pd.DataFrame, out_path: Path
) -> None:
    """Compare standard and neutral JSON keys across models and tasks."""
    required = {"model", "task", "condition", "correct"}
    missing = required - set(scored.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    comparisons = [
        ("enforced_ra", "enforced_ra_neutral", "R→A"),
        ("enforced_ar", "enforced_ar_neutral", "A→R"),
    ]

    grouped = (
        scored.groupby(
            ["model", "task", "condition"]
        )["correct"]
        .mean()
    )

    models = sorted(scored["model"].unique())
    tasks = sorted(scored["task"].unique())

    fig, axes = plt.subplots(
        len(tasks),
        len(models),
        figsize=(5 * len(models), 3.5 * len(tasks)),
        squeeze=False,
        sharey=True,
    )

    for row, task in enumerate(tasks):
        for col, model in enumerate(models):
            ax = axes[row, col]

            x = np.arange(len(comparisons))
            width = 0.35

            standard = []
            neutral = []

            for normal_cond, neutral_cond, _ in comparisons:
                standard.append(
                    grouped.get((model, task, normal_cond), np.nan)
                )
                neutral.append(
                    grouped.get((model, task, neutral_cond), np.nan)
                )

            ax.bar(
                x - width / 2,
                np.array(standard) * 100,
                width,
                label="Standard keys",
            )
            ax.bar(
                x + width / 2,
                np.array(neutral) * 100,
                width,
                label="Neutral keys",
            )

            ax.set_title(f"{model} | {task}")
            ax.set_xticks(x)
            ax.set_xticklabels(
                [label for _, _, label in comparisons]
            )
            ax.set_ylim(0, 100)
            ax.set_ylabel("Accuracy (%)")
            ax.grid(axis="y", alpha=0.2)

            if row == 0 and col == len(models) - 1:
                ax.legend(
                    fontsize=8,
                    loc="upper left",
                    bbox_to_anchor=(1.02, 1),
                )

    fig.suptitle(
        "Effect of JSON Key Names on Accuracy",
        fontsize=14,
    )
    fig.tight_layout(rect=(0, 0, 0.85, 0.97))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


