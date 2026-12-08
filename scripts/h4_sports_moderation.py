
"""Generate H4 descriptive results and figure from scored accuracy summaries."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = ROOT / "results/tables/main+topup"
FIGURE_DIR = ROOT / "results/figures/main+topup"

TASKS = ["gsm8k", "last_letter", "sports_understanding"]


def main():
    df = pd.read_csv(TABLE_DIR / "accuracy_summary.csv")
    df = df[df["condition"].isin(["enforced_ra", "enforced_ar"])]

    pivot = df.pivot(
        index=["model", "task"],
        columns="condition",
        values="accuracy",
    )

    pivot["order_penalty_pp"] = (
        pivot["enforced_ra"] - pivot["enforced_ar"]
    ) * 100

    # Save H4 descriptive statistics
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    output_csv = TABLE_DIR / "h4_sports_moderation.csv"
    pivot[["order_penalty_pp"]].reset_index().to_csv(
        output_csv, index=False
    )

    # Generate H4 figure
    chart = pivot["order_penalty_pp"].unstack("task")
    chart = chart[TASKS]
    chart.columns = ["GSM8K", "Last Letter", "Sports Understanding"]  # legend labels

    ax = chart.plot(kind="bar", figsize=(11, 6), width=0.75)

    ax.set_ylabel("Accuracy drop (percentage points)")
    ax.set_xlabel("Model")
    ax.set_title("H4: Field-order penalty by task (enforced JSON)")
    ax.tick_params(axis="x", rotation=0)
    ax.axhline(0, linewidth=0.8, color="black")

    ax.legend(
        title="Task",
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=3,
    )

    plt.tight_layout()

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    output_png = FIGURE_DIR / "h4_sports_moderation.png"
    plt.savefig(output_png, dpi=220, bbox_inches="tight")
    plt.close()

    print(f"Saved: {output_csv}")
    print(f"Saved: {output_png}")


if __name__ == "__main__":
    main()
