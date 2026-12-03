"""Plot real Brace Yourself results from finalized analysis tables."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SOURCE = Path("results/tables/main+topup")
DEST = Path("results/figures/main+topup")
DEST.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(SOURCE / "accuracy_summary.csv")
h3 = pd.read_csv(SOURCE / "h3_order_interaction.csv")

models = ["qwen3-4b", "gemma3-4b", "phi4-mini", "llama31-8b"]
names = ["Qwen 3", "Gemma 3", "Phi-4-mini", "Llama 3.1"]
tasks = ["gsm8k", "last_letter", "sports_understanding"]
task_names = ["GSM8K", "Last Letter", "Sports Understanding"]

conditions = [
    "free_ra", "free_ar",
    "prompted_ra", "prompted_ar",
    "enforced_ra", "enforced_ar",
]
labels = [
    "Free\nR→A", "Free\nA→R",
    "Prompted\nR→A", "Prompted\nA→R",
    "Enforced\nR→A", "Enforced\nA→R",
]

# 1. Accuracy heatmap: all core conditions and tasks.
fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))

for ax, task, task_name in zip(axes, tasks, task_names, strict=True):
    subset = df[df["task"] == task]
    matrix = subset.pivot(
        index="model", columns="condition", values="accuracy"
    ).reindex(index=models, columns=conditions)

    assert matrix.notna().all().all(), f"Missing data: {task}"

    img = ax.imshow(matrix.to_numpy() * 100, vmin=0, vmax=100,
                    cmap="viridis", aspect="auto")
    ax.set_title(task_name, fontsize=13, weight="bold")
    ax.set_xticks(range(6), labels, fontsize=8)
    ax.set_yticks(range(4), names, fontsize=9)

    for i in range(4):
        for j in range(6):
            val = matrix.iloc[i, j] * 100
            ax.text(
                j, i, f"{val:.1f}",
                ha="center", va="center", fontsize=8,
                color="white" if val < 55 else "black"
            )

fig.colorbar(img, ax=axes, shrink=0.7, label="Accuracy (%)")
fig.suptitle("Reasoning Accuracy Across Output Formats",
             fontsize=16, weight="bold")
fig.savefig(DEST / "accuracy_grid.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# 2. H3: paired standard vs neutral order effects.
paired = h3.set_index("model").reindex(models)
assert paired["n"].notna().all(), "Missing model in H3 table"

x = np.arange(len(models))
width = 0.34

fig, ax = plt.subplots(figsize=(10, 5.5))
ax.bar(
    x - width / 2,
    paired["standard_order_effect"] * 100,
    width, label="Standard keys",
)
ax.bar(
    x + width / 2,
    paired["neutral_order_effect"] * 100,
    width, label="Neutral keys",
)

ax.axhline(0, color="black", linewidth=0.8)
ax.set_xticks(x, names)
ax.set_ylabel("Answer-first minus reasoning-first (percentage points)")
ax.set_title("H3: Does Neutral Key Naming Reduce the Order Penalty?")
ax.legend()
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

for i, row in enumerate(paired.itertuples()):
    ax.text(
        i, 0.98,
        f"Interaction: {row.interaction * 100:+.1f} pp\n"
        f"95% CI [{row.ci_low * 100:+.1f}, {row.ci_high * 100:+.1f}]",
        ha="center", va="top", fontsize=8,
        transform=ax.get_xaxis_transform(),
    )

fig.tight_layout()
fig.savefig(
    DEST / "neutral_key_comparison.png",
    dpi=300, bbox_inches="tight"
)
plt.close(fig)

# 3. Output length by task, using only six core conditions.
fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))

for ax, task, task_name in zip(axes, tasks, task_names, strict=True):
    subset = df[(df["task"] == task) & df["condition"].isin(conditions)]
    matrix = subset.pivot(
        index="model", columns="condition",
        values="mean_output_tokens"
    ).reindex(index=models, columns=conditions)

    assert matrix.notna().all().all(), f"Missing token data: {task}"

    x = np.arange(len(models))
    width = 0.12

    for j, condition in enumerate(conditions):
        ax.bar(
            x + (j - 2.5) * width,
            matrix[condition], width,
            label=labels[j].replace("\n", " ")
        )

    ax.set_title(task_name, fontsize=13, weight="bold")
    ax.set_xticks(x, names, rotation=25, ha="right")
    ax.set_ylabel("Mean output tokens")
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

handles, legend_labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles, legend_labels, loc="lower center",
    ncol=6, fontsize=9, bbox_to_anchor=(0.5, 0.01)
)
fig.suptitle("Response Length Across Output Conditions",
             fontsize=16, weight="bold")
fig.subplots_adjust(bottom=0.23, top=0.87, wspace=0.3)
fig.savefig(DEST / "output_length.png", dpi=300, bbox_inches="tight")
plt.close(fig)

for name in (
    "accuracy_grid.png",
    "neutral_key_comparison.png",
    "output_length.png",
):
    print("PASS:", DEST / name)
