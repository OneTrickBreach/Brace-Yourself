"""Figures for the poster (M2) and paper (M3). Save final versions to results/figures/.

Planned figures:
1. Accuracy grid: constraint (free / prompted / enforced) × order (R→A / A→R) per model
   and task, with Wilson CIs, and the answer-only floor and two-pass reference marked.
2. Neutral-key vs. semantic-key order effect (H3).
3. Order effect by task, comparing reasoning tasks with the Sports control (H4).
4. Usable-answer rate vs. accuracy (the validity–accuracy trade-off).
5. Output length (tokens) by condition (the H2 "shorter reasoning" mechanism).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def plot_accuracy_grid(summary: pd.DataFrame, out_path: Path) -> None:
    raise NotImplementedError("TODO: figure 1")
