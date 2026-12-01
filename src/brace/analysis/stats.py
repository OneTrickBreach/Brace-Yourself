"""Statistical inference (M1 §5 "Inference").

- Wilson 95% confidence intervals for every accuracy.
- Paired exact McNemar tests within model × task, with Holm correction across ALL pairwise
  comparisons.
- TOST equivalence for H2 against a ±2-percentage-point margin, fixed before results are seen.
- A mixed-effects logistic regression per task: constraint × order fixed effects, model as a
  fixed effect, and item as a random effect.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

H2_MARGIN = 0.02  # ±2 pp, pre-registered in the M1 proposal. Do not change after seeing results.


def wilson_ci(successes: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    lo, hi = proportion_confint(successes, n, alpha=alpha, method="wilson")
    return float(lo), float(hi)


def mcnemar_paired(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> dict[str, float]:
    """Exact McNemar test on paired per-item correctness (same items, two conditions).

    Returns the discordant counts (``a_only``: A right and B wrong; ``b_only``: the reverse),
    the paired accuracy difference (A − B) and the p-value.
    """
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError(f"Unpaired inputs: {a.shape} vs {b.shape}")
    both, a_only = int(np.sum(a & b)), int(np.sum(a & ~b))
    b_only, neither = int(np.sum(~a & b)), int(np.sum(~a & ~b))
    result = mcnemar([[both, a_only], [b_only, neither]], exact=True)
    return {
        "n": int(a.size),
        "a_only": a_only,
        "b_only": b_only,
        "diff": float(a.mean() - b.mean()),
        "pvalue": float(result.pvalue),
    }


def holm(pvalues: Sequence[float], alpha: float = 0.05) -> tuple[list[bool], list[float]]:
    """Holm step-down correction. Returns (reject, adjusted p-values) in input order."""
    reject, p_adj, _, _ = multipletests(list(pvalues), alpha=alpha, method="holm")
    return [bool(r) for r in reject], [float(p) for p in p_adj]



def tost_paired(
    correct_a: Sequence[bool],
    correct_b: Sequence[bool],
    margin: float = H2_MARGIN,
    alpha: float = 0.05,
    task_labels: Sequence[str] | None = None,
    n_bootstrap: int = 10_000,
    seed: int = 6180,
) -> dict[str, Any]:
    """Paired-bootstrap TOST using a task-stratified 90% confidence interval."""
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)

    if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape or not a.size:
        raise ValueError("Inputs must be nonempty, paired 1D arrays")
    if not 0 < margin < 1 or not 0 < alpha < 0.5:
        raise ValueError("Invalid margin or alpha")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")

    differences = a.astype(float) - b.astype(float)
    n = len(differences)

    if task_labels is None:
        strata = [np.arange(n)]
    else:
        labels = np.asarray(task_labels)
        if labels.ndim != 1 or len(labels) != n:
            raise ValueError("task_labels must match input length")
        strata = [
            np.flatnonzero(labels == label)
            for label in np.unique(labels)
        ]

    rng = np.random.default_rng(seed)
    bootstrap_diffs = np.empty(n_bootstrap)

    for i in range(n_bootstrap):
        total = 0.0
        for indices in strata:
            sampled = rng.choice(indices, size=len(indices), replace=True)
            total += differences[sampled].sum()
        bootstrap_diffs[i] = total / n

    ci_low, ci_high = np.quantile(
        bootstrap_diffs, [alpha, 1 - alpha]
    )

    return {
        "n": n,
        "diff": float(differences.mean()),
        "margin": float(margin),
        "alpha": float(alpha),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "equivalent": bool(ci_low > -margin and ci_high < margin),
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "stratified": task_labels is not None,
    }


def mixed_effects_logit(scored: Any, task: str) -> Any:
    """Bayesian mixed-effects logistic model with an item random intercept.

    Model: correct ~ constraint * order + C(model) + (1 | item_id)
    The fit uses statsmodels variational Bayes.
    """
    import pandas as pd
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

    df = pd.DataFrame(scored).copy()
    required = {"task", "condition", "model", "item_id", "correct"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    core = {
        "free_ra", "free_ar",
        "prompted_ra", "prompted_ar",
        "enforced_ra", "enforced_ar",
    }

    df = df.loc[
        (df["task"] == task) & df["condition"].isin(core)
    ].copy()

    if df.empty:
        raise ValueError(f"No core observations for {task}")

    if df[["task", "condition", "model", "item_id", "correct"]].isna().any().any():
        raise ValueError("Missing observations")

    if df.duplicated(["model", "item_id", "condition"]).any():
        raise ValueError("Duplicate model/item/condition observations")

    df["constraint"] = df["condition"].str.rsplit("_", n=1).str[0]
    df["order"] = df["condition"].str.rsplit("_", n=1).str[1]
    df["correct_num"] = df["correct"].astype(int)

    if not df["correct_num"].isin([0, 1]).all():
        raise ValueError("Correctness must be binary")

    df["constraint"] = pd.Categorical(
        df["constraint"], categories=["free", "prompted", "enforced"]
    )
    df["order"] = pd.Categorical(
        df["order"], categories=["ra", "ar"]
    )

    df["item_id"] = df["item_id"].astype(str)
    df["model"] = df["model"].astype(str)

    formula = (
        "correct_num ~ "
        "C(constraint, Treatment(reference='free'))"
        " * C(order, Treatment(reference='ra'))"
        " + C(model)"
    )

    model = BinomialBayesMixedGLM.from_formula(
        formula,
        {"item": "0 + C(item_id)"},
        df,
        vcp_p=0.5,
        fe_p=2.0,
    )
    return model.fit_vb()
