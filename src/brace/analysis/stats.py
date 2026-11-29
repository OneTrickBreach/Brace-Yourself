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
) -> dict[str, Any]:
    """TOST equivalence test: is the paired accuracy difference within ±``margin``? (H2)

    Equivalence holds if the (1 − 2α) confidence interval for the paired difference lies
    entirely inside (−margin, +margin).

    PLAN.md default (frozen Dec 1): H2 is tested per model, pooled across all 3 tasks. The
    interval is a paired bootstrap over items, stratified by task: 10,000 resamples, seed
    6180. Owner: PLAN.md lane C.
    """
    raise NotImplementedError("TODO: pre-register the paired-difference CI method")


def mixed_effects_logit(scored: Any, task: str) -> Any:
    """Per-task model: correct ~ constraint * order + C(model) + (1 | item).

    TODO(team): choose the implementation. Options: statsmodels ``BinomialBayesMixedGLM``
    (variational Bayes), or lme4 via R / pymer4 (frequentist). Report which one is used.
    """
    raise NotImplementedError("TODO: mixed-effects logistic regression")
