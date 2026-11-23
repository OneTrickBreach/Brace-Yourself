from __future__ import annotations

import pytest

from brace.analysis.stats import H2_MARGIN, holm, mcnemar_paired, wilson_ci


def test_wilson_ci_known_value():
    lo, hi = wilson_ci(50, 100)
    assert lo == pytest.approx(0.40383, abs=1e-4)
    assert hi == pytest.approx(0.59617, abs=1e-4)


def test_wilson_ci_handles_extremes():
    lo, hi = wilson_ci(0, 20)
    assert lo == pytest.approx(0.0, abs=1e-12) and 0 < hi < 0.2


def test_mcnemar_counts_discordant_pairs():
    a = [True, True, True, False, False, True]
    b = [True, False, False, False, True, True]
    r = mcnemar_paired(a, b)
    assert (r["a_only"], r["b_only"], r["n"]) == (2, 1, 6)
    assert r["diff"] == pytest.approx(1 / 6)
    assert 0 < r["pvalue"] <= 1


def test_mcnemar_rejects_unpaired_inputs():
    with pytest.raises(ValueError):
        mcnemar_paired([True, False], [True])


def test_holm_matches_hand_computation():
    reject, p_adj = holm([0.01, 0.04, 0.03])
    # sorted p: 0.01*3=0.03, 0.03*2=0.06, max(0.04*1, 0.06)=0.06
    assert p_adj == pytest.approx([0.03, 0.06, 0.06])
    assert reject == [True, False, False]


def test_h2_margin_is_preregistered_value():
    assert H2_MARGIN == 0.02
