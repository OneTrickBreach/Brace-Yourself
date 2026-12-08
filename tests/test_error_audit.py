"""The error-audit helpers (scripts/error_audit.py). Synthetic records, no scored files."""

from __future__ import annotations

import random
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import error_audit as ea  # noqa: E402

CORE = list(ea.CONDITION_LABEL)


def fake_records(n_items: int = 40, seed: int = 0) -> dict[tuple, dict]:
    """Every model x task x core condition x item, with random correct/wrong buckets."""
    rng = random.Random(seed)
    out = {}
    for model in ea.MODELS:
        for task in ea.TASKS:
            for cond in CORE:
                for i in range(n_items):
                    bucket = "correct" if rng.random() < 0.5 else "wrong"
                    out[(model, task, cond, f"{task}-{i:04d}")] = {
                        "bucket": bucket, "experiment": "main"}
    return out


def test_candidates_follow_the_stratum_rules():
    recs = fake_records()
    cand = ea.candidates(recs)
    for (model, task), keys in cand["json_cost"].items():
        for _, _, cond, item in keys:
            assert cond == "enforced_ra" and recs[(model, task, cond, item)]["bucket"] != "correct"
            assert recs[(model, task, "free_ra", item)]["bucket"] == "correct"
    for (model, task), keys in cand["order"].items():
        for _, _, cond, item in keys:
            assert cond == "enforced_ar"
            assert recs[(model, task, "enforced_ra", item)]["bucket"] == "correct"
    assert {k[2] for keys in cand["prompted"].values() for k in keys} == {"prompted_ra",
                                                                         "prompted_ar"}
    assert {k[2] for keys in cand["free_text"].values() for k in keys} == {"free_ra"}


def test_spread_is_even_over_cells():
    cells = {("m", f"t{i}"): [("m", f"t{i}", "c", f"x{j}") for j in range(10)] for i in range(4)}
    picked = ea.spread(cells, 12, random.Random(1), set())
    assert Counter(k[1] for k in picked) == {f"t{i}": 3 for i in range(4)}


def test_spread_fills_from_other_cells_and_refuses_too_many():
    cells = {("m", "a"): [("m", "a", "c", "1")],
             ("m", "b"): [("m", "b", "c", str(j)) for j in range(5)]}
    assert len(ea.spread(cells, 6, random.Random(1), set())) == 6
    with pytest.raises(ValueError):
        ea.spread(cells, 7, random.Random(1), set())


def test_draw_sizes_disjoint_and_deterministic():
    recs = fake_records()
    rows = ea.draw(recs)
    assert rows == ea.draw(recs)
    assert len(rows) == sum(n for n, _ in ea.STRATA.values()) + ea.N_SHARED
    assert len({r["record"] for r in rows}) == len(rows)
    by_coder = Counter(r["coder"] for r in rows)
    assert by_coder == {"ishan": 50, "pranav": 50, "vivek": 50, "all": ea.N_SHARED}
    assert sum(ea.SHARED_PER_STRATUM.values()) == ea.N_SHARED
    for stratum, (n, _) in ea.STRATA.items():
        own = Counter(r["coder"] for r in rows if r["stratum"] == stratum and r["coder"] != "all")
        assert set(own.values()) == {n // 3}


def test_fleiss_kappa():
    cats = ("a", "b")
    assert ea.fleiss_kappa([["a", "a", "a"], ["b", "b", "b"]], cats) == pytest.approx(1.0)
    # Fleiss (1971)-style hand check: 2 items, one unanimous, one split 2-1
    got = ea.fleiss_kappa([["a", "a", "a"], ["a", "a", "b"]], cats)
    p_bar = (1 + 1 / 3) / 2
    p_e = (5 / 6) ** 2 + (1 / 6) ** 2
    assert got == pytest.approx((p_bar - p_e) / (1 - p_e))


def test_read_sheet_rejects_unknown_codes(tmp_path):
    good = tmp_path / "sheet_vivek.csv"
    good.write_text("audit_id,code,second_code,reaches_gold\n"
                    "EA001,Reasoning_Error,,Yes\n", encoding="utf-8-sig")
    rows = ea.read_sheet(good)
    assert rows["EA001"]["code"] == "reasoning_error" and rows["EA001"]["reaches_gold"] == "yes"
    bad = tmp_path / "sheet_pranav.csv"
    bad.write_text("audit_id,code,second_code,reaches_gold\nEA001,typo,,maybe\n",
                   encoding="utf-8-sig")
    with pytest.raises(SystemExit):
        ea.read_sheet(bad)
