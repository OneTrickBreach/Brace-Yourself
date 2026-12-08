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


def test_summarize_end_to_end(tmp_path):
    """Synthetic key + filled sheets -> majority on shared rows, the shared file, the table."""
    rows = ea.draw(fake_records())
    key = tmp_path / "key.csv"
    with open(key, "w", encoding="utf-8", newline="") as f:
        w = ea.csv.DictWriter(f, fieldnames=ea.KEY_FIELDS)
        w.writeheader()
        w.writerows({k: r[k] for k in ea.KEY_FIELDS} for r in rows)
    shared = [r["audit_id"] for r in rows if r["shared"] == "yes"]
    split = {shared[0]: ("parse_failure", "parse_failure", "other"),   # 2-1 majority
             shared[1]: ("escaping", "other", "truncation")}           # no majority
    sheets = []
    for c, coder in enumerate(ea.CODERS):
        path = tmp_path / f"error_audit_sheet_{coder}.csv"
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            w = ea.csv.DictWriter(f, fieldnames=["audit_id", "code", "second_code",
                                                 "reaches_gold"])
            w.writeheader()
            for r in rows:
                if r["coder"] in (coder, "all"):
                    code = split.get(r["audit_id"], ("reasoning_error",) * 3)[c]
                    w.writerow({"audit_id": r["audit_id"], "code": code, "second_code": "",
                                "reaches_gold": "yes" if c else "no"})
        sheets.append(path)
    out, shared_out, table = (tmp_path / n for n in ("out.csv", "shared.csv", "table.csv"))
    ea.cmd_summarize(sheets, key, out, shared_out, table)

    got = {r["audit_id"]: r for r in ea.csv.DictReader(open(out, encoding="utf-8"))}
    assert len(got) == len(rows)
    assert got[shared[0]]["code"] == "parse_failure" and got[shared[0]]["coded_by"] == "all"
    assert got[shared[1]]["code"] == "disagree"
    assert got[shared[2]]["reaches_gold"] == "yes"  # 2 of 3 coders said yes
    assert len(list(ea.csv.DictReader(open(shared_out, encoding="utf-8")))) == 3 * ea.N_SHARED
    tab = list(ea.csv.DictReader(open(table, encoding="utf-8")))
    assert sum(int(t["n"]) for t in tab) == len(rows)
    assert sum(int(t["disagree"]) for t in tab) == 1
    assert {(t["stratum"], t["condition"]) for t in tab} >= {("json_cost", "enforced_ra"),
                                                             ("order", "enforced_ar")}
