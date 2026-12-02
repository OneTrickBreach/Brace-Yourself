"""The extractor-check helpers (scripts/extractor_check.py). No pilot files needed."""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import extractor_check as ec  # noqa: E402


def row(extracted, gold="18", answer_type="number", correct=None, lenient=None):
    correct = extracted is not None and extracted.strip("$") == gold if correct is None else correct
    return {"answer_type": answer_type, "extracted_answer": extracted, "gold": gold,
            "correct": correct, "lenient_correct": correct if lenient is None else lenient}


def test_compare_normalises_both_sides():
    got = ec.compare(row("$18"), "18 dollars")
    assert got == {"agree": True, "human_correct": True, "strict_agrees": True,
                   "lenient_agrees": True}


def test_compare_none_label():
    assert ec.compare(row(None), "NONE")["agree"]
    assert ec.compare(row(None), "none")["agree"]
    got = ec.compare(row(None, correct=False, lenient=True), "18")  # fenced JSON, say
    assert not got["agree"] and got["human_correct"]
    assert not got["strict_agrees"] and got["lenient_agrees"]


def test_compare_flags_an_extraction_error():
    got = ec.compare(row("75 / 15", gold="5", correct=False), "5")
    assert not got["agree"] and not got["strict_agrees"]


def test_spread_balances_models():
    pool = [{"record": f"{m}/t/c/{i}", "model": m} for m in "abcd" for i in range(5)]
    picked = ec.spread(pool, 6, random.Random(0))
    counts = sorted(sum(r["model"] == m for r in picked) for m in "abcd")
    assert counts == [1, 1, 2, 2]
    assert len({r["record"] for r in picked}) == 6
