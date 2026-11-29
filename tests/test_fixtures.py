"""Checks for the fake data in tests/fixtures/ (PLAN.md Day 0), plus the target for lane C.

- The fake generations must follow the record format in results/README.md.
- Their JSON outputs must agree with the already-implemented validity checker.
- Once ``score_record`` exists, it must reproduce expected_scores.jsonl. Until then that
  test is skipped, so it never blocks anyone.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from brace.config import load_conditions, load_schema, load_task_config
from brace.data import load_items
from brace.scoring.validity import check_json_output
from brace.utils.io import read_jsonl

FIXTURES = Path(__file__).parent / "fixtures"
GEN_FIELDS = {"item_id", "model", "task", "condition", "pass", "prompt", "output",
              "n_prompt_tokens", "n_output_tokens", "finish_reason", "latency_s"}
BUCKETS = {"correct", "wrong", "format_fail", "truncated"}
CONDITIONS = load_conditions()


def _generations() -> list[dict]:
    return [r for p in sorted((FIXTURES / "generations").rglob("*.jsonl")) for r in read_jsonl(p)]


def _expected() -> list[dict]:
    return read_jsonl(FIXTURES / "expected_scores.jsonl")


def _key(r: dict) -> tuple:
    return r["model"], r["task"], r["condition"], r["item_id"], r["pass"]


def _scored_spec(condition: str) -> dict:
    """The spec that the scored pass follows (pass 2 for two-pass)."""
    spec = CONDITIONS[condition]
    return spec["pass2"] if "pass2" in spec else spec


def test_generation_records_follow_the_format():
    recs = _generations()
    assert recs
    for r in recs:
        assert GEN_FIELDS <= set(r), r["item_id"]
        assert r["condition"] in CONDITIONS
        assert r["finish_reason"] in {"stop", "length"}


def test_every_record_points_at_a_fixture_item():
    ids = {i.id for t in ("gsm8k", "last_letter", "sports_understanding")
           for i in load_items(t, FIXTURES / "processed")}
    assert {r["item_id"] for r in _generations()} <= ids


def test_expected_scores_cover_every_bucket_and_condition():
    exp = _expected()
    assert {e["bucket"] for e in exp} == BUCKETS
    assert {e["condition"] for e in exp} == set(CONDITIONS)
    assert {_key(e) for e in exp} <= {_key(r) for r in _generations()}


def test_fixture_json_agrees_with_validity_checker():
    """Where the expected bucket says the JSON is fine, the real checker must agree."""
    gens = {_key(r): r for r in _generations()}
    for e in _expected():
        spec = _scored_spec(e["condition"])
        if "schema" not in spec or e["bucket"] == "truncated":
            continue
        res = check_json_output(gens[_key(e)]["output"], load_schema(spec["schema"], e["task"]))
        assert res.schema_valid == (e["bucket"] != "format_fail"), e["note"]
        if res.schema_valid:
            assert res.order_compliant == e["order_compliant"], e["note"]


def test_score_record_matches_expected():
    """Lane C's 'done when'. Skipped until brace.scoring.metrics.score_record exists."""
    from brace.scoring.metrics import score_record

    gens = {_key(r): r for r in _generations()}
    for e in _expected():
        rec = gens[_key(e)]
        try:
            out = score_record(rec, e["gold"], CONDITIONS[e["condition"]],
                               load_task_config(e["task"]))
        except NotImplementedError:
            pytest.skip("score_record not written yet (PLAN.md lane C)")
        for field in ("bucket", "correct", "extracted_answer", "lenient_correct"):
            assert out[field] == e[field], f"{field}: {e['note'] or _key(e)}"


def test_fake_scored_is_paired_and_complete():
    sys.path.insert(0, str(FIXTURES))
    from fake_scored import make_fake_scored

    df = make_fake_scored(n_items=20)
    assert set(df["bucket"]) <= BUCKETS
    assert not df.duplicated(["model", "task", "condition", "item_id"]).any()
    per_cell = df.groupby(["model", "task", "condition"]).size()
    assert set(per_cell) == {20}
    assert (df["correct"] <= df["lenient_correct"]).all()
