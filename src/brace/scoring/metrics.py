"""Per-item scoring and aggregate metrics. Field definitions are in results/README.md.

Primary metrics (M1 §5):
- accuracy: the share of items where ``correct`` is true. Invalid JSON counts as wrong.
- usable-answer rate: correct AND compliant with the requested format.
- parse rate and schema-valid rate: reported separately for the JSON arms.
- order compliance, output tokens, latency, and reasoning–answer agreement (mechanism and cost).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from brace.config import DATA_DIR


def score_record(
    record: dict[str, Any], gold: str, condition_spec: dict[str, Any], task_cfg: dict[str, Any]
) -> dict[str, Any]:
    """Add the scored fields (parsed_ok, schema_valid, emitted_keys, order_compliant,
    extracted_answer, correct, usable, truncated, reasoning_claim, bucket, lenient_correct)
    to one generation record. Field definitions: results/README.md.

    Done when tests/test_fixtures.py::test_score_record_matches_expected passes (it is
    skipped until this exists). Owner: PLAN.md lane C.
    """
    raise NotImplementedError("TODO: combine validity.check_json_output + extract.*")


def score_experiment(
    generations_dir: Path, out_dir: Path, processed_dir: Path = DATA_DIR / "processed"
) -> None:
    """Score every generations JSONL under ``generations_dir`` into ``out_dir``.

    Gold answers come from ``processed_dir`` (tests pass ``tests/fixtures/processed``).
    """
    raise NotImplementedError("TODO: walk generations/<exp>/<model>/<task>/<condition>.jsonl")


def summarize(scored: pd.DataFrame) -> pd.DataFrame:
    """One row per (model, task, condition): n, accuracy (+ Wilson CI), usable rate,
    parse/schema-valid rates, order compliance, mean output tokens, truncation rate.
    """
    raise NotImplementedError("TODO: aggregate table for results/tables/")
