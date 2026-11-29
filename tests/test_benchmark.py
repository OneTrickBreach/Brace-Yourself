"""The benchmark's output checks (scripts/benchmark.py). No GPU: only the pure helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import benchmark  # noqa: E402


@pytest.mark.parametrize("output,want", [
    ('{"reasoning": "x", "answer": 18}', "18"),
    ('{"answer": "$1,250"}', "1250"),
    ('{"answer": 18.0}', "18.0"),
    # valid JSON, junk answer: the grammar forced a string the model did not mean to write
    ('{"answer": "fmt", "reasoning": "..."}', None),
    ('{"answer": ": 8", "reasoning": "..."}', None),
    ('{"answer": "reasoning"}', None),
    ('{"answer": true}', None),
    ('not json', None),
])
def test_json_answer_must_be_a_plain_number(output, want):
    assert benchmark.answer_value(output, json_output=True) == want


def test_free_text_answer_is_the_last_answer_marker():
    assert benchmark.answer_value("Answer: 3\nReasoning: ...\nAnswer: $1,000", False) == "1000"
    assert benchmark.answer_value("Reasoning only", False) is None


def test_canned_answers_are_flagged():
    """Llama in compact JSON answered 374 or 486 for nearly every question: numeric, so not
    malformed, but the top-answer share exposes it."""
    assert benchmark.top_answer_share(["374", "374", "374.0", "486", None]) == 0.75
    assert benchmark.top_answer_share(["1", "2", "3", "4"]) == 0.25
    assert benchmark.top_answer_share([None, None]) == 0.0


def test_same_number_and_whitespace_helpers():
    assert benchmark.same_number("18.0", "18") and not benchmark.same_number(None, "18")
    assert benchmark.longest_ws_run('{\n      "a": 1}') == 7
    assert benchmark.parse_whitespace("compact") == {"disable_any_whitespace": True,
                                                     "max_whitespace": None}
    assert benchmark.parse_whitespace("8")["max_whitespace"] == 8
