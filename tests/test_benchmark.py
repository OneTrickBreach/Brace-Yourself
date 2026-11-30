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


@pytest.mark.parametrize("output,json_output,want", [
    ('{"reasoning": "x", "answer": "yes"}', True, "yes"),
    ('{"answer": "No.", "reasoning": "x"}', True, "no"),
    ('{"answer": " YES "}', True, "yes"),
    # not a clean label: verbose, wrong word, wrong type, junk
    ('{"answer": "No, it is implausible"}', True, None),
    ('{"answer": "plausible"}', True, None),
    ('{"answer": true}', True, None),
    ('{"answer": "fmt"}', True, None),
    ("Reasoning: ...\nAnswer: No, a goalie does not do that.", False, "no"),
    ("**Answer:** Yes", False, "yes"),
    ("Answer: maybe", False, None),
])
def test_sports_answer_must_be_yes_or_no(output, json_output, want):
    assert benchmark.answer_value(output, json_output, "sports_understanding") == want


def test_free_text_answer_tolerates_markdown_bold():
    assert benchmark.answer_value("Reasoning: ...\n**Answer:** 42", False) == "42"


def test_sports_canned_answers_and_correctness():
    assert benchmark.top_answer_share(["yes", "yes", "no", None]) == 0.667
    assert benchmark.is_correct("no", "no", "sports_understanding")
    assert not benchmark.is_correct(None, "no", "sports_understanding")
    assert benchmark.is_correct("18.0", "18", "gsm8k")


def test_sentence_key_matches_bbh_and_bigbench_formats():
    bbh = 'Is the following sentence plausible? "Fernando Tatis Jr. walked on ball four."'
    assert benchmark.sentence_key(bbh) == benchmark.sentence_key(
        "Fernando Tatis Jr. walked on ball four") == "fernando tatis jr. walked on ball four"


def test_sports_dev_items_never_touch_test_items():
    """The Sports benchmark items are the full BIG-bench task minus every BBH (test) item."""
    from brace.config import PROJECT_ROOT, load_task_config
    from brace.data.tasks import load_items

    if not (PROJECT_ROOT / load_task_config("sports_understanding")["dev_source"]
            ["local_file"]).exists():
        pytest.skip("BIG-bench sports file not downloaded (gitignored; the benchmark fetches it)")
    dev = benchmark.sports_dev_items(None)
    test = load_items("sports_understanding")
    assert len(dev) == 738
    assert not ({benchmark.sentence_key(i.question) for i in dev}
                & {benchmark.sentence_key(i.question) for i in test})
    assert {i.gold for i in dev} == {"yes", "no"}
    assert dev[0].question.startswith('Is the following sentence plausible? "')
    assert len(benchmark.sports_dev_items(128)) == 128
