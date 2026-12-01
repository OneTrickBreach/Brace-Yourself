"""Regression tests for answer extraction and normalization."""

import pytest

from brace.scoring.extract import extract_answer, free_text_order, normalize


@pytest.mark.parametrize(
    ("answer", "answer_type", "expected"),
    [
        ("No.", "label", "no"),
        ("**Yes**", "label", "yes"),
        ("255 seconds", "number", "255"),
        ("2700 feet", "number", "2700"),
        ("3 hours", "number", "3"),
        ("$1,250.00", "number", "1250"),
        ("18.0", "number", "18"),
        ('"rntet"', "string", "rntet"),
        ("RNTET.", "string", "rntet"),
        # seen in the Last Letter pilot (Llama, Phi): separated single letters
        ("R-E-R-E", "string", "rere"),
        ("r e m o t e r", "string", "remoter"),
        ("R, E, R, E", "string", "rere"),
        ("r + e + r + e", "string", "rere"),
        # words keep their spaces; labels are untouched
        ("srde w", "string", "srde w"),
        ("Y-E-S", "label", "y-e-s"),
    ],
)
def test_normalize(answer, answer_type, expected):
    assert normalize(answer, answer_type) == expected


@pytest.mark.parametrize(
    ("answer", "gold"),
    [
        ("64, 32", "64"),
        ("7:00 pm", "7"),
    ],
)
def test_ambiguous_numbers_do_not_match(answer, gold):
    assert normalize(answer, "number") != normalize(gold, "number")


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ("Answer: No.", "No."),
        ("**Answer:** Yes.", "Yes."),
        ("## Answer: 255 seconds", "255 seconds"),
        ("Answer:\n\nRNTET.\nExtra explanation", "RNTET."),
        ("Answer: 18\nReasoning: calculation", "18"),
        ("Answer: 3\nAnswer: 4", "4"),
    ],
)
def test_extract_first_answer_line(output, expected):
    assert extract_answer(output, "free_ra") == expected


def test_formatted_answer_order():
    assert free_text_order(
        "Reasoning: calculation\n**Answer:** Yes."
    ) == "ra"
    assert free_text_order(
        "## Answer: No.\nReasoning: explanation"
    ) == "ar"
