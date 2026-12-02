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
        # worked equations: the answer follows the last "=" (Llama, GSM8K)
        ("75 / 15 = 5", "number", "5"),
        ("$195.00 + $50.00 = $245.00", "number", "245"),
        ("Difference = 960 - 732 = 228", "number", "228"),
        ("= 64", "number", "64"),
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


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        # working written under Answer: (Llama, GSM8K train): the last line holds the value
        ("Answer:\n60 * 8 = 480 mangoes\nRemaining = 480 - 320 = 160", "160"),
        ("Answer:\n6P = 90\nP = 90 / 6\nP = 15", "15"),
        ("Answer:\n15 + 9 + 5 * (10 - 2)\n= 15 + 9 + 40\n= 64", "64"),
        ("Answer: 3 * 6 = 18\nI hope this helps!", "18"),
        # a plain first line is kept, whatever follows it
        ("Answer: 18\nBecause 3 * 6 = 18 and 2 more = 20", "18"),
        ("Answer: $1,250\nThat is 1250 dollars.", "1250"),
        # answer-first: the section ends at the Reasoning heading, plain or bold
        ("Answer: 6 * 8 = 48 apples\n\nReasoning: so it is 50", "48"),
        ("Answer:\n6 * 8 = 48\n**Reasoning:**\nso it is 50", "48"),
        # still ambiguous: two numbers and no equation
        ("Answer: 64 weasels and 32 rabbits", "64 weasels and 32 rabbits"),
    ],
)
def test_number_answer_written_as_working(output, expected):
    answer = extract_answer(output, "free_ra", answer_type="number")
    assert normalize(answer, "number") == expected


def test_empty_number_answer_does_not_borrow_the_reasoning():
    output = "Answer:\n\nReasoning: 6 * 8 = 48"
    assert extract_answer(output, "free_ar", answer_type="number") is None


def test_worked_answer_rule_is_numbers_only():
    output = "Answer: rere\nwhere r = the last letter"
    assert extract_answer(output, "free_ra", answer_type="string") == "rere"
    assert extract_answer("Answer: x = 5\nmore", "free_ra") == "x = 5"


def test_formatted_answer_order():
    assert free_text_order(
        "Reasoning: calculation\n**Answer:** Yes."
    ) == "ra"
    assert free_text_order(
        "## Answer: No.\nReasoning: explanation"
    ) == "ar"
