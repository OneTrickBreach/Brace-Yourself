
"""Tests for the Brace Yourself prompt-rendering functions."""

from brace.config import load_prompt_templates
from brace.data.tasks import Item
from brace.prompts import render_messages, render_two_pass_followup


def test_all_single_pass_conditions():
    templates = load_prompt_templates()

    item = Item(
        id="gsm8k-test",
        task="gsm8k",
        question="What is 25 multiplied by 12?",
        gold="300",
    )

    conditions = [
        "free_ra", "free_ar",
        "prompted_ra", "prompted_ar",
        "enforced_ra", "enforced_ar",
        "answer_only",
        "enforced_ra_neutral",
        "enforced_ar_neutral",
    ]

    for condition in conditions:
        messages = render_messages(item, condition, templates)

        assert messages
        assert messages[-1]["role"] == "user"
        assert item.question in messages[-1]["content"]


def test_prompted_and_enforced_are_identical():
    templates = load_prompt_templates()
    item = Item("test-0001", "gsm8k", "What is 2 + 3?", "5")

    for order in ["ra", "ar"]:
        prompted = render_messages(item, f"prompted_{order}", templates)
        enforced = render_messages(item, f"enforced_{order}", templates)

        assert prompted == enforced


def test_no_ground_truth_leakage():
    templates = load_prompt_templates()
    item = Item("test-0002", "gsm8k", "What is 25 multiplied by 12?", "987654321")

    messages = render_messages(item, "free_ra", templates)

    assert item.gold not in str(messages)


def test_two_pass_followup():
    templates = load_prompt_templates()
    item = Item("test-0003", "gsm8k", "What is 2 + 3?", "5")

    messages = render_two_pass_followup(
        item, "2 + 3 = 5. Answer: 5", templates
    )

    assert messages
    assert "2 + 3 = 5" in messages[-1]["content"]
    assert '"answer"' in messages[-1]["content"]
