"""Tests for the Brace Yourself prompt-rendering functions."""

import re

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



def test_conditions_differ_only_in_format_block():
    """All conditions must share identical base instructions."""
    templates = load_prompt_templates()

    tasks = ["gsm8k", "last_letter", "sports_understanding"]

    conditions = [
        "free_ra",
        "free_ar",
        "prompted_ra",
        "prompted_ar",
        "enforced_ra",
        "enforced_ar",
        "answer_only",
        "enforced_ra_neutral",
        "enforced_ar_neutral",
    ]

    for task in tasks:
        item = Item(
            id=f"{task}-test",
            task=task,
            question="Test question?",
            gold="TEST_GOLD",
        )

        base_messages = render_messages(
            item, conditions[0], templates
        )
        base_system = base_messages[0]["content"]
        base_user = base_messages[-1]["content"]

        for condition in conditions:
            messages = render_messages(item, condition, templates)

            assert messages[0]["content"] == base_system

            format_block = templates["format_blocks"][condition].strip()
            assert messages[-1]["content"].endswith(format_block)

            common_content = messages[-1]["content"][
                : -len(format_block)
            ].strip()

            expected_common = base_user[
                : -len(
                    templates["format_blocks"][conditions[0]].strip()
                )
            ].strip()

            assert common_content == expected_common
            assert item.gold not in str(messages)



def _words(text: str) -> list[str]:
    return sorted(re.findall(r"[a-z_]+", text.lower()))


def test_ra_and_ar_blocks_mirror_each_other():
    """R→A and A→R use the same words, only reordered (prompts/README.md). Anything else,
    such as a type instruction in one order only, would confound the order effect (H1, H3)."""
    blocks = load_prompt_templates()["format_blocks"]
    for ra, ar in [("free_ra", "free_ar"), ("prompted_ra", "prompted_ar"),
                   ("enforced_ra", "enforced_ar"),
                   ("enforced_ra_neutral", "enforced_ar_neutral")]:
        assert blocks[ra] != blocks[ar]
        assert _words(blocks[ra]) == _words(blocks[ar]), (ra, ar)


def test_every_json_block_asks_for_strings():
    """Every JSON prompt states the same value type, so no condition gets a type cue the
    others lack. GSM8K's grammar also accepts numbers (PLAN.md); the prompt does not say so."""
    t = load_prompt_templates()
    json_blocks = {k: v for k, v in t["format_blocks"].items() if not k.startswith("free_")}
    json_blocks["two_pass.pass2"] = t["two_pass"]["pass2"]
    for name, text in json_blocks.items():
        assert "string" in text, name
        assert "data type" not in text and "number" not in text, name
