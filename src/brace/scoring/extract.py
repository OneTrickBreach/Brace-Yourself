"""Common answer extraction and normalization for all experiment conditions."""

from __future__ import annotations

import json
import re
from decimal import Decimal, InvalidOperation

STRIP = ' \t\n"\'`*.!,;:'
NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")
# Last Letter: single letters joined by spaces, hyphens, commas or "+" ("R-E-R-E",
# "r e r e") spell the same string as "rere". Words keep their spaces ("srde w").
SEPARATED_LETTERS = re.compile(r"[a-z](?:[\s,\-+]+[a-z])+")
LETTER_SEPARATORS = re.compile(r"[\s,\-+]+")

ANSWER_MARKER = re.compile(r"(?im)^[ \t]*(?:#{1,6}[ \t]*)?\*{0,2}Answer[ \t]*:\*{0,2}[ \t]*")
REASONING_MARKER = re.compile(r"(?im)^\s*Reasoning\s*:\s*")
# Where an Answer section stops: any line that starts a Reasoning heading (plain or markdown).
REASONING_HEADING = re.compile(r"(?im)^[ \t]*(?:#{1,6}[ \t]*)?\*{0,2}Reasoning\b")


def _final_value(text: str) -> str:
    """In a worked equation the answer is what follows the last '=' ("75 / 15 = 5" -> " 5")."""
    return text.rsplit("=", 1)[1] if "=" in text else text


def _is_one_number(text: str) -> bool:
    return len(NUM.findall(_final_value(text).replace("$", ""))) == 1


def _is_json_condition(condition: str) -> bool:
    return (
        condition.startswith(("prompted_", "enforced_"))
        or condition in {"answer_only", "two_pass"}
    )


def extract_answer(
    output: str,
    condition: str,
    keys: dict[str, str] | None = None,
    answer_type: str | None = None,
) -> str | None:
    """Extract an answer from JSON or free text.

    Free text: the first non-empty line after the final Answer marker. For number answers,
    if that line is a worked step or not one number, the Answer section's last line that
    has a number.
    """
    if _is_json_condition(condition):
        try:
            obj = json.loads(output)
        except (json.JSONDecodeError, TypeError):
            return None

        if not isinstance(obj, dict):
            return None

        answer_key = (keys or {}).get("answer", "answer")
        answer = obj.get(answer_key)

        if answer is None or isinstance(answer, bool):
            return None

        if isinstance(answer, (str, int, float)):
            return str(answer)

        return None

    matches = list(ANSWER_MARKER.finditer(output))

    if not matches:
        return None

    # Read only the first non-empty line after the final Answer marker.
    tail = output[matches[-1].end():]
    first = next((line.strip() for line in tail.splitlines() if line.strip()), None)

    if first is None or answer_type != "number" or ("=" not in first and _is_one_number(first)):
        return first

    # Some models (mostly Llama) write their working under Answer:, one step per line, and end
    # with the final value ("... = 25 cents"). So when the first line is a worked step (has
    # "=") or not one number, the answer is the section's last line with a number in it. The
    # section stops at a Reasoning heading, so an answer-first output never borrows the
    # conclusion of its reasoning.
    section = REASONING_HEADING.split(tail, maxsplit=1)[0]
    lines = [line.strip() for line in section.splitlines() if NUM.search(line)]
    if lines:
        return lines[-1]
    return first if section.strip() else None  # "Answer:" right before "Reasoning:" is empty



def normalize(answer: str, answer_type: str) -> str:
    """Normalize predictions using the reviewed shared scoring rules."""
    value = str(answer).strip().strip(STRIP).strip()

    if answer_type == "number":
        value = _final_value(value).strip().strip(STRIP).strip()
        nums = NUM.findall(value.replace("$", ""))

        if len(nums) == 1:
            value = nums[0].replace(",", "")

        try:
            number = Decimal(value)
            if number.is_finite():
                return (
                    str(int(number))
                    if number == number.to_integral_value()
                    else format(number.normalize(), "f")
                )
        except InvalidOperation:
            pass

        return value.lower()

    if answer_type == "string":
        value = value.lower()
        if SEPARATED_LETTERS.fullmatch(value):
            value = LETTER_SEPARATORS.sub("", value)
        return value

    if answer_type == "label":
        return value.lower()

    raise ValueError(f"Unknown answer type: {answer_type}")



def free_text_order(output: str) -> str | None:
    """Detect reasoning-first or answer-first heading order."""
    reasoning = list(REASONING_MARKER.finditer(output))
    answers = list(ANSWER_MARKER.finditer(output))

    if len(reasoning) != 1 or len(answers) != 1:
        return None

    if reasoning[0].start() < answers[0].start():
        return "ra"

    return "ar"


def extract_reasoning_claim(
    reasoning: str,
    task: str,
) -> str | None:
    """Extract an explicit answer claim from reasoning."""
    if not reasoning.strip():
        return None

    explicit = re.search(
        r"(?im)^\s*(?:final\s+answer|answer)\s*:\s*(.+?)\s*$",
        reasoning,
    )

    if explicit:
        return explicit.group(1).strip() or None

    if task == "gsm8k":
        match = re.search(
            r"(?i)\b(?:the answer is|therefore,?\s+the answer is)"
            r"\s*\$?(-?[\d,]+(?:\.\d+)?)\b",
            reasoning,
        )
        return match.group(1) if match else None

    if task == "sports_understanding":
        match = re.search(
            r"(?i)\b(?:the answer is|therefore,?\s+the answer is)"
            r"\s*(yes|no)\b",
            reasoning,
        )
        return match.group(1).lower() if match else None

    if task == "last_letter":
        match = re.search(
            r"(?i)\b(?:the answer is|final string is)\s*"
            r"['\"`]?([a-z]+)['\"`]?",
            reasoning,
        )
        return match.group(1).lower() if match else None

    return None
