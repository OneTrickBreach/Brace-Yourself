"""Common answer extraction and normalization for all experiment conditions."""

from __future__ import annotations

import json
import re
from decimal import Decimal, InvalidOperation

ANSWER_MARKER = re.compile(r"(?im)^\s*Answer\s*:\s*")
REASONING_MARKER = re.compile(r"(?im)^\s*Reasoning\s*:\s*")


def _is_json_condition(condition: str) -> bool:
    return (
        condition.startswith(("prompted_", "enforced_"))
        or condition in {"answer_only", "two_pass"}
    )


def extract_answer(
    output: str,
    condition: str,
    keys: dict[str, str] | None = None,
) -> str | None:
    """Extract an answer from JSON or free text."""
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

    tail = output[matches[-1].end():]
    reasoning_match = REASONING_MARKER.search(tail)

    if reasoning_match:
        tail = tail[:reasoning_match.start()]

    answer = tail.strip()
    return answer if answer else None


def normalize(answer: str, answer_type: str) -> str:
    """Normalize model predictions and gold answers consistently."""
    value = str(answer).strip()

    if answer_type == "number":
        value = value.replace(",", "").replace("$", "").strip()

        try:
            number = Decimal(value)

            if not number.is_finite():
                return value.lower()

            if number == number.to_integral_value():
                return str(int(number))

            return format(number.normalize(), "f")

        except InvalidOperation:
            return value.lower()

    if answer_type in {"string", "label"}:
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
