"""Prompt rendering.

Composition (prompts/README.md):
    system + task_instructions[task] + question + format_blocks[condition]

Only the format block may differ between conditions. Prompted and enforced JSON share
the same wording; the grammar constraint is applied by the engine, not the prompt.
"""

from __future__ import annotations

from typing import Any

from brace.data.tasks import Item


def _join_parts(parts: list[str | None]) -> str:
    """Join non-empty prompt parts with blank lines."""
    return "\n\n".join(p.strip() for p in parts if p and p.strip())


def render_messages(
    item: Item, condition: str, templates: dict[str, Any]
) -> list[dict[str, str]]:
    """Return chat messages (``[{"role": ..., "content": ...}]``) for one item and condition.

    The engine applies each model's own chat template to these messages, so this function
    must not add model-specific tokens.
    """
    messages: list[dict[str, str]] = []

    system = templates.get("system")
    if system:
        messages.append({"role": "system", "content": system.strip()})

    task_instruction = templates["task_instructions"][item.task]
    question_block = f"Question:\n{item.question}"

    if condition == "two_pass":
        format_block = templates["two_pass"]["pass1"]
    else:
        format_block = templates["format_blocks"][condition]

    user_content = _join_parts([task_instruction, question_block, format_block])
    messages.append({"role": "user", "content": user_content})
    return messages


def render_two_pass_followup(
    item: Item, pass1_output: str, templates: dict[str, Any]
) -> list[dict[str, str]]:
    """Messages for pass 2 of the two-pass reference: format the pass-1 output as JSON."""
    messages: list[dict[str, str]] = []

    system = templates.get("system")
    if system:
        messages.append({"role": "system", "content": system.strip()})

    pass2_template = templates["two_pass"]["pass2"]
    user_content = pass2_template.format(pass1_output=pass1_output)

    messages.append({"role": "user", "content": user_content.strip()})
    return messages