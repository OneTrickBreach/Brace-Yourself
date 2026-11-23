"""Prompt rendering.

Composition (prompts/README.md):
    system + task_instructions[task] + question + format_blocks[condition]

Only the format block may differ between conditions. Prompted and enforced JSON share
the same wording; the grammar constraint is applied by the engine, not the prompt.
"""

from __future__ import annotations

from typing import Any

from brace.data.tasks import Item


def render_messages(
    item: Item, condition: str, templates: dict[str, Any]
) -> list[dict[str, str]]:
    """Return chat messages (``[{"role": ..., "content": ...}]``) for one item and condition.

    The engine applies each model's own chat template to these messages, so this function
    must not add model-specific tokens.
    """
    raise NotImplementedError("TODO: compose messages from prompts/templates.yaml")


def render_two_pass_followup(
    item: Item, pass1_output: str, templates: dict[str, Any]
) -> list[dict[str, str]]:
    """Messages for pass 2 of the two-pass reference: format the pass-1 output as JSON."""
    raise NotImplementedError("TODO: compose pass-2 messages (templates['two_pass']['pass2'])")
