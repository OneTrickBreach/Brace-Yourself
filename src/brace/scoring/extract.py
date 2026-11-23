"""The common answer extractor, used for EVERY arm (M1 §3 "Prompt controls").

One extractor with pre-registered normalisation scores all conditions, so differences
between arms cannot come from different parsing. Validate it on 50 hand-checked items
(data/annotations/) and report its accuracy before the main analysis (M1 §5).

TODO(team): implement and FREEZE before any main-run results are looked at.
"""

from __future__ import annotations


def extract_answer(output: str, condition: str, keys: dict[str, str] | None = None) -> str | None:
    """Return the raw final answer string from one output, or ``None`` if there is none.

    - JSON conditions: read ``obj[keys["answer"]]``. Invalid JSON gives ``None``, which is
      scored as wrong.
    - Free-text conditions: read the value after the ``Answer:`` marker of the matched
      template.
    """
    raise NotImplementedError("TODO: common answer extractor")


def normalize(answer: str, answer_type: str) -> str:
    """Pre-registered normalisation applied to both the prediction and the gold answer.

    Candidate rules to fix before freezing:
    - number: strip ``$``, ``,`` and whitespace; canonicalise ``18.0`` to ``18``.
    - string: lower-case and strip whitespace.
    - label: map to the task's label set.
    """
    raise NotImplementedError("TODO: pre-registered normalisation")


def free_text_order(output: str) -> str | None:
    """Detect which template order a free-text output used: ``"ra"``, ``"ar"`` or ``None``.

    Deviations are recorded, never silently reassigned (M1 §3).
    """
    raise NotImplementedError("TODO: detect Reasoning/Answer marker order")


def extract_reasoning_claim(reasoning: str, task: str) -> str | None:
    """The answer the reasoning itself arrives at: an explicit final claim, not simply its
    last number. Used for reasoning–answer agreement (the H1 mechanism).
    """
    raise NotImplementedError("TODO: explicit final-claim extraction")
