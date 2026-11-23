"""Task items: the contract between the dataset work and the harness.

The processed item format is specified in data/README.md. ``load_items`` reads frozen
files; the ``build_*`` functions create them, and ``scripts/prepare_data.py`` calls them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from brace.config import DATA_DIR
from brace.utils.io import read_jsonl


@dataclass(frozen=True)
class Item:
    id: str  # "<task>-<4-digit index>", stable once frozen
    task: str  # file stem in configs/tasks/
    question: str  # inserted verbatim at {question}
    gold: str  # normalised gold answer, always a string
    meta: dict[str, Any] = field(default_factory=dict)


def load_items(task: str, processed_dir: Path = DATA_DIR / "processed") -> list[Item]:
    """Load the frozen items for ``task`` from ``data/processed/<task>.jsonl``."""
    return [Item(**row) for row in read_jsonl(processed_dir / f"{task}.jsonl")]


# --- Builders (TODO: data owners) -------------------------------------------------------
# Each returns the full list of Items for its task, sampled with the seed from
# configs/tasks/<task>.yaml. Record the exact source and revision in data/README.md.


def build_gsm8k(cfg: dict[str, Any]) -> list[Item]:
    """All 1,319 GSM8K test items. Gold = the number after '####', commas removed."""
    raise NotImplementedError("TODO(data): build GSM8K items from openai/gsm8k (main/test)")


def build_last_letter(cfg: dict[str, Any]) -> list[Item]:
    """500 fixed-seed Last Letter Concatenation items (Wei et al., 2022)."""
    raise NotImplementedError("TODO(data): build Last Letter items; source and seed in cfg")


def build_sports_understanding(cfg: dict[str, Any]) -> list[Item]:
    """300 fixed-seed BIG-bench Sports Understanding items (label answers)."""
    raise NotImplementedError("TODO(data): build Sports Understanding items from BIG-bench")


BUILDERS: dict[str, Callable[[dict[str, Any]], list[Item]]] = {
    "gsm8k": build_gsm8k,
    "last_letter": build_last_letter,
    "sports_understanding": build_sports_understanding,
}
