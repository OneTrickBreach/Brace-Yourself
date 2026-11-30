
"""Task items: the contract between the dataset work and the harness.

The processed item format is specified in data/README.md. ``load_items`` reads frozen
files; the ``build_*`` functions create them, and ``scripts/prepare_data.py`` calls them.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from brace.config import DATA_DIR, PROJECT_ROOT, load_experiment, load_task_config
from brace.utils.io import read_jsonl


@dataclass(frozen=True)
class Item:
    id: str
    task: str
    question: str
    gold: str
    meta: dict[str, Any] = field(default_factory=dict)


def load_items(
    task: str,
    processed_dir: Path = DATA_DIR / "processed",
) -> list[Item]:
    """Load frozen items for a task."""
    return [
        Item(**row)
        for row in read_jsonl(processed_dir / f"{task}.jsonl")
    ]


def load_subset_ids(
    file: str,
    processed_dir: Path = DATA_DIR / "processed",
) -> list[str]:
    """Load a frozen list of item IDs."""
    with open(processed_dir / file, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------
# Subsets
# ---------------------------------------------------------------------


def draw_subset(
    ids: Sequence[str],
    n: int,
    seed: int,
) -> list[str]:
    """Fixed-seed sample returned in source order."""
    pool = sorted(ids)
    picked = set(random.Random(seed).sample(pool, n))
    return [i for i in pool if i in picked]


def build_subsets(
    processed_dir: Path = DATA_DIR / "processed",
) -> dict[str, list[str]]:
    """Build GSM8K and neutral-key subset ID lists."""
    out: dict[str, list[str]] = {}

    if not (processed_dir / "gsm8k.jsonl").exists():
        return out

    main = load_experiment("main")

    first_file = main["item_subsets"]["gsm8k"]["file"]
    topup_file = load_experiment("topup")[
        "item_subsets"
    ]["gsm8k"]["file"]

    wave = load_task_config("gsm8k")["first_wave"]

    gsm8k_ids = [
        item.id
        for item in load_items("gsm8k", processed_dir)
    ]

    first = draw_subset(
        gsm8k_ids,
        wave["n_items"],
        wave["seed"],
    )

    first_set = set(first)

    out[first_file] = first
    out[topup_file] = [
        item_id
        for item_id in gsm8k_ids
        if item_id not in first_set
    ]

    if (processed_dir / "last_letter.jsonl").exists():
        nk = main["neutral_key"]

        ll_ids = [
            item.id
            for item in load_items("last_letter", processed_dir)
        ]

        out["neutral_key_subset.json"] = (
            draw_subset(
                first,
                nk["items"]["gsm8k"],
                nk["item_seed"],
            )
            + draw_subset(
                ll_ids,
                nk["items"]["last_letter"],
                nk["item_seed"],
            )
        )

    return out


# ---------------------------------------------------------------------
# GSM8K Builder
# ---------------------------------------------------------------------


def gsm8k_gold(solution: str) -> str:
    """Extract the final GSM8K numerical answer."""
    return solution.split("####")[-1].strip().replace(",", "")


def build_gsm8k(cfg: dict[str, Any]) -> list[Item]:
    """Build all 1,319 GSM8K test items in source order."""
    src = cfg["source"]

    local = (
        PROJECT_ROOT / src["local_file"]
        if src.get("local_file")
        else None
    )

    if local is not None and local.exists():
        import pandas as pd

        rows = pd.read_parquet(local).to_dict("records")
    else:
        from datasets import load_dataset

        rows = list(
            load_dataset(
                src["hf_id"],
                src["config"],
                split=src["split"],
                revision=src.get("revision"),
            )
        )

    return [
        Item(
            id=f"gsm8k-{i:04d}",
            task="gsm8k",
            question=row["question"],
            gold=gsm8k_gold(row["answer"]),
            meta={"source_index": i},
        )
        for i, row in enumerate(rows)
    ]


# ---------------------------------------------------------------------
# Last Letter Concatenation Builder — Pranav's Lane
# ---------------------------------------------------------------------


def build_last_letter(cfg: dict[str, Any]) -> list[Item]:
    """Generate 500 reproducible Last Letter Concatenation items."""

    words = [
        "apple", "banana", "tiger", "orange", "grape",
        "elephant", "rabbit", "monkey", "pencil", "garden",
        "window", "planet", "rocket", "forest", "river",
        "mountain", "ocean", "desert", "flower", "butter",
        "coffee", "school", "teacher", "student", "library",
        "computer", "keyboard", "screen", "camera", "phone",
        "table", "chair", "bottle", "paper", "notebook",
        "pillow", "blanket", "kitchen", "bedroom", "market",
        "basket", "candle", "mirror", "bridge", "castle",
        "dragon", "wizard", "pirate", "island", "treasure",
        "diamond", "silver", "golden", "purple", "yellow",
        "winter", "summer", "spring", "autumn", "thunder",
        "cloud", "sunshine", "rainbow", "breeze", "shadow",
        "music", "guitar", "piano", "violin", "drummer",
        "soccer", "tennis", "cricket", "hockey", "runner",
        "engine", "ticket", "station", "airport", "travel",
    ]

    rng = random.Random(cfg["sample_seed"])
    n_items = cfg["n_items"]

    items: list[Item] = []
    seen: set[tuple[str, ...]] = set()

    while len(items) < n_items:
        n_words = rng.randint(4, 6)
        chosen = rng.sample(words, n_words)

        word_sequence = tuple(chosen)

        if word_sequence in seen:
            continue

        seen.add(word_sequence)

        question = (
            "Take the last letter of each word and concatenate "
            "them in order: " + " ".join(chosen)
        )

        gold = "".join(
            word[-1]
            for word in chosen
        ).lower()

        items.append(
            Item(
                id=f"last_letter-{len(items):04d}",
                task="last_letter",
                question=question,
                gold=gold,
                meta={
                    "words": chosen,
                    "n_words": n_words,
                    "source": "synthetic_fixed_seed",
                },
            )
        )

    return items


# ---------------------------------------------------------------------
# Sports Understanding Builder — Vivek's Lane
# ---------------------------------------------------------------------


def build_sports_understanding(
    cfg: dict[str, Any],
) -> list[Item]:
    """Build 248 unique BBH Sports Understanding items in source order."""

    source_path = PROJECT_ROOT / cfg["source"]["local_file"]

    with open(source_path, encoding="utf-8") as f:
        data = json.load(f)

    seen = set()
    items = []

    for source_index, row in enumerate(data["examples"]):
        question = row["input"]
        gold = row["target"].strip().lower()

        if question in seen:
            continue

        if gold not in cfg["labels"]:
            raise ValueError(f"Unexpected answer label: {gold}")

        seen.add(question)

        items.append(
            Item(
                id=f"sports_understanding-{len(items):04d}",
                task="sports_understanding",
                question=question,
                gold=gold,
                meta={"source_index": source_index},
            )
        )

    if len(items) != cfg["n_items"]:
        raise ValueError(
            f"Expected {cfg['n_items']} items, got {len(items)}"
        )

    return items


# ---------------------------------------------------------------------
# Builder Registry
# ---------------------------------------------------------------------


BUILDERS: dict[
    str,
    Callable[[dict[str, Any]], list[Item]],
] = {
    "gsm8k": build_gsm8k,
    "last_letter": build_last_letter,
    "sports_understanding": build_sports_understanding,
}
