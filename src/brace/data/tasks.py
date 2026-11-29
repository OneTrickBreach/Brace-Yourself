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
    id: str  # "<task>-<4-digit index>", stable once frozen
    task: str  # file stem in configs/tasks/
    question: str  # inserted verbatim at {question}
    gold: str  # normalised gold answer, always a string
    meta: dict[str, Any] = field(default_factory=dict)


def load_items(task: str, processed_dir: Path = DATA_DIR / "processed") -> list[Item]:
    """Load the frozen items for ``task`` from ``data/processed/<task>.jsonl``."""
    return [Item(**row) for row in read_jsonl(processed_dir / f"{task}.jsonl")]


def load_subset_ids(file: str, processed_dir: Path = DATA_DIR / "processed") -> list[str]:
    """Item ids from a frozen id list, e.g. ``gsm8k_500.json`` or ``neutral_key_subset.json``."""
    with open(processed_dir / file, encoding="utf-8") as f:
        return json.load(f)


# --- Subsets (PLAN.md: 500-first GSM8K, neutral-key subset) -----------------------------


def draw_subset(ids: Sequence[str], n: int, seed: int) -> list[str]:
    """A fixed-seed sample of ``n`` ids, returned in sorted (= source) order."""
    pool = sorted(ids)
    picked = set(random.Random(seed).sample(pool, n))
    return [i for i in pool if i in picked]


def build_subsets(processed_dir: Path = DATA_DIR / "processed") -> dict[str, list[str]]:
    """Derive the frozen id lists from whichever processed item files exist.

    - ``gsm8k_500.json``: the GSM8K first wave (seed in configs/tasks/gsm8k.yaml).
    - ``gsm8k_topup.json``: the other 819 GSM8K items.
    - ``neutral_key_subset.json``: 300 GSM8K ids from inside the first wave + 200 Last
      Letter ids. Written only once ``last_letter.jsonl`` exists.

    File names come from configs/experiments/{main,topup}.yaml, so config and data agree.
    """
    out: dict[str, list[str]] = {}
    if not (processed_dir / "gsm8k.jsonl").exists():
        return out
    main = load_experiment("main")
    first_file = main["item_subsets"]["gsm8k"]["file"]
    topup_file = load_experiment("topup")["item_subsets"]["gsm8k"]["file"]

    wave = load_task_config("gsm8k")["first_wave"]
    gsm8k_ids = [i.id for i in load_items("gsm8k", processed_dir)]
    first = draw_subset(gsm8k_ids, wave["n_items"], wave["seed"])
    first_set = set(first)
    out[first_file] = first
    out[topup_file] = [i for i in gsm8k_ids if i not in first_set]

    if (processed_dir / "last_letter.jsonl").exists():
        nk = main["neutral_key"]
        ll_ids = [i.id for i in load_items("last_letter", processed_dir)]
        out["neutral_key_subset.json"] = (
            draw_subset(first, nk["items"]["gsm8k"], nk["item_seed"])
            + draw_subset(ll_ids, nk["items"]["last_letter"], nk["item_seed"])
        )
    return out


# --- Builders ---------------------------------------------------------------------------
# Each returns the full list of Items for its task. Record the exact source and revision in
# configs/tasks/<task>.yaml and data/README.md.
# Owners (PLAN.md lane A): Last Letter = Pranav, Sports = Vivek.


def gsm8k_gold(solution: str) -> str:
    """The number after '####' in a GSM8K solution, commas removed."""
    return solution.split("####")[-1].strip().replace(",", "")


def build_gsm8k(cfg: dict[str, Any]) -> list[Item]:
    """All 1,319 GSM8K test items, in source order.

    Reads the local parquet file named in the config if it exists (data/raw/ is gitignored),
    otherwise downloads the pinned revision from Hugging Face. Both give identical rows.
    """
    src = cfg["source"]
    local = PROJECT_ROOT / src["local_file"] if src.get("local_file") else None
    if local is not None and local.exists():
        import pandas as pd

        rows = pd.read_parquet(local).to_dict("records")
    else:
        from datasets import load_dataset

        rows = list(load_dataset(src["hf_id"], src["config"], split=src["split"],
                                 revision=src.get("revision")))
    return [
        Item(id=f"gsm8k-{i:04d}", task="gsm8k", question=row["question"],
             gold=gsm8k_gold(row["answer"]), meta={"source_index": i})
        for i, row in enumerate(rows)
    ]


def build_last_letter(cfg: dict[str, Any]) -> list[Item]:
    """500 fixed-seed Last Letter Concatenation items (Wei et al., 2022)."""
    raise NotImplementedError("TODO(data): build Last Letter items; source and seed in cfg")



def build_sports_understanding(cfg: dict[str, Any]) -> list[Item]:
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



BUILDERS: dict[str, Callable[[dict[str, Any]], list[Item]]] = {
    "gsm8k": build_gsm8k,
    "last_letter": build_last_letter,
    "sports_understanding": build_sports_understanding,
}
