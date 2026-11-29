"""Build the frozen task items and id lists in data/processed/ (format: data/README.md).

    python scripts/prepare_data.py                 # every task whose builder exists
    python scripts/prepare_data.py --task gsm8k

Tasks whose builder is not written yet are skipped, so anyone can run this at any time.
Afterwards the subset id lists (gsm8k_500.json, gsm8k_topup.json, neutral_key_subset.json)
are re-derived from whatever item files exist.

After the Dec 1 freeze, data/processed/ is frozen: do not regenerate it with a different
seed or source. Running `git diff data/processed/` shows whether a run changed anything.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from brace.config import DATA_DIR, load_task_config
from brace.data import BUILDERS
from brace.data.tasks import build_subsets
from brace.utils.io import write_json, write_jsonl
from brace.utils.seed import DEFAULT_SEED, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", choices=sorted(BUILDERS), action="append",
                        help="task(s) to build; default: all")
    parser.add_argument("--out", type=Path, default=DATA_DIR / "processed",
                        help="output directory")
    args = parser.parse_args()

    for task in args.task or sorted(BUILDERS):
        cfg = load_task_config(task)
        set_seed(cfg.get("sample_seed") or DEFAULT_SEED)
        try:
            items = BUILDERS[task](cfg)
        except NotImplementedError:
            print(f"{task}: skipped (builder not written yet)")
            continue
        if len(items) != cfg["n_items"]:
            raise SystemExit(f"{task}: built {len(items)} items, config expects {cfg['n_items']}")
        if len({i.id for i in items}) != len(items):
            raise SystemExit(f"{task}: duplicate item ids")
        n = write_jsonl(args.out / f"{task}.jsonl", (asdict(i) for i in items))
        print(f"{task}: wrote {n} items")

    for name, ids in build_subsets(args.out).items():
        write_json(args.out / name, ids)
        print(f"{name}: wrote {len(ids)} ids")


if __name__ == "__main__":
    main()
