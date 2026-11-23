"""Build the frozen task items in data/processed/ (format: data/README.md).

    python scripts/prepare_data.py                 # all tasks
    python scripts/prepare_data.py --task gsm8k

After the pilot, data/processed/ is frozen: do not regenerate it with a different seed or source.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict

from brace.config import DATA_DIR, load_task_config
from brace.data import BUILDERS
from brace.utils.io import write_jsonl
from brace.utils.seed import set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", choices=sorted(BUILDERS), action="append",
                        help="task(s) to build; default: all")
    parser.add_argument("--out", default=DATA_DIR / "processed", help="output directory")
    args = parser.parse_args()

    for task in args.task or sorted(BUILDERS):
        cfg = load_task_config(task)
        set_seed(cfg.get("sample_seed", 6180))
        items = BUILDERS[task](cfg)
        if len(items) != cfg["n_items"]:
            raise SystemExit(f"{task}: built {len(items)} items, config expects {cfg['n_items']}")
        n = write_jsonl(f"{args.out}/{task}.jsonl", (asdict(i) for i in items))
        print(f"{task}: wrote {n} items")
    # TODO(data): also write data/processed/neutral_key_subset.json
    #             (300 GSM8K + 200 Last Letter item ids, fixed seed).


if __name__ == "__main__":
    main()
