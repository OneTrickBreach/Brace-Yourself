"""Synthetic *scored* records, so stats and plots (PLAN.md lane C) can be built before any
real run exists. The numbers are made up but shaped like the real thing: items are paired
across conditions, A→R hurts reasoning tasks, prompted JSON has parse failures, enforced
JSON has almost none, and R→A JSON sometimes truncates.

    python tests/fixtures/fake_scored.py                  # → results/scored/fake/ (gitignored)
    python tests/fixtures/fake_scored.py --items 200

In Python: ``from fake_scored import make_fake_scored`` (with tests/fixtures on sys.path).
Columns follow the scored record format in results/README.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from brace.config import RESULTS_DIR

MODELS = {"fake-a": 0.4, "fake-b": -0.3}                     # model ability offset (logit)
TASKS = {"gsm8k": 0.6, "last_letter": 0.3, "sports_understanding": 1.0}  # base logit
ORDER_PENALTY = {"gsm8k": 1.4, "last_letter": 1.2, "sports_understanding": 0.15}
CONDITIONS = {
    # condition: (constraint, order)
    "free_ra": ("free", "ra"), "free_ar": ("free", "ar"),
    "prompted_ra": ("prompted", "ra"), "prompted_ar": ("prompted", "ar"),
    "enforced_ra": ("enforced", "ra"), "enforced_ar": ("enforced", "ar"),
    "answer_only": ("enforced", "none"), "two_pass": ("enforced", "ra"),
    "enforced_ra_neutral": ("enforced", "ra"), "enforced_ar_neutral": ("enforced", "ar"),
}
NEUTRAL_TASKS = {"gsm8k", "last_letter"}


def make_fake_scored(n_items: int = 120, seed: int = 6180) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for model, m_off in MODELS.items():
        for task, base in TASKS.items():
            ability = rng.normal(0, 1.2, n_items)            # shared per item → paired data
            for cond, (constraint, order) in CONDITIONS.items():
                if cond.endswith("_neutral") and task not in NEUTRAL_TASKS:
                    continue
                logit = base + m_off + ability
                if order == "ar":
                    pen = ORDER_PENALTY[task]
                    logit = logit - (pen / 2 if cond.endswith("_neutral") else pen)  # H3 shape
                elif order == "none":
                    logit = logit - ORDER_PENALTY[task] * 1.2
                if constraint == "enforced" and model == "fake-b":
                    logit = logit - 0.25                     # one model pays a constraint tax
                p_correct = 1 / (1 + np.exp(-logit))
                latent = rng.random(n_items) < p_correct     # right answer if format allowed
                is_json = constraint != "free"
                p_trunc = 0.04 if (is_json and order == "ra" and task == "gsm8k") else 0.005
                truncated = rng.random(n_items) < p_trunc
                p_fail = {"free": 0.02, "prompted": 0.10, "enforced": 0.002}[constraint]
                fmt_fail = ~truncated & (rng.random(n_items) < p_fail)
                correct = ~truncated & ~fmt_fail & latent
                bucket = np.where(truncated, "truncated", np.where(
                    fmt_fail, "format_fail", np.where(correct, "correct", "wrong")))
                # lenient re-score: recovers fenced/broken JSON, and A→R answers written
                # before a truncation; never R→A truncations, never free text.
                recover = is_json & (fmt_fail | (truncated & (order == "ar")))
                lenient = correct | (recover & latent)
                order_ok = (~truncated & ~fmt_fail & (rng.random(n_items) > 0.03)
                            if constraint == "prompted" else ~truncated & ~fmt_fail)
                length = {"ra": 190, "ar": 120, "none": 12}[order]
                tokens = rng.normal(length * (0.9 if constraint == "enforced" else 1.0),
                                    length * 0.25, n_items).clip(5).round()
                tokens = np.where(truncated, 1024, tokens)
                for i in range(n_items):
                    rows.append({
                        "model": model, "task": task, "condition": cond,
                        "item_id": f"{task}-{i:04d}", "pass": 2 if cond == "two_pass" else 1,
                        "bucket": str(bucket[i]), "correct": bool(correct[i]),
                        "lenient_correct": bool(lenient[i]),
                        "parsed_ok": (not (fmt_fail[i] or truncated[i])) if is_json else None,
                        "schema_valid": (not (fmt_fail[i] or truncated[i])) if is_json else None,
                        "order_compliant": bool(order_ok[i]) if is_json else None,
                        "truncated": bool(truncated[i]),
                        "usable": bool(correct[i] and (order_ok[i] if is_json else True)),
                        "n_output_tokens": int(tokens[i]),
                    })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Write synthetic scored records.")
    parser.add_argument("--items", type=int, default=120, help="items per task")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "scored" / "fake")
    args = parser.parse_args()
    df = make_fake_scored(args.items)
    for (model, task, cond), g in df.groupby(["model", "task", "condition"]):
        path = args.out / model / task / f"{cond}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            for rec in g.to_dict("records"):
                f.write(json.dumps(rec) + "\n")
    print(f"wrote {len(df)} records to {args.out}")


if __name__ == "__main__":
    main()
