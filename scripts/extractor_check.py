"""Extractor check (PLAN.md, lane D): hand-label 50 pilot outputs, then score the extractor.

    python scripts/extractor_check.py sample                     # 1. write the blind sheet
    python scripts/extractor_check.py evaluate --labels <sheet>  # 2. compare the filled sheet

Only pilot outputs are used. Main-run accuracy stays unseen until scoring freezes.
The sheet holds raw model outputs, so it goes under results/scored/ (gitignored).
`evaluate` writes ids, hand labels and the extractor's answers, with no output text, to
data/annotations/extractor_check.csv (committed). How to label: data/annotations/README.md.
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from brace.config import DATA_DIR, RESULTS_DIR, load_conditions, load_task_config
from brace.scoring.extract import normalize
from brace.scoring.metrics import score_record
from brace.utils.io import read_jsonl

SEED = 6180
# Rows per task as (free text, JSON). Free text gets ~70%: that is where extraction can go
# wrong, while a JSON answer is a key lookup plus normalisation.
QUOTA = {
    "gsm8k": (14, 6),
    "last_letter": (11, 4),
    "sports_understanding": (11, 4),
}
PILOT_DIR = RESULTS_DIR / "generations" / "pilot"
SHEET = RESULTS_DIR / "scored" / "pilot" / "extractor_check_sheet.csv"
OUT = DATA_DIR / "annotations" / "extractor_check.csv"
NONE = "NONE"
SHEET_FIELDS = ["n", "record", "format", "answer_field", "output", "human_answer", "notes"]


def record_id(r: dict[str, Any]) -> str:
    return f"{r['model']}/{r['task']}/{r['condition']}/{r['item_id']}"


def score_pilot(pilot_dir: Path = PILOT_DIR) -> list[dict[str, Any]]:
    """Score every pilot record in memory (two-pass: pass 2 only), as score.py would."""
    conditions = load_conditions()
    golds: dict[str, dict[str, str]] = {}
    task_cfgs: dict[str, dict[str, Any]] = {}
    rows = []
    for path in sorted(Path(pilot_dir).rglob("*.jsonl")):
        for rec in read_jsonl(path):
            if rec["condition"] == "two_pass" and rec.get("pass") != 2:
                continue
            task = rec["task"]
            if task not in golds:
                items = read_jsonl(DATA_DIR / "processed" / f"{task}.jsonl")
                golds[task] = {it["id"]: it["gold"] for it in items}
                task_cfgs[task] = load_task_config(task)
            cond = conditions[rec["condition"]]
            spec = cond.get("pass2", cond)
            row = score_record(rec, golds[task][rec["item_id"]], cond, task_cfgs[task])
            row["record"] = record_id(rec)
            row["format"] = "JSON" if "schema" in spec else "free text"
            row["answer_field"] = (
                f'"{spec.get("keys", {}).get("answer", "answer")}"'
                if "schema" in spec else "Answer:"
            )
            row["answer_type"] = task_cfgs[task]["answer_type"]
            rows.append(row)
    return rows


def spread(pool: list[dict[str, Any]], n: int, rng: random.Random) -> list[dict[str, Any]]:
    """Pick n rows at random, spread evenly over the models (round robin)."""
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in sorted(pool, key=lambda r: r["record"]):
        by_model[r["model"]].append(r)
    models = sorted(by_model)
    rng.shuffle(models)
    for m in models:
        rng.shuffle(by_model[m])
    picked: list[dict[str, Any]] = []
    while len(picked) < n and any(by_model.values()):
        for m in models:
            if by_model[m] and len(picked) < n:
                picked.append(by_model[m].pop())
    if len(picked) < n:
        raise ValueError(f"only {len(picked)} rows available, {n} needed")
    return picked


def draw_sample(rows: list[dict[str, Any]], seed: int = SEED) -> list[dict[str, Any]]:
    """The 50 rows to label. Truncated outputs are left out: nothing is extracted from them."""
    rng = random.Random(seed)
    picked = []
    for task, (n_free, n_json) in QUOTA.items():
        for fmt, n in (("free text", n_free), ("JSON", n_json)):
            pool = [r for r in rows if r["task"] == task and r["format"] == fmt
                    and not r["truncated"]]
            picked += spread(pool, n, rng)
    rng.shuffle(picked)
    return picked


def compare(row: dict[str, Any], human: str) -> dict[str, Any]:
    """Compare one hand label with the scorer. Both sides are normalised the same way."""
    at = row["answer_type"]
    human = human.strip()
    h = None if human.upper() == NONE else normalize(human, at)
    x = None if row["extracted_answer"] is None else normalize(row["extracted_answer"], at)
    human_correct = h is not None and h == normalize(row["gold"], at)
    return {
        "agree": h == x,
        "human_correct": human_correct,
        "strict_agrees": human_correct == row["correct"],
        "lenient_agrees": human_correct == row["lenient_correct"],
    }


def cmd_sample(sheet: Path) -> None:
    picked = draw_sample(score_pilot())
    sheet.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig so Excel opens it with the right encoding
    with open(sheet, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SHEET_FIELDS)
        w.writeheader()
        for n, r in enumerate(picked, 1):
            w.writerow({"n": n, "record": r["record"], "format": r["format"],
                        "answer_field": r["answer_field"], "output": r["output"],
                        "human_answer": "", "notes": ""})
    print(f"wrote {len(picked)} rows to {sheet}")
    print("fill in human_answer (and notes if useful) as in data/annotations/README.md")


def cmd_evaluate(labels: Path, out: Path) -> None:
    with open(labels, encoding="utf-8-sig", newline="") as f:
        filled = list(csv.DictReader(f))
    missing = [r["n"] for r in filled if not (r.get("human_answer") or "").strip()]
    if missing:
        raise SystemExit(f"human_answer is empty in rows {', '.join(missing)}")
    by_id = {r["record"]: r for r in score_pilot()}

    results = []
    for lab in filled:
        row = by_id[lab["record"]]
        results.append({"n": lab["n"], "record": lab["record"], "task": row["task"],
                        "format": row["format"],
                        "bucket": row["bucket"], "gold": row["gold"],
                        "extracted_answer": row["extracted_answer"],
                        "human_answer": lab["human_answer"].strip(),
                        "correct": row["correct"], "lenient_correct": row["lenient_correct"],
                        **compare(row, lab["human_answer"]),
                        "notes": (lab.get("notes") or "").strip()})

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)

    def rate(rs: list[dict[str, Any]], key: str) -> str:
        return f"{sum(r[key] for r in rs)}/{len(rs)}" if rs else "n/a"

    valid = [r for r in results if r["bucket"] in ("correct", "wrong")]
    fails = [r for r in results if r["bucket"] == "format_fail"]
    print(f"Extractor vs hand labels, {len(results)} pilot outputs -> {out}")
    print(f"  extraction agrees (format-valid outputs): {rate(valid, 'agree')}")
    for task in QUOTA:
        print(f"    {task}: {rate([r for r in valid if r['task'] == task], 'agree')}")
    print(f"  strict correct = hand-label correct (format-valid outputs): "
          f"{rate(valid, 'strict_agrees')}")
    print(f"  format_fail outputs where a person still finds an answer: "
          f"{sum(r['human_answer'].upper() != NONE for r in fails)}/{len(fails)}")
    print(f"  lenient correct = hand-label correct (all outputs): "
          f"{rate(results, 'lenient_agrees')}")
    off = [r for r in results if not r["agree"] and r["bucket"] != "format_fail"]
    if off:
        print("  disagreements on format-valid outputs:")
        for r in off:
            print(f"    #{r['n']} {r['record']}: extractor {r['extracted_answer']!r}, "
                  f"hand {r['human_answer']!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample", help="write the blind labelling sheet")
    s.add_argument("--sheet", type=Path, default=SHEET)
    e = sub.add_parser("evaluate", help="compare a filled sheet with the extractor")
    e.add_argument("--labels", type=Path, default=SHEET)
    e.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.cmd == "sample":
        cmd_sample(args.sheet)
    else:
        cmd_evaluate(args.labels, args.out)


if __name__ == "__main__":
    main()
