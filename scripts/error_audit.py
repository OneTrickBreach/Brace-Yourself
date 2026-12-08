"""Error audit (PLAN.md, lane E): hand-code about 150 failures by cause.

    python scripts/error_audit.py sample                       # 1. write the 3 coding sheets
    python scripts/error_audit.py summarize --labels A B C     # 2. read the filled sheets

Failures come from the primary analysis: main + top-up, frozen scorer, the 6 core
conditions, all 4 models and all 3 tasks. They are drawn in 4 strata (STRATA below), each
spread evenly over the 12 model x task cells. Every coder gets 50 rows of their own plus the
same 10 shared rows, shuffled in, so the paper can report agreement between coders.

The sheets hold raw outputs, so they go under results/scored/audit/ (gitignored), with a key
file that maps each audit id to its record. Sheets don't show the model. `summarize` writes
ids and codes only, no output text (all committed):
  data/annotations/error_audit.csv          one row per audit id (shared rows by majority)
  data/annotations/error_audit_shared.csv   each coder's codes on the shared rows
  results/tables/main+topup/error_audit.csv primary codes by stratum and condition
How to code: data/annotations/README.md, "Error audit".
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

from brace.config import DATA_DIR, RESULTS_DIR
from brace.utils.io import read_jsonl

SEED = 6180
EXPERIMENTS = ("main", "topup")
MODELS = ("qwen3-4b", "gemma3-4b", "phi4-mini", "llama31-8b")
TASKS = ("gsm8k", "last_letter", "sports_understanding")
CODERS = ("ishan", "pranav", "vivek")
N_SHARED = 10

# name -> (rows, what a failure in this stratum is). The paired strata take an item only
# when the comparison condition got it right, so the failure is due to the change.
STRATA: dict[str, tuple[int, str]] = {
    "json_cost": (48, "enforced_ra wrong where free_ra is right (the constraint)"),
    "order": (48, "enforced_ar wrong where enforced_ra is right (the field order)"),
    "prompted": (30, "prompted_ra or prompted_ar wrong (JSON without a grammar)"),
    "free_text": (24, "free_ra wrong (the free-text baseline)"),
}
SHARED_PER_STRATUM = {"json_cost": 3, "order": 3, "prompted": 2, "free_text": 2}

CONDITION_LABEL = {
    "free_ra": "free text, reasoning first",
    "free_ar": "free text, answer first",
    "prompted_ra": "JSON asked for in the prompt, reasoning first",
    "prompted_ar": "JSON asked for in the prompt, answer first",
    "enforced_ra": "JSON enforced by a grammar, reasoning first",
    "enforced_ar": "JSON enforced by a grammar, answer first",
}
CODES = ("scorer_error", "escaping", "parse_failure", "premature_commitment",
         "truncation", "reasoning_error", "other")
REACHES = ("yes", "no")

AUDIT_DIR = RESULTS_DIR / "scored" / "audit"
KEY = AUDIT_DIR / "error_audit_key.csv"
OUT = DATA_DIR / "annotations" / "error_audit.csv"
SHARED_OUT = DATA_DIR / "annotations" / "error_audit_shared.csv"
TABLE = RESULTS_DIR / "tables" / "main+topup" / "error_audit.csv"
SHEET_FIELDS = ["n", "audit_id", "task", "format", "question", "gold", "scored_answer",
                "bucket", "finish_reason", "output_tokens", "output",
                "code", "second_code", "reaches_gold", "notes"]
KEY_FIELDS = ["audit_id", "stratum", "shared", "coder", "record", "experiment", "model",
              "task", "condition", "item_id", "bucket"]


def sheet_path(coder: str) -> Path:
    return AUDIT_DIR / f"error_audit_sheet_{coder}.csv"


def load_records(scored_dir: Path = RESULTS_DIR / "scored") -> dict[tuple, dict[str, Any]]:
    """(model, task, condition, item_id) -> scored record, main + top-up, core conditions."""
    records: dict[tuple, dict[str, Any]] = {}
    for exp in EXPERIMENTS:
        for model in MODELS:
            for task in TASKS:
                for cond in CONDITION_LABEL:
                    path = scored_dir / exp / model / task / f"{cond}.jsonl"
                    if not path.exists():
                        continue
                    for r in read_jsonl(path):
                        key = (model, task, cond, r["item_id"])
                        if key in records:
                            raise ValueError(f"{key} is in more than one experiment")
                        records[key] = {**r, "experiment": exp}
    return records


def candidates(records: dict[tuple, dict[str, Any]]) -> dict[str, dict[tuple, list[tuple]]]:
    """stratum -> (model, task) -> keys of the failures that qualify, sorted."""
    def ok(model: str, task: str, cond: str, item: str) -> bool:
        r = records.get((model, task, cond, item))
        return r is not None and r["bucket"] == "correct"

    def failed(key: tuple) -> bool:
        return records[key]["bucket"] != "correct"

    out: dict[str, dict[tuple, list[tuple]]] = {s: defaultdict(list) for s in STRATA}
    for key in sorted(records):
        model, task, cond, item = key
        if not failed(key):
            continue
        cell = (model, task)
        if cond == "enforced_ra" and ok(model, task, "free_ra", item):
            out["json_cost"][cell].append(key)
        if cond == "enforced_ar" and ok(model, task, "enforced_ra", item):
            out["order"][cell].append(key)
        if cond in ("prompted_ra", "prompted_ar"):
            out["prompted"][cell].append(key)
        if cond == "free_ra":
            out["free_text"][cell].append(key)
    return out


def spread(cells: dict[tuple, list[tuple]], n: int, rng: random.Random,
           taken: set[tuple]) -> list[tuple]:
    """Draw n keys round-robin over the cells, so they spread as evenly as the pools allow."""
    pools = {}
    for cell in sorted(cells):
        pool = [k for k in cells[cell] if k not in taken]
        rng.shuffle(pool)
        pools[cell] = pool
    order = sorted(pools)
    rng.shuffle(order)
    picked: list[tuple] = []
    while len(picked) < n and any(pools.values()):
        for cell in order:
            if pools[cell] and len(picked) < n:
                picked.append(pools[cell].pop())
    if len(picked) < n:
        raise ValueError(f"only {len(picked)} failures available, {n} wanted")
    return picked


def draw(records: dict[tuple, dict[str, Any]], seed: int = SEED) -> list[dict[str, Any]]:
    """The audit sample: shared rows first, then each coder's own, as key-file rows."""
    rng = random.Random(seed)
    cand = candidates(records)
    taken: set[tuple] = set()
    rows: list[dict[str, Any]] = []

    def add(key: tuple, stratum: str, shared: bool, coder: str) -> None:
        r = records[key]
        model, task, cond, item = key
        rows.append({
            "stratum": stratum, "shared": "yes" if shared else "no", "coder": coder,
            "record": f"{model}/{task}/{cond}/{item}", "experiment": r["experiment"],
            "model": model, "task": task, "condition": cond, "item_id": item,
            "bucket": r["bucket"],
        })

    for stratum, n_shared in SHARED_PER_STRATUM.items():
        for key in spread(cand[stratum], n_shared, rng, taken):
            taken.add(key)
            add(key, stratum, True, "all")
    for stratum, (n, _) in STRATA.items():
        keys = spread(cand[stratum], n, rng, taken)
        taken.update(keys)
        rng.shuffle(keys)
        for i, key in enumerate(keys):  # deal round-robin: each coder gets n / 3 per stratum
            add(key, stratum, False, CODERS[i % len(CODERS)])
    for i, row in enumerate(rows, 1):
        row["audit_id"] = f"EA{i:03d}"
    return rows


def sheet_row(r: dict[str, Any], question: str, audit_id: str) -> dict[str, Any]:
    return {
        "audit_id": audit_id, "task": r["task"], "format": CONDITION_LABEL[r["condition"]],
        "question": question, "gold": r["gold"], "scored_answer": r.get("extracted_answer"),
        "bucket": r["bucket"], "finish_reason": r["finish_reason"],
        "output_tokens": r["n_output_tokens"], "output": r["output"],
        "code": "", "second_code": "", "reaches_gold": "", "notes": "",
    }


def cmd_sample(seed: int = SEED) -> None:
    records = load_records()
    rows = draw(records, seed)
    questions = {}
    for task in TASKS:
        for it in read_jsonl(DATA_DIR / "processed" / f"{task}.jsonl"):
            questions[(task, it["id"])] = it["question"]

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    with open(KEY, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=KEY_FIELDS)
        w.writeheader()
        w.writerows({k: row[k] for k in KEY_FIELDS} for row in rows)

    for c, coder in enumerate(CODERS):
        mine = [row for row in rows if row["coder"] in (coder, "all")]
        random.Random(seed + 1 + c).shuffle(mine)  # shared rows mixed in, not on top
        # utf-8-sig so Excel opens it with the right encoding
        with open(sheet_path(coder), "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=SHEET_FIELDS)
            w.writeheader()
            for n, row in enumerate(mine, 1):
                rec = records[(row["model"], row["task"], row["condition"], row["item_id"])]
                q = questions[(row["task"], row["item_id"])]
                w.writerow({"n": n, **sheet_row(rec, q, row["audit_id"])})
        print(f"{sheet_path(coder)}: {len(mine)} rows")

    count = Counter((row["stratum"], row["task"]) for row in rows)
    print(f"\n{len(rows)} rows ({sum(row['shared'] == 'yes' for row in rows)} shared)")
    for stratum in STRATA:
        print(f"  {stratum:10} " + "  ".join(f"{t}={count[(stratum, t)]}" for t in TASKS))
    print(f"key: {KEY}")


def read_sheet(path: Path) -> dict[str, dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = {r["audit_id"]: r for r in csv.DictReader(f)}
    problems = []
    for aid, r in rows.items():
        code = r["code"].strip().lower()
        second = r["second_code"].strip().lower()
        reach = r["reaches_gold"].strip().lower()
        if code not in CODES:
            problems.append(f"{aid}: code {r['code']!r}")
        if second and second not in CODES:
            problems.append(f"{aid}: second_code {r['second_code']!r}")
        if reach not in REACHES:
            problems.append(f"{aid}: reaches_gold {r['reaches_gold']!r}")
        r.update(code=code, second_code=second, reaches_gold=reach)
    if problems:
        raise SystemExit(f"{path}:\n  " + "\n  ".join(problems))
    return rows


def fleiss_kappa(ratings: list[list[str]], categories: tuple[str, ...]) -> float | None:
    """Fleiss' kappa for items each rated by the same number of coders."""
    n = len(ratings[0])
    p_items, totals = [], Counter()
    for item in ratings:
        c = Counter(item)
        totals.update(c)
        p_items.append((sum(v * v for v in c.values()) - n) / (n * (n - 1)))
    p_bar = sum(p_items) / len(p_items)
    n_all = len(ratings) * n
    p_e = sum((totals[k] / n_all) ** 2 for k in categories)
    return None if p_e == 1 else (p_bar - p_e) / (1 - p_e)


def summarize(key: dict[str, dict[str, str]],
              sheets: dict[str, dict[str, dict[str, str]]]) -> list[dict[str, str]]:
    """One row per audit id. Shared rows take the majority of the three coders' codes
    (no majority = "disagree") and the majority reaches_gold."""
    results = []
    for aid, k in key.items():
        if k["shared"] == "yes":
            votes = Counter(sheets[c][aid]["code"] for c in CODERS).most_common()
            code = votes[0][0] if votes[0][1] >= 2 else "disagree"
            reach_votes = Counter(sheets[c][aid]["reaches_gold"] for c in CODERS)
            reach = reach_votes.most_common(1)[0][0]
            second, coder = "", "all"
        else:
            row = sheets[k["coder"]][aid]
            code, second, reach, coder = (row["code"], row["second_code"],
                                          row["reaches_gold"], k["coder"])
        results.append({**{f: k[f] for f in KEY_FIELDS if f not in ("shared", "coder")},
                        "shared": k["shared"], "coded_by": coder, "code": code,
                        "second_code": second, "reaches_gold": reach})
    return results


def code_table(results: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Primary-code counts and reaches_gold per stratum and condition, for the paper."""
    cells = sorted({(r["stratum"], r["condition"]) for r in results},
                   key=lambda sc: (list(STRATA).index(sc[0]), sc[1]))
    table = []
    for stratum, cond in cells:
        rs = [r for r in results if (r["stratum"], r["condition"]) == (stratum, cond)]
        c = Counter(r["code"] for r in rs)
        table.append({"stratum": stratum, "condition": cond, "n": len(rs),
                      **{code: c[code] for code in (*CODES, "disagree")},
                      "reaches_gold_yes": sum(r["reaches_gold"] == "yes" for r in rs)})
    return table


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def cmd_summarize(labels: list[Path], key_path: Path = KEY, out: Path = OUT,
                  shared_out: Path = SHARED_OUT, table_out: Path = TABLE) -> None:
    with open(key_path, encoding="utf-8", newline="") as f:
        key = {r["audit_id"]: r for r in csv.DictReader(f)}
    sheets = {}
    for path in labels:
        coder = next((c for c in CODERS if c in path.stem.lower()), None)
        if coder is None:
            raise SystemExit(f"{path}: name it after its coder ({', '.join(CODERS)})")
        sheets[coder] = read_sheet(path)
    if sorted(sheets) != sorted(CODERS):
        raise SystemExit(f"need one sheet per coder: {', '.join(CODERS)}")
    for coder, rows in sheets.items():
        want = {a for a, r in key.items() if r["coder"] in (coder, "all")}
        if set(rows) != want:
            raise SystemExit(f"{coder}: sheet rows don't match the key")

    shared = [a for a, r in key.items() if r["shared"] == "yes"]
    ratings = [[sheets[c][a]["code"] for c in CODERS] for a in shared]
    print(f"Shared rows ({len(shared)}), primary code:")
    for a, b in combinations(CODERS, 2):
        agree = sum(sheets[a][s]["code"] == sheets[b][s]["code"] for s in shared)
        print(f"  {a} vs {b}: {agree}/{len(shared)} agree")
    kappa = fleiss_kappa(ratings, CODES)
    print(f"  Fleiss' kappa: {kappa:.2f}" if kappa is not None else "  Fleiss' kappa: n/a")
    reach_same = sum(len({sheets[c][a]["reaches_gold"] for c in CODERS}) == 1 for a in shared)
    print(f"  reaches_gold unanimous: {reach_same}/{len(shared)}")

    results = summarize(key, sheets)
    write_csv(out, results)
    write_csv(shared_out, [{"audit_id": a, "stratum": key[a]["stratum"], "coder": c,
                            **{f: sheets[c][a][f] for f in ("code", "second_code",
                                                            "reaches_gold")}}
                           for a in shared for c in CODERS])
    table = code_table(results)
    write_csv(table_out, table)

    print("\nPrimary code by stratum and condition (shared rows by majority):")
    for t in table:
        codes = ", ".join(f"{c} {t[c]}" for c in (*CODES, "disagree") if t[c])
        print(f"  {t['stratum']:10} {t['condition']:12} n={t['n']:3}  {codes}")
        print(f"  {'':23} reasoning reaches the gold answer: {t['reaches_gold_yes']}/{t['n']}")
    print(f"\nwrote {out}\n      {shared_out}\n      {table_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sample", help="write the coding sheets and the key")
    s = sub.add_parser("summarize", help="read the filled sheets, write error_audit.csv")
    s.add_argument("--labels", type=Path, nargs="+", required=True,
                   help="the 3 filled sheets, each named after its coder")
    args = parser.parse_args()
    if args.cmd == "sample":
        cmd_sample()
    else:
        cmd_summarize(args.labels)


if __name__ == "__main__":
    main()
