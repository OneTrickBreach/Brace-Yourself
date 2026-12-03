"""Free-text sensitivity check: score the FIRST Answer: section as well as the final one.

The frozen scorer (a8e5743) reads the answer after the LAST `Answer:` marker. In free_ar
some models write `Answer: X`, reason, then write a second `Answer: Y`, so the frozen score
credits a revised answer that JSON A->R cannot give. This table reports, per model, task and
free-text condition, how often an output has more than one marker and the accuracy on the
first answer, using the same extraction rules on the text before the second marker.

    python scripts/free_text_first_answer.py
    # -> results/tables/main+topup/free_text_first_answer.csv

The frozen score stays the primary number; this is a sensitivity analysis (PLAN.md).
"""

from __future__ import annotations

import json

import pandas as pd

from brace.config import RESULTS_DIR, load_task_config
from brace.scoring.extract import ANSWER_MARKER, extract_answer, normalize

EXPERIMENTS = ("main", "topup")
CONDITIONS = ("free_ra", "free_ar")


def first_answer(output: str, condition: str, answer_type: str) -> str | None:
    """The frozen extraction applied to the text before the second Answer: marker."""
    markers = list(ANSWER_MARKER.finditer(output))
    head = output[: markers[1].start()] if len(markers) > 1 else output
    return extract_answer(head, condition, answer_type=answer_type)


def main() -> None:
    rows = []
    types: dict[str, str] = {}
    for experiment in EXPERIMENTS:
        for path in sorted((RESULTS_DIR / "scored" / experiment).rglob("*.jsonl")):
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    r = json.loads(line)
                    if r["condition"] not in CONDITIONS:
                        continue
                    kind = types.setdefault(r["task"], load_task_config(r["task"])["answer_type"])
                    first = None if r["truncated"] else first_answer(
                        r["output"], r["condition"], kind
                    )
                    rows.append({
                        "model": r["model"], "task": r["task"], "condition": r["condition"],
                        "multi_marker": len(ANSWER_MARKER.findall(r["output"])) > 1,
                        "correct_final": r["correct"],
                        "correct_first": first is not None
                        and normalize(first, kind) == normalize(r["gold"], kind),
                    })

    table = (
        pd.DataFrame(rows)
        .groupby(["model", "task", "condition"])
        .agg(n=("correct_final", "size"), multi_marker_rate=("multi_marker", "mean"),
             accuracy_final=("correct_final", "mean"), accuracy_first=("correct_first", "mean"))
        .reset_index()
    )
    out = RESULTS_DIR / "tables" / "main+topup" / "free_text_first_answer.csv"
    table.to_csv(out, index=False)
    print(table.round(3).to_string(index=False))
    print(f"Table: {out}")


if __name__ == "__main__":
    main()
