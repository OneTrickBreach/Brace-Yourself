# tests/fixtures/

This is fake data, so every lane can work without waiting on anyone else (PLAN.md, Day 0).

| Path | What | Used by |
|---|---|---|
| `processed/` | 2 items per task: real GSM8K and Sports items, made-up Last Letter items | the scorer, for gold answers |
| `generations/fake/fake-model/<task>/<condition>.jsonl` | 29 hand-written model outputs. They cover every condition and every bucket (correct, wrong, format_fail, truncated), plus key-order violations, code fences, numeric GSM8K answers (`"answer": 18`, allowed for GSM8K only) and the A→R truncation case. | lane C: scoring |
| `expected_scores.jsonl` | the right `bucket`, `correct`, `extracted_answer` and `lenient_correct` for each scored record, each with a one-line `note` explaining why | `tests/test_fixtures.py` |
| `fake_scored.py` | synthetic *scored* records with realistic effects, written to `results/scored/fake/` | lane C: stats and plots |

Point the scorer at the fixtures with `score_experiment(FIXTURES / "generations" / "fake", out_dir)`. Gold answers come from `FIXTURES / "processed"`.

If you change a scoring rule on purpose, update `expected_scores.jsonl` in the same PR.
