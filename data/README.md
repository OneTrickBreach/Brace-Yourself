# data/

| Folder | Contents | In git? |
|---|---|---|
| `raw/` | Untouched downloads (HF `datasets` cache exports, BIG-bench JSON, name lists) | No, regenerable |
| `processed/` | **Frozen** item files, one per task, produced by `scripts/prepare_data.py` | **Yes**, small and needed to reproduce results |
| `annotations/` | Hand labels: extractor validation (50 items) and the error-analysis audit (~150 failures) | **Yes** |

## Tasks (M1 proposal §4)

| Task | Source | Items | Sampling | Answer | License |
|---|---|---|---|---|---|
| GSM8K | `openai/gsm8k`, config `main`, split `test` (Cobbe et al., 2021) | 1,319 | full test set | number after `####` | MIT |
| Last Letter Concatenation | TODO: built per Wei et al. (2022), or a published release | 500 | fixed seed | string | TODO |
| Sports Understanding | TODO: BIG-bench `sports_understanding` (Srivastava et al., 2023) | 300 | fixed seed | label | Apache-2.0 |

- **Total:** 2,119 items per complete condition.
- **Neutral-key subset:** 500 of those items (300 GSM8K + 200 Last Letter), drawn with a fixed seed.
- **When the TODOs are filled in:** record the exact source (URL, HF revision or commit) and the seed in the table above *and* in `configs/tasks/*.yaml`.

## Processed item format (the contract between data and harness)

One JSONL file per task: `processed/<task>.jsonl`. Each line is one item:

```json
{"id": "gsm8k-0000", "task": "gsm8k", "question": "Janet's ducks lay 16 eggs per day...", "gold": "18", "meta": {"source_index": 0}}
```

| Field | Type | Notes |
|---|---|---|
| `id` | str | `<task>-<4-digit index>`, stable forever once frozen |
| `task` | str | matches a file stem in `configs/tasks/` |
| `question` | str | exactly what is inserted at `{question}` in the prompt |
| `gold` | str | normalised gold answer (a string even for numbers) |
| `meta` | object | free-form: source index, label strings, subset flags, etc. |

The neutral-key subset is stored as `processed/neutral_key_subset.json`, a list of item `id`s.

## Freezing rule

Once the pilot passes, `processed/` is frozen. After that:
1. Never regenerate it with a different seed or source.
2. If a fix is unavoidable, bump a version suffix (`gsm8k.v2.jsonl`) and note why here.
