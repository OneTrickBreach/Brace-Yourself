# data/

| Folder | Contents | In git? |
|---|---|---|
| `raw/` | Untouched downloads, at each task config's `local_file` path. Pinned sources are in the table below | No, regenerable |
| `processed/` | **Frozen** item files and id lists, produced by `scripts/prepare_data.py` | **Yes**, small and needed to reproduce results |
| `annotations/` | Hand labels: extractor validation (50 items) and the error-analysis audit (~150 failures) | **Yes** |

## Tasks (M1 proposal §4, as updated in [PLAN.md](../PLAN.md))

| Task | Source (pinned) | Items | Sampling | Answer | License |
|---|---|---|---|---|---|
| GSM8K | HF `openai/gsm8k`, config `main`, split `test`, revision `740312a` (Cobbe et al., 2021) | 1,319 | full test set; **500-item first wave** (seed 6180) runs first | number after `####`, commas removed | MIT |
| Last Letter Concatenation | TODO (Pranav): built per Wei et al. (2022), or a published release | 500 | fixed seed | string | TODO |
| Sports Understanding | BIG-Bench Hard `bbh/sports_understanding.json`, commit `9ee07bd` (Suzgun et al., 2023) | 248 | all 250 BBH items minus 2 exact duplicates | `yes` / `no` | MIT |

- **500-first:** 500 GSM8K + 500 Last Letter + 248 Sports = 1,248 items per condition. The full design adds the 819-item GSM8K top-up, for 2,067 items.
- **Neutral-key subset:** 300 GSM8K items from inside the first wave + 200 Last Letter items, seed 6180.
- **When a TODO is filled in:** record the exact source (URL, HF revision or commit) in the table above *and* in `configs/tasks/*.yaml`.

## Processed files

| File | What | Written when |
|---|---|---|
| `<task>.jsonl` | the items, one per line (format below) | its builder exists |
| `gsm8k_500.json` | ids of the GSM8K first wave (500) | `gsm8k.jsonl` exists |
| `gsm8k_topup.json` | ids of the other GSM8K items (819) | `gsm8k.jsonl` exists |
| `neutral_key_subset.json` | ids of the neutral-key subset (300 GSM8K + 200 Last Letter) | `last_letter.jsonl` exists too |

`python scripts/prepare_data.py` builds every task whose builder exists and skips the rest. It then re-derives the id lists from the item files.

## Processed item format (the contract between data and harness)

One JSONL file per task: `processed/<task>.jsonl`. Each line is one item:

```json
{"id": "gsm8k-0000", "task": "gsm8k", "question": "Janet’s ducks lay 16 eggs per day...", "gold": "18", "meta": {"source_index": 0}}
```

| Field | Type | Notes |
|---|---|---|
| `id` | str | `<task>-<4-digit index>`, stable forever once frozen |
| `task` | str | matches a file stem in `configs/tasks/` |
| `question` | str | exactly what is inserted at `{question}` in the prompt |
| `gold` | str | normalised gold answer (a string even for numbers) |
| `meta` | object | free-form: source index, label strings, subset flags, etc. |

## Freezing rule

On Dec 1 (the pilot gate), `processed/` is frozen. After that:
1. Never regenerate it with a different seed or source.
2. If a fix is unavoidable, bump a version suffix (`gsm8k.v2.jsonl`) and note why here.
