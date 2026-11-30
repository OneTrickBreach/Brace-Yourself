
# data/

| Folder | Contents | In git? |
|---|---|---|
| `raw/` | Untouched downloads, at each task config's `local_file` path. Pinned sources are in the table below | No, regenerable |
| `processed/` | **Frozen** item files and id lists, produced by `scripts/prepare_data.py` | **Yes**, small and needed to reproduce results |
| `annotations/` | Hand labels: extractor validation (50 items) and the error-analysis audit (~150 failures) | **Yes** |

## Tasks (M1 proposal §4, as updated in [PLAN.md](../PLAN.md))

| Task | Source (pinned) | Items | Sampling | Answer | License |
|---|---|---|---|---|---|
| GSM8K | HF `openai/gsm8k`, config `main`, split `test`, revision `740312a` (Cobbe et al., 2021) | 1,319 | Full test set; **500-item first wave** (seed 6180) runs first | Number after `####`, commas removed | MIT |
| Last Letter Concatenation | Original synthetic questions generated from a fixed 80-word bank in `src/brace/data/tasks.py`, following the task described by Wei et al. (2022) | 500 | Seed 6180; 4–6 distinct words per question; unique word sequences | Concatenated final letters, lowercase string | Original synthetic dataset; no third-party dataset license |
| Sports Understanding | BIG-Bench Hard `bbh/sports_understanding.json`, commit `9ee07bd` (Suzgun et al., 2023) | 248 | All 250 BBH items minus 2 exact duplicates | `yes` / `no` | MIT |

- **500-first:** 500 GSM8K + 500 Last Letter + 248 Sports = 1,248 items per condition. The full design adds the 819-item GSM8K top-up, for 2,067 items.
- **Neutral-key subset:** 300 GSM8K items from inside the first wave + 200 Last Letter items, seed 6180.
- **Source documentation:** Record the exact external source and revision for downloaded datasets, or the generator implementation and random seed for synthetic datasets, in this table and `configs/tasks/*.yaml`.

### Last Letter Concatenation generation details

The Last Letter dataset is generated locally rather than downloaded from a published benchmark.

- **Task reference:** Last Letter Concatenation, as described by Wei et al. (2022).
- **Generation method:** Fixed word bank containing 80 English words, defined in `build_last_letter()` in `src/brace/data/tasks.py`.
- **Number of questions:** 500.
- **Random seed:** 6180.
- **Question length:** 4–6 distinct words, sampled without replacement.
- **Duplicate handling:** Duplicate ordered word sequences are excluded.
- **Gold-answer generation:** Concatenate the final character of each word in the original order and convert the result to lowercase.
- **Item IDs:** `last_letter-0000` through `last_letter-0499`.
- **Reproducibility:** Using the same generator, word bank, seed, and configuration produces identical items.

Example:

**Question:**
Take the last letter of each word and concatenate them in order: river garden cricket engine blanket

**Gold answer:** `rntet`

The 500 generated items are original synthetic evaluation questions, not the official evaluation set from Wei et al. (2022). Different questions may share the same correct answer, but their ordered word sequences are unique.

## Processed files

| File | What | Written when |
|---|---|---|
| `<task>.jsonl` | The items, one per line (format below) | Its builder exists |
| `gsm8k_500.json` | IDs of the GSM8K first wave (500) | `gsm8k.jsonl` exists |
| `gsm8k_topup.json` | IDs of the other GSM8K items (819) | `gsm8k.jsonl` exists |
| `neutral_key_subset.json` | IDs of the neutral-key subset (300 GSM8K + 200 Last Letter) | `last_letter.jsonl` exists too |

`python scripts/prepare_data.py` builds every task whose builder exists and skips the rest. It then re-derives the ID lists from the item files.

## Processed item format (the contract between data and harness)

One JSONL file per task: `processed/<task>.jsonl`. Each line is one item:

```json
{"id": "gsm8k-0000", "task": "gsm8k", "question": "Janet’s ducks lay 16 eggs per day...", "gold": "18", "meta": {"source_index": 0}}
```

| Field | Type | Notes |
|---|---|---|
| `id` | str | `<task>-<4-digit index>`, stable forever once frozen |
| `task` | str | Matches a file stem in `configs/tasks/` |
| `question` | str | Exactly what is inserted at `{question}` in the prompt |
| `gold` | str | Normalised gold answer (a string even for numbers) |
| `meta` | object | Free-form: source index, label strings, subset flags, etc. |

## Freezing rule

On Dec 1 (the pilot gate), `processed/` is frozen. After that:

1. Never regenerate it with a different seed or source.
2. If a fix is unavoidable, bump a version suffix (`gsm8k.v2.jsonl`) and note why here.
```

