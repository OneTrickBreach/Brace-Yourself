# results/

| Folder | Contents | In git? |
|---|---|---|
| `generations/` | Raw model outputs, one JSONL per (experiment, model, task, condition) | No, share via the team Drive. **`*.meta.json` sidecars are committed.** |
| `scored/` | Per-item scores produced by `scripts/score.py` | No, share via the team Drive |
| `tables/` | Aggregate CSVs that back every number in the poster and paper | **Yes** |
| `figures/` | Final figures (PDF/PNG) used in the poster and paper | **Yes** |

`tables/` and `figures/` have one folder per analysis.
- **`main+topup/` is the primary analysis:** all 1,319 GSM8K items, 500 Last Letter and 248 Sports, from `python scripts/analyze.py --experiment main topup`.
- `main/` has the 500-first GSM8K wave only.

Both use the scorer frozen on Dec 2 (`a8e5743`).

## Generation record format

Path: `generations/<experiment>/<model>/<task>/<condition>.jsonl`. One line per generation:

| Field | Notes |
|---|---|
| `item_id` | from `data/processed/<task>.jsonl` |
| `model`, `task`, `condition` | ids from `configs/` |
| `pass` | `1` for single-pass conditions; `1` or `2` for `two_pass` |
| `prompt` | the exact rendered prompt (after the chat template) |
| `output` | raw generated text |
| `n_prompt_tokens`, `n_output_tokens` | token counts |
| `finish_reason` | `stop` or `length`. `length` means truncated, which matters for the truncation validity check. |
| `latency_s` | amortized wall-clock seconds: the batch's time divided by its size (vLLM runs a batch concurrently, so per-request latency is not meaningful offline) |

## Run metadata sidecar (`<condition>.meta.json`, committed)

Each run records the following, so that every result can be reproduced:
- the resolved model id and **revision**
- dtype and quantization
- the vLLM and XGrammar versions
- the decoding settings and seed
- the prompt-template `version`
- the git commit of this repo
- the GPU name
- start and end timestamps
- throughput: generations/s and output tokens/s

The sidecar keeps a `runs` list. Each invocation (including resumes) appends one entry, so a job finished over several sessions keeps every run's provenance. `complete` says whether the JSONL has all of the job's generations.

## Scored record format

Each scored record has every generation field plus the following:

| Field | Notes |
|---|---|
| `parsed_ok` | output parses as JSON (JSON conditions only) |
| `schema_valid` | parsed output validates against the condition's schema |
| `emitted_keys` | keys in the order they were actually generated |
| `order_compliant` | `emitted_keys` matches the schema's declared order |
| `extracted_answer` | output of the common extractor (`null` if none) |
| `correct` | `extracted_answer` matches `gold` after the pre-registered normalisation |
| `usable` | `correct` **and** compliant with the requested format (the M1 "usable-answer rate") |
| `truncated` | `finish_reason == "length"` |
| `reasoning_claim` | answer stated inside the reasoning field, used for reasoning–answer agreement (mechanism) |
| `bucket` | exactly one of `truncated` → `format_fail` → `wrong` → `correct`, checked in that order (PLAN.md). `format_fail` means invalid JSON or schema for JSON arms, or no `Answer:` marker for free text. |
| `lenient_correct` | sensitivity re-score: like `correct`, but code fences and prose around JSON are stripped and the answer is pulled out of broken JSON. Free-text scoring is unchanged. |

Invalid JSON counts as **wrong**, and parse failures are also reported separately.

Scored files mirror the generations layout: `scored/<experiment>/<model>/<task>/<condition>.jsonl`. For two-pass, only pass 2 is scored.

**Fake data for building the scorer and the analysis before real runs exist:**
- `tests/fixtures/generations/` holds hand-written generations, and `tests/fixtures/expected_scores.jsonl` gives the right answer for each.
- `python tests/fixtures/fake_scored.py` writes synthetic scored records to `results/scored/fake/`.
