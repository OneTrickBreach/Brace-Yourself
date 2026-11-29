# results/benchmarks/

These files are written by `scripts/benchmark.py`. Each one is `<model>-<whitespace setting>.json`, where the setting is `any` (free whitespace), `compact` (no whitespace) or `ws<N>` (each whitespace run capped at N characters).

**What they're for:**
- **The Dec 1 gate (PLAN.md):** throughput and the projected GPU-hours for `main` and `topup`.
- **The enforced-JSON whitespace setting.** It is the same for every model: `ws8` (PLAN.md). `--whitespace-table` puts the three settings side by side, which also gives the whitespace-sensitivity result for the paper.
- **Pilot check 1:** whether keys come out in the schema's order.

**What each file measures**, per condition:
- **Malformed:** truncated at the token cap, schema-invalid, or an answer field that isn't a plain number. Grammar-constrained output can be valid JSON with junk inside, such as `{"answer": "fmt", ...}` or `{"answer": ": 8", ...}`. That happens when the grammar forces a token the model didn't intend, and truncation alone misses it.
- **`top_answer_share`:** the share of clean answers that are the single most common value. GSM8K answers vary by item, so a high share means canned answers. Llama in compact JSON wrote `374` or `486` for nearly every question. Those are numeric, so they don't count as malformed, but they aren't answers.
- **`max_ws_run`:** the longest whitespace run, for spotting runaway whitespace.
- **`train_accuracy`:** a sanity check on these train items, never a reason to pick a setting.

**How they were made:**
- GSM8K *train* items only, 128 per condition (`free_ra`, `enforced_ra`, `enforced_ar`). Decoding is greedy with the 1,024-token cap.
- GSM8K schemas are loaded with the task's answer type, so a string or a number is allowed (PLAN.md).
- `placeholder_prompts: true` means a minimal built-in prompt was used. Those numbers are approximate and are never results.
- Per-item outputs go to `outputs/<model>-<setting>.jsonl`. That folder is gitignored; use it for inspecting the outputs.

**History (Nov 29).** The first runs used string-only answers, and with free whitespace they collapsed:
- Phi A→R: 66% truncated, from runaway whitespace.
- Gemma R→A: 96% truncated.
- Junk answers such as `"fmt"` appeared in every model.

Allowing GSM8K answers to be numbers removed the runaway entirely. Those older numbers are in the git history of this folder.

**Caveat:** vLLM greedy decoding isn't bit-reproducible across runs here. `free_ra`, which no whitespace setting affects, varies by about ±1% in mean length between runs. Treat differences of a point or two as noise.
