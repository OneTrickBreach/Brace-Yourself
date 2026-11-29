# results/benchmarks/

These files are written by `scripts/benchmark.py`. Each one is `<model>-<whitespace setting>.json`, where the setting is `any` (free whitespace), `compact` (no whitespace) or `ws<N>` (each whitespace run capped at N characters).

**What they're for:**
- **The Dec 1 gate (PLAN.md):** throughput and the projected GPU-hours for `main` and `topup`.
- **Choosing each model's enforced-JSON whitespace setting:** the rule is the lowest *malformed* rate, averaged over enforced R→A and A→R. `--whitespace-table` applies it.
  - Malformed means truncated at the token cap, schema-invalid, or an answer field that isn't a plain number.
  - The last part matters: grammar-constrained output can be valid JSON with junk inside, such as `{"answer": "fmt", ...}` or `{"answer": ": 8", ...}`. That happens when the grammar forces a token the model didn't intend. Truncation alone misses it.
  - Accuracy on these train items (`train_accuracy`) is recorded for information only, so the setting isn't picked for whatever makes enforced JSON score best.
- **Pilot check 1:** whether keys come out in the schema's order.

**How they were made:**
- GSM8K *train* items only, 128 per condition (`free_ra`, `enforced_ra`, `enforced_ar`). Decoding is greedy with the 1,024-token cap.
- GSM8K schemas are loaded with the task's answer type, so a string or a number is allowed (PLAN.md).
- `placeholder_prompts: true` means a minimal built-in prompt was used. Those numbers are approximate and are never results. Re-run once `prompts.py` exists.
- Per-item outputs go to `outputs/<model>-<setting>.jsonl`. That folder is gitignored; use it for inspecting the outputs.

**Caveat:** vLLM greedy decoding isn't bit-reproducible across runs here. `free_ra`, which no whitespace setting affects, varies by about ±1% in mean length between runs. Treat differences of a point or two as noise.
