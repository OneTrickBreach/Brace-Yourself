# results/benchmarks/

These files are written by `scripts/benchmark.py`. Each one is `<model>-<whitespace setting>.json`, where the setting is `any` (free whitespace), `compact` (no whitespace) or `ws<N>` (each whitespace run capped at N characters). GSM8K files sit at the top level; Sports files are in `sports_understanding/`.

**What they're for:**
- **The Dec 1 gate (PLAN.md):** throughput and the projected GPU-hours for `main` and `topup`, from the GSM8K files (the task with the longest outputs).
- **The enforced-JSON whitespace setting.** It is the same for every model: `ws8` (PLAN.md). `--whitespace-table [--task sports_understanding]` puts the three settings side by side, which also gives the whitespace-sensitivity result for the paper.
- **Pilot check 1:** whether keys come out in the schema's order.

**What each file measures**, per condition:
- **Malformed:** truncated at the token cap, schema-invalid, or an answer field that isn't a plain number (GSM8K) or exactly yes/no (Sports). Grammar-constrained output can be valid JSON with junk inside, such as `{"answer": "fmt", ...}`. That happens when the grammar forces a token the model didn't intend, and truncation alone misses it.
- **`top_answer_share`:** the share of clean answers that are the single most common value. GSM8K answers vary by item, so a high share means canned answers: Llama in compact JSON wrote `374` or `486` for nearly every question. For Sports' yes/no, compare it with `gold_majority_share`.
- **`max_ws_run`:** the longest whitespace run, for spotting runaway whitespace.
- **`train_accuracy`:** accuracy on these non-test items. A sanity check, never a reason to pick a setting.

**How they were made:**
- 128 *non-test* items per condition (`free_ra`, `enforced_ra`, `enforced_ar`), greedy, 1,024-token cap, prompt version recorded in each file.
  - GSM8K: the train split. Schemas allow a string or a number as the answer (PLAN.md).
  - Sports: the full BIG-bench task minus every sentence in BBH (our test set), so no test item is touched. 738 such items, pinned in `configs/tasks/sports_understanding.yaml` (`dev_source`). Answers are string-only.
- `placeholder_prompts: true` means a minimal built-in prompt was used. Those numbers are approximate and are never results.
- Per-item outputs go to `outputs/` (gitignored), for inspecting them.

**What the current runs show (final prompts, v1, Nov 29):**
- **ws8 behaves like vLLM's default on both tasks.** The longest whitespace run is 3, so the cap never binds; malformed and accuracy match `any` within noise.
- **Compact is not neutral.** It changes the A→R condition on both tasks, in different directions:
  - GSM8K: canned answers and lower A→R accuracy (Gemma 11.7% → 1.6%, Llama 10.2% → 0.8%).
  - Sports: A→R answers shift toward "yes" (Qwen 38 → 70 of 128, Llama 6 → 39).
- **Sports with string-only answers is clean under ws8:** malformed ≤ 0.8% in every model (as under `any`), no truncation. Only compact produced malformed answers (Gemma A→R 5.5%). Llama's A→R top share of 95% is not a format failure: it answers "no" to almost everything when it has to answer first. Qwen leans "no" in every condition, free text included.
- **GSM8K A→R truncation is an order effect, not a format one.** Qwen 22%, Gemma 30% and Llama 66% of A→R outputs hit the 1,024-token cap, under every whitespace setting. The model commits to an answer, works out a different one in `reasoning`, then loops trying to reconcile them ("But the expected answer is 160..."). Across all four models under ws8, the committed answer is right in 1 of the 151 truncated A→R outputs, so the lenient re-score barely moves A→R accuracy.
- **Gemma writes JSON numbers in A→R** (87 of 90 untruncated) although the prompt asks for strings, so the GSM8K grammar's number option is still needed.

**History (Nov 29).** The first runs used string-only GSM8K answers, and with free whitespace they collapsed (Phi A→R 66% truncated from runaway whitespace, Gemma R→A 96%, junk answers such as `"fmt"` in every model). Allowing GSM8K answers to be numbers removed the runaway entirely. The prompt wording then moved from v0 to v1 (PR #4 and PR #5) with no change beyond noise. Older numbers are in the git history of this folder.

**Caveat:** vLLM greedy decoding isn't bit-reproducible across runs here. `free_ra`, which no whitespace setting affects, varies by about ±1% between runs. Treat differences of a point or two as noise.
