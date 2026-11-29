# results/benchmarks/

These files are written by `scripts/benchmark.py`. Each one is `<model>-<whitespace setting>.json`, where the setting is `any` (free whitespace), `compact` (no whitespace) or `ws<N>` (each whitespace run capped at N characters).

**What they're for:**
- **The Dec 1 gate (PLAN.md):** throughput and the projected GPU-hours for `main` and `topup`.
- **Choosing each model's enforced-JSON whitespace setting:** the rule is the lowest enforced truncation. `--whitespace-table` applies it.
- **Pilot check 1:** whether keys come out in the schema's order.

**How they were made:**
- GSM8K *train* items only, 128 per condition (`free_ra`, `enforced_ra`, `enforced_ar`). Decoding is greedy with the 1,024-token cap.
- `placeholder_prompts: true` means a minimal built-in prompt was used. Those numbers are approximate and are never results. Re-run once `prompts.py` exists.

**Caveat:** vLLM greedy decoding isn't bit-reproducible across runs here. `free_ra`, which no whitespace setting affects, varies by about ±1% in mean length between runs. Treat differences of a point or two as noise.
