# Brace Yourself: Plan

This is the working plan from now to the M3 report.

- The [M1 proposal](docs/M1%20project%20Proposal.pdf) is still the design. This file covers only what changed, who does what, and when.
- Everyone works in their own lane. The lanes meet only at the three files described in [Hand-offs](#hand-offs), so nobody waits on anybody.
- Tick the boxes as you go. That's the whole tracking system.

*Last updated: Dec 2, 2026*

---

## What changed since the proposal

These decisions are locked.
- **GSM8K, H2, Scoring and Parsing** follow from the prof's M1 feedback (2/2, Nov 23). The group agreed the GSM8K and H2 changes on Nov 27.
- **Sports** is simply the dataset we have.

| | Decision |
|---|---|
| **GSM8K** | A fixed 500-item subset (seed 6180) runs first, for every model and condition. The other 819 items are a *top-up*, run only if the pilot shows there's time. |
| **Sports** | BIG-Bench Hard `sports_understanding`, the file Vivek delivered: 250 items, 248 after dropping 2 exact duplicates. All 248 are used. BBH is the standard 250-example sample of the same BIG-bench task (the items aren't harder), so our numbers compare directly to the chain-of-thought literature. The 95% ceiling rule still applies. Cited as Suzgun et al., 2023 (in `references.bib`). |
| **H2** | The TOST (±2 pp) is run **per model, pooled across all 3 tasks**. Per task, the samples are too small for useful power: at 500 items the test passes at most ~28% of the time even when there's no real difference. |
| **Scoring** | Every output falls into exactly one `bucket`, checked in this order: **`truncated` → `format_fail` → `wrong` → `correct`**. `format_fail` means invalid JSON or schema, or no `Answer:` marker in free text. This splits the format tax from the reasoning tax, which was the prof's point #2. |
| **Parsing** | Strict parsing is primary: prose or a code fence around the JSON counts as a parse fail. A lenient re-score (strip fences, pull the answer out of broken JSON) is reported as a sensitivity check. |
| **JSON answer type** | GSM8K: the JSON answer may be a string **or** a number (`"18"` or `18`). Last Letter and Sports: string only. The same in every model and condition, prompted and enforced. Agreed by Vivek and Ishan, Nov 29. Set by `json_answer_types` in `configs/tasks/`. |

**Defaults.** Shout in the group before Dec 1 if you disagree. After that, these are frozen.
- Answer-only uses enforced JSON.
- The TOST interval is a paired bootstrap over items, stratified by task: 10,000 resamples, seed 6180.
- Two-pass, pass 2 uses the answer-only schema: it formats only the final answer, not a copy of the reasoning.
- The neutral-key subset is 300 items from inside GSM8K-500 plus 200 from Last Letter.
- Every 300-item robustness check reuses those same 300 GSM8K items. The sampled-seed check uses temperature 0.7.
- Prompt wording is drafted on GSM8K *train* items and made-up examples, never on test items. The pilot's test items are only for checking throughput, key order and the extractor, not for tuning wording.
- **Enforced-JSON whitespace is the same for every model.** Formatting whitespace is allowed, but each whitespace run is capped at 8 characters (`ws8`). This replaces the per-model rule from Nov 29: one setting removes a per-model confound.
  - Once GSM8K answers could be numbers, free whitespace gave no runaway in any model. On GSM8K and on Sports (string-only answers) the longest whitespace run is 3, so the cap never binds and outputs match vLLM's default.
  - The cap still guards against the runaway we saw when the grammar fought the model.
  - In the `main` outputs it binds on only 5 outputs, all Llama: 3 Sports two-pass pass-2 answers (an unescaped `"` closed the string early, so only whitespace or `}` could follow) and 2 GSM8K neutral-key outputs. On Last Letter the longest run is 3 in every model, so no separate Last Letter benchmark is needed.
  - Compact JSON is not neutral. On GSM8K it cut A→R accuracy in 3 of 4 models (Qwen unchanged); Llama, for example, wrote `374` as the answer to almost every question. On Sports it shifted A→R answers toward "yes".
  - `python scripts/benchmark.py --whitespace-table [--task sports_understanding]` shows the evidence, on non-test items only (GSM8K train; BIG-bench Sports items not in BBH). How much results depend on the whitespace setting is a finding for the paper.

**How the answer type is applied.** Always load a schema with its task: `load_schema(name, task)`, both for the engine's constraint and for scoring. The answer field then gets the task's type, so the two agree. A JSON number has to be turned into a string before normalising (for example `str(18)`). Two GSM8K fixtures now have numeric answers to check this. The prompts ask for strings in every JSON condition (v1), so no condition gets a different type cue. The GSM8K grammar still accepts a number, because Gemma writes one in A→R anyway (87 of 90 outputs on train items).

Why it matters: on the GPU test, models wrote GSM8K answers as JSON numbers. A string-only grammar pushed them into junk such as `{"answer": "fmt", ...}`. That's valid JSON with no answer, so it's neither a parse failure nor a wrong answer.

## Budget

| | GSM8K | Last Letter | Sports | Items per condition | Generations per model | All 4 models |
|---|---|---|---|---|---|---|
| **500-first** (always) | 500 | 500 | 248 | 1,248 | 12,232 | **48,928** |
| + top-up (if time) | 1,319 | 500 | 248 | 2,067 | 19,603 | 78,412 |

Per model, each item gets 9 generations (6 core + answer-only + 2 two-pass), plus 1,000 for the neutral-key subset.

**Gate.** At the pilot, measure seconds per generation for each model. Run the top-up only if the projection says `main` **and** the top-up (78,412 generations together) finish by **Dec 8**, so the error audit and the paper keep their days. Otherwise skip it.

---

## Lanes

Each lane lists what it needs to start. Everything it needs exists after Day 0 or comes from a fake file. Owners marked *(proposed)* are a suggestion; swap freely on the group.

### Day 0: setup, so every lane can start (Ishan, Nov 27; done in PR #1)
- [x] Updated `configs/` to the decisions above:
  - `main` = 500-first, plus a new `topup` experiment
  - Sports = BBH 248
  - source pins: GSM8K HF rev `740312a`, BBH commit `9ee07bd`
  - tests updated; `--dry-run` shows 12,232 per model
- [x] Wrote `build_gsm8k`. `data/processed/` now has `gsm8k.jsonl` (1,319 items), `gsm8k_500.json` and `gsm8k_topup.json`.
- [x] `prepare_data.py` skips builders that aren't written yet. It builds `neutral_key_subset.json` by itself once `last_letter.jsonl` exists.
- [x] Fake data in `tests/fixtures/`:
  - 29 hand-written outputs covering every condition and every bucket, each with its expected score
  - `fake_scored.py`, which writes synthetic scored records
- [x] README numbers and schedule now point here. The Suzgun et al. citation is added to `references.bib`.

### Lane A: data
| Owner | Task | Done when |
|---|---|---|
| **Pranav** | Last Letter: build 500 items (Wei et al. 2022 recipe or a published release; record which) in `build_last_letter` | `data/processed/last_letter.jsonl` has 500 items; `neutral_key_subset.json` builds. **Done Dec 1 (PR #6):** 500 synthetic items (80-word bank, 4–6 words, seed 6180), rebuilt identically from config. |
| **Vivek** | Sports: `build_sports_understanding` from `data/raw/sports_understanding/` (drop the 2 dups, gold = `yes`/`no`) | `data/processed/sports_understanding.jsonl` has 248 items. **Done Nov 29 (PR #3).** |

`data/raw/` is gitignored, so put your raw file at the `local_file` path in your task's config. The pinned sources (HF revision or repo commit) are in `configs/tasks/` and [data/README.md](data/README.md). Run `python scripts/prepare_data.py --task <yours>` and commit the resulting `data/processed/` files.

### Lane B: generation harness (no data needed beyond `gsm8k.jsonl`)
| Owner | Task | Done when |
|---|---|---|
| **Vivek** | `prompts.py` + wording in `prompts/templates.yaml`, for all conditions including two-pass. Runs on Windows, no GPU. | Every condition renders a sensible prompt for a GSM8K item; a unit test checks only the format block differs between conditions. **Done Nov 29 (PR #3); wording v1 merged Nov 29 (PR #4). PR #5 makes the A→R JSON block say "strings" like R→A, and tests that R→A and A→R blocks mirror each other.** |
| **Ishan** | `engine.py` (vLLM + structured outputs/XGrammar) + `runner.py` loop + `*.meta.json` sidecar. Runs in WSL2 on the GPU. | `run_generation.py --experiment pilot` runs end to end on Qwen and writes records in the [generations format](results/README.md). **Done Nov 29 (PR #2):** verified on the GPU (all 10 conditions, two-pass, resume). All 4 models are benchmarked with the real prompts. |

The two halves meet at `brace.prompts.render_messages(item, condition, templates)` and `render_two_pass_followup(item, pass1_output, templates)`. Both signatures are already fixed in the scaffold (`src/brace/prompts.py`), so the halves can be built apart from day 1.

### Lane C: scoring and analysis (builds against the fake generations)
| Owner | Task | Done when |
|---|---|---|
| **Pranav** | `extract.py` (common answer extractor + normalisation, strict and lenient) + `metrics.py` (`score_record`, `score_experiment`, `summarize`) | `pytest tests/test_fixtures.py` passes the currently skipped `test_score_record_matches_expected`. Every fake record gets the right bucket, answer and `correct`. **Done Dec 1 (PR #6).** The strict scorer agrees with the benchmark checker on 2,904 of 2,906 benchmark outputs. PR #9 joins separated single letters in Last Letter answers (`R-E-R-E` = `rere`; 10 of 200 pilot answers). PR #14 reads GSM8K answers written as working: the value after the last `=`, or the last line of the Answer section when the first line is a step (Llama `free_ra` on train items: 81% → 96%, no correct answer lost). |
| **Vivek** *(proposed)* | `stats.tost_paired` (pooled bootstrap), McNemar/Holm tables, mixed-effects logit (statsmodels is fine), and `plots.py` | Run `python tests/fixtures/fake_scored.py` for data. `analyze.py --experiment fake` writes the tables plus the **headline figure**: one stacked bar per condition (correct / wrong / format fail / truncated), faceted by model. **Done Dec 1:** PR #8 (H2 = `enforced_ra` vs `free_ra`, pooled per model) and PR #10 (H3 difference-in-differences). |

### Lane D: runs (Ishan's GPU; Colab for anything in parallel)
- [x] **Pilot (Dec 1), all 3 tasks, all 4 models.** GSM8K + Sports ran first; Last Letter (with its neutral-key jobs) followed after PR #6, with the same results on every check below. Phi fences prompted Last Letter JSON too (0/10).
  - **Key order: 0 violations.** Every finished enforced, answer-only and two-pass output is schema-valid with keys in schema order (truncated ones stop mid-JSON). Two-pass writes both passes. VRAM fits, no crashes.
  - **Gemma wraps prompted JSON in ```` ```json ```` fences every time** (0/18 parse strictly; Phi 1/5). Strict parsing counts that as `format_fail`, as pre-registered; the lenient re-score strips fences. Prompts were **not** reworded: pilot items are test items and are not for tuning.
  - Free-text A→R also hits the token cap on GSM8K (Gemma 2/5, Llama 3/5), the same reconciliation loop as in JSON A→R.
- [x] **Gate: passed.** About 4.8 GPU-hours for `main` and 7.6 with the top-up (benchmarks, final prompts), well inside Dec 8. So we run the top-up after `main`.
  - Models are ready: the HF token works, Gemma is accessible, and Llama is pinned to HF's AWQ INT4 build. Gemma and Qwen use a fixed KV-cache size to fit on 12 GB.
  - **For scoring and the headline figure:** many GSM8K A→R outputs hit the 1,024-token cap (Qwen 22%, Gemma 30%, Llama 66% on train items), under every whitespace setting. The model commits to an answer, works out a different one, then loops trying to reconcile them. The committed answer was right in 1 of 151 such outputs. So in A→R the `truncated` bucket is mostly wrong early answers, an order effect rather than a format failure; the lenient re-score shows this, and the error audit should code them as premature commitment. Details: `results/benchmarks/README.md`.
- [x] **Extractor check, done Dec 2:** Vivek labelled the blind 50-row pilot sheet (`python scripts/extractor_check.py sample`, rules in [data/annotations/README.md](data/annotations/README.md)).
  - The extractor agrees with the hand label on **49/49 format-valid outputs** (GSM8K 19/19, Last Letter 15/15, Sports 15/15).
  - The one format failure (Gemma, fenced JSON) still holds an answer a person can read; lenient scoring matches the hand label on 50/50.
  - Labels: [`data/annotations/extractor_check.csv`](data/annotations/extractor_check.csv).
- [x] **Freeze, Dec 2.** Prompts (v1) and all three datasets are frozen as of Dec 1 (Last Letter with PR #6). The extractor and scoring are frozen as of `a8e5743` (PR #6 + #9 + #14). Any later scoring change is reported in the paper as a deviation.
- [x] **Scored and analysed, Dec 2:** `main` and the top-up were scored with the frozen scorer: 70,144 records, all 1,319 GSM8K items. Tables and the headline figure are in `results/tables/main+topup/` and `results/figures/main+topup/`, from `python scripts/analyze.py --experiment main topup`.
  - 78,412 generations in total; 70,144 are scored, because two-pass counts only its pass 2.
- **Dec 2 review: what the main results do and don't show.** These go into the paper. The frozen scorer stays primary; nothing here changes it.
  1. **Free-text A→R mostly scores revised answers.** The frozen rule reads the answer after the *last* `Answer:` marker. In `free_ar`, Qwen writes a second `Answer:` after its reasoning in 48.5% of GSM8K outputs and 87.4% of Last Letter outputs (Gemma: 31.5% on GSM8K). JSON A→R can't do that.
     - Scored on the first answer, Qwen `free_ar` drops from 74.1% to 28.4% on GSM8K and from 66.2% to 0.2% on Last Letter; Gemma GSM8K from 32.3% to 9.9%. That puts them at the JSON A→R level.
     - Llama and Phi are unaffected.
     - Sensitivity table: `results/tables/main+topup/free_text_first_answer.csv` (`scripts/free_text_first_answer.py`).
     - Any figure with `free_ar` (the accuracy grid, the failure breakdown) needs that caveat in its caption.
  2. **H2 is supported for 1 of 4 models.** The pre-registered test is TOST, ±2 points, pooled over tasks. Only Gemma passes (+0.05, 90% CI −1.3 to +1.4), and only because its GSM8K loss (−2.4) and Last Letter gain (+7.2) cancel. Qwen and Phi are within 0.2 points of free text on GSM8K, but lose 9.0 and 23.0 points on Last Letter. Llama loses 27.1 on GSM8K and 58.2 on Last Letter. Report the per-task differences next to the pooled test.
  3. **H3 is small and depends on the task.** The interaction's 95% CI excludes 0 for Gemma, Llama and Phi, so names do matter somewhat.
     - On GSM8K the interaction is −2.7 to +5.0 points, against an order cost of 48–77.
     - On Last Letter, A→R is 0% with either key set, so the whole interaction comes from neutral keys *lowering* R→A (Gemma 27% → 11%).
     - Limitation: the neutral-key prompts still describe each field's role ("field_a contains your reasoning"), and their wording differs slightly from the standard prompts.
  4. **Gemma fences every prompted-JSON output.** 4,134 of 4,134 start with ```` ```json ````. Strict scoring calls them format failures, or truncated where they hit the cap. Lenient scoring recovers them: GSM8K `prompted_ra` is 85.7% lenient vs 84.5% enforced.
  5. **Answer-first vs the no-reasoning floor.** Qwen and Gemma `enforced_ar` sit at the answer-only floor. Phi and Llama are about 3.5–3.9 points *below* it.
- [x] **All 4 models, full `main`, done Dec 1.** All 3 tasks, every condition, neutral-key subset included: 112 jobs, each `meta.json` complete. Every finished enforced, answer-only and two-pass output is schema-valid with keys in order. Truncated ones are not, because they stop at the token cap.
  - Strict parsing will make Gemma's and Phi's prompted Last Letter JSON almost all `format_fail` (fenced).
  - A→R truncation on GSM8K is large (Llama `enforced_ar` 60%, Gemma `free_ar` 63%).
- [x] **Top-up done Dec 2** (gate passed): the 819 GSM8K top-up items for all 4 models, 32 jobs. Every job is complete with each item once. Every finished enforced, answer-only and two-pass output is schema-valid with keys in order. GSM8K now has all 1,319 test items. Robustness checks come next.
- [x] **Robustness reruns: all done.** The laptop part on Dec 3, Llama at 16-bit on Colab on Dec 7. Each runs on the same 300 GSM8K items: the neutral-key GSM8K items, as PLAN's defaults say. Each runs the 6 core conditions only. Answer-only and two-pass are left out, since they barely truncate and don't enter H1 or H2.

  | Experiment | What changes vs `main` | Generations | Where | Status |
  |---|---|---|---|---|
  | `robust_long` | `max_tokens` 2,048 (was 1,024) | 7,200 | laptop GPU | done Dec 3 |
  | `robust_seed1`–`3` | temperature 0.7, seeds 1, 2 and 3 | 3 × 7,200 | laptop GPU | done Dec 3 |
  | `robust_llama_fp16` | Llama at bf16 (`llama31-8b-fp16`, pinned base model) | 1,800 | Colab, L4 or A100: 16 GB of weights don't fit 12 GB, and a T4 has no bf16 | done Dec 7 (Colab L4, about 30 min, 2 compute units) |

  Results: scored with the frozen scorer, then `python scripts/robustness.py` compares each check with `main` on the same 300 items (`results/tables/robustness/accuracy.csv`, `effects.csv`). All 28,800 laptop generations and the 1,800 on Colab are complete: 102 jobs, each with all 300 items.
  1. **Answer-first stays at the floor.** Enforced A→R accuracy is within 3.3 points of `main` in every check, and never more than 1.3 points above the answer-only floor on these items (Qwen 27.0%, Gemma 12.3%, Phi 22.7%, Llama 11.7%).
     - The order penalty (`enforced_ar` − `enforced_ra`) moves by at most 2.6 points for Qwen, Gemma and Phi (−67 to −77 points).
     - Llama's is −52.7 at 2,048 tokens, as in `main`, and −43 to −47 when sampled, because its R→A drops under sampling.
  2. **The 1,024-token budget is not what drives the results.** At 2,048 tokens every cell except free-text A→R moves by at most 1.0 point.
     - A→R still hits the cap (Llama 58%, Gemma 28%), so those outputs loop rather than run out of room.
     - In `main`, the answer written before a truncated A→R output was correct in 7 of 1,511 GSM8K cases, so the `truncated` bucket hides almost no right answers.
     - The exception is free-text A→R for Gemma: 32.3% → 44.7%, with truncation down from 64% to 50%.
  3. **Llama's JSON cost holds.** With reasoning first, enforced JSON minus free text is −25.0 points at 2,048 tokens and −30.0 to −32.7 when sampled (`main`: −25.3). Qwen (0 to +1.7), Gemma (−1.0 to −2.3) and Phi (−0.3 to −4.7) stay small.
  4. **Without the grammar, sampling breaks Phi's JSON.** Phi's prompted R→A drops from 90.3% (greedy) to 62–68% at T = 0.7, with 21–29% format failures. Most are ```` ```json ```` fences, as with Gemma (45 of 63 in seed 1); lenient scoring recovers 83–86%.
     - Llama's prompted R→A also drops, from 51.3% to 36–42%.
     - Enforced JSON has no format failures in any check.
  5. **Quantization explains about a third of Llama's JSON cost, not all of it.** At bf16, Llama scores 88.7% in free-text R→A and 72.0% in enforced R→A. That is a JSON cost of −16.7 points (95% CI −22.0 to −11.3; McNemar 63 vs 13 discordant items, p < 10⁻⁸), against −25.3 for the 4-bit build on the same items. The paired difference is 8.7 points (95% CI 0.7 to 16.7; item bootstrap, 10,000 resamples, seed 6180).
     - Answer-first stays near the floor: enforced A→R is 10.0% (4-bit: 7.0%), and the order penalty is −62.0.
     - Prompted R→A rises from 51.3% to 74.3%, and its 28 format failures drop to 0.
     - Same vLLM 0.34.0, xgrammar 0.2.8, prompts, decoding and commit (`c1de44f`). The GPU differs (L4 vs the RTX 5070 Ti), and greedy vLLM varies by about ±1% between runs, so the 8.7 points have that noise on top.

Raw generations go to the team Drive, not git. Only the `*.meta.json` files are committed.

### Lane E: write-up
| What | Owner | When |
|---|---|---|
| M2 poster: 40×27 in landscape, < 15 MB. Spec: [`reports/m2_poster/README.md`](reports/m2_poster/README.md). **Done Dec 4:** [PDF](reports/m2_poster/Brace_Yourself_M2_poster.pdf) and a 250-PPI [JPG](reports/m2_poster/Brace_Yourself_M2_poster.jpg), built by `reports/m2_poster/poster/build_poster.py` from the results tables. It builds on Pranav's first draft's layout. | Ishan (Pranav drafted) | done Dec 4 |
| M2 video: 3–4 min, real voice (no AI voice; one narrator, no camera is fine; names + headshots on slide 1 are required): intro → progress → plan for the last week (who does what, risks). Unlisted link. Ishan makes the slides and the script ([deck](reports/m2_poster/Brace_Yourself_M2_video.pptx), [script](reports/m2_poster/video_script.md), [plan](reports/m2_poster/README.md#video-plan-updated-dec-2)); Vivek records | Ishan + Vivek | draft Dec 4, final Dec 5 |
| M2 submission: poster + video URL on Canvas, and the showcase form (title, TeamID, members, 100–150-word abstract, poster, video). One per team; abstract draft in the poster README | Ishan | done Dec 4 (due Dec 6, 8pm ET) |
| M2 Q&A: each of us asks ≥ 1 question on ≥ 2 other teams' cards; then we answer the questions on ours | All three | ask by Dec 11, 6pm; answer by Dec 14, 6pm |
| Error audit: 150 failures, 50 each, plus 10 shared rows for agreement. Codes: scorer error / escaping / parse failure / premature commitment / truncation / reasoning error. Sheets from `scripts/error_audit.py sample`; how to code: [`data/annotations/README.md`](data/annotations/README.md#error-audit-planmd-lane-e). **Done Dec 7**, results below | All three | done Dec 7 |
| M3 paper: NeurIPS 2024 template, 7–12 pages, at least 7 references, plus the code (repo link, README, [`requirements.txt`](requirements.txt)) and each member's peer assessment. **Draft Dec 7:** [PDF](reports/m3_paper/Brace_Yourself_M3_report.pdf), 12 pages, 30 references; build steps in [`reports/README.md`](reports/README.md#m3-paper). Review it and send changes on the group | All three | draft done Dec 7; comments by Dec 12; submit Dec 14 |

**Error audit results (Dec 7).** All 160 rows are coded (150 own + 10 shared). Labels: [`data/annotations/error_audit.csv`](data/annotations/error_audit.csv). Each coder's codes on the shared rows: [`error_audit_shared.csv`](data/annotations/error_audit_shared.csv). Counts by stratum and condition: `results/tables/main+topup/error_audit.csv`. Rerun with `python scripts/error_audit.py summarize --labels <the 3 sheets>`.
1. **Coders agree.** On the 10 shared rows, Fleiss' κ = 0.87 for the primary code: the three pairs agree on 9, 9 and 10 of 10. `reaches_gold` is unanimous on all 10. The one 2–1 split is a Last Letter output whose reasoning had the right letters but whose final string didn't (`other` vs `reasoning_error`). Ten rows give a wide interval, so report κ with that caveat.
2. **The JSON cost is a reasoning cost, not a formatting one.** All 51 `json_cost` failures (enforced R→A wrong where free text was right) are valid JSON with keys in order.
   - 48 are reasoning errors. The other 3 are `other`: two Last Letter answers that don't match the letters their reasoning worked out, and one with no worked derivation.
   - None are escaping, parse or truncation failures.
   - The reasoning reaches the gold answer in 1 of 51.
3. **Answer-first fails by early commitment, and the model often works out the right answer afterwards.** All 51 `order` failures (enforced A→R wrong where R→A was right) are premature commitment; 7 of them also hit the token cap while reconciling.
   - In 24 of 51 the reasoning written after the answer reaches the gold answer: 17 of 17 on GSM8K, 5 of 18 on Last Letter, 2 of 16 on Sports.
   - The premature-commitment code follows almost by construction here; the `reaches_gold` rate is the finding.
4. **Prompted JSON fails by fences and by order.** Of 32 prompted failures:
   - 11 are parse failures, every one a Markdown ```` ```json ```` fence, some with the right answer inside;
   - 14 are premature commitment, all in `prompted_ar`;
   - 6 are reasoning errors, all in `prompted_ra`;
   - 1 is escaping: LaTeX `\times` inside a JSON string, also truncated.
5. **The scorer is rarely wrong.** One of 160 rows is a scorer error: a free-text GSM8K answer written as "≈ 33%" against gold 33. The other 25 free-text failures are reasoning errors. The frozen scorer stays primary.

**Final stats (Dec 7, PR #29/#30).** All reproduce from the scored files with the commands in the README.
1. **H4 is supported against GSM8K.** The enforced-JSON order penalty (R→A − A→R) is smaller on Sports than on GSM8K for all four models: by 74.1 points (Gemma), 31.5 (Llama), 61.0 (Phi) and 60.7 (Qwen). Every 95% CI is far from 0, and Holm p < 0.001 (10,000 item bootstraps, seed 6180; `results/tables/main+topup/h4_bootstrap.csv`).
   - Against Last Letter the gap is significant for Gemma (25.8) and Qwen (55.8), but not for Llama (7.3, CI −1.0 to 15.5) or Phi (−0.1).
   - That comparison is floor-limited. Enforced A→R is 0% on Last Letter, so its penalty equals enforced R→A accuracy, which the JSON cost has already cut (Phi 9.2%, Llama 21.4%).
   - Sports also has little headroom: answer-only already scores 55–74%, and enforced R→A beats it by −0.4 to +11.3 points.
2. **Mixed-effects logit per task** (variational Bayes, item random intercept, model as a fixed effect; `mixed_effects_<task>.txt`). All three converge.
   - The enforced × answer-first interaction is −0.88 (posterior SD 0.05) on GSM8K, −5.25 (0.80) on Last Letter and 0.00 (0.08) on Sports.
   - Last Letter's interaction terms are near-separated, because A→R is 0%.
   - `free_ar` partly scores revised answers (Dec 2 review, item 1), and Gemma's prompted JSON is 0% under strict scoring (fences). Both feed these terms, so the paper reports them as posterior means ± SD next to the raw accuracies, not as p-values.

---

## Hand-offs

The lanes connect only through these files. Build against the format with fake data. Change a format only after a heads-up on the group.

| File | Written by | Read by | Format |
|---|---|---|---|
| `data/processed/<task>.jsonl` + subset id files | Lane A / Day 0 | Lane B | [data/README.md](data/README.md) |
| `results/generations/<exp>/<model>/<task>/<condition>.jsonl` | Lane B/D | Lane C | [results/README.md](results/README.md) |
| `results/scored/...` → `results/tables/`, `results/figures/` | Lane C | Lane E | [results/README.md](results/README.md) |

## Timeline

| Date | Milestone |
|---|---|
| Nov 27–28 | Day 0 merged |
| Nov 28–30 | Lanes A, B and C in parallel |
| **Dec 1** | Pilot + gate decision (passed) → **`main` done for all 4 models and all 3 tasks** |
| Dec 2–3 | Extractor check → scoring **freeze** → score `main` → first tables and figures → poster and video |
| Dec 2 | Top-up done (all 4 models) |
| Dec 3 | Robustness checks done on the laptop (2,048 tokens, 3 sampled seeds) |
| Dec 4 | Internal M2 deadline (charter: 48 h early): poster + video drafts |
| **Dec 6** | **M2 due, 8pm ET:** poster + video on Canvas and the showcase form (submitted Dec 4) |
| Dec 7 | Llama at 16-bit on Colab; error audit coded; final stats (H4, mixed effects) (all done) |
| Dec 7–11 | Presentation week: async Q&A in the showcase gallery (our questions due Dec 11, 6pm) |
| Dec 8–11 | Paper figures and draft |
| Dec 12 | Paper draft complete (internal deadline) |
| **Dec 14** | **M3:** NeurIPS-format report + code. Also answer the questions on our showcase card by 6pm. |

## If we fall behind

Drop these in this order. 1–4 are done (4 on Dec 7), so only 5 is left to drop.
1. GSM8K top-up
2. Sampled-seed robustness check
3. 2,048-token rerun (use the "finished in every condition" subset instead)
4. Llama fp16 reference (list it as a limitation)
5. Phi-4-mini

**Never drop:** the 6 core cells, answer-only, neutral-key, any of the 3 tasks, or the error audit.

## How we work

- Branch off `main`, open a small PR, and get one teammate's approval (charter). This plan is the task list, so Issues are optional.
- Stay in your lane's files. If you need to touch someone else's, give a quick heads-up first.
- The one research rule: prompts, extractor and scoring are frozen before anyone looks at main-run accuracy.
- Never commit raw data, raw generations, weights or `.env`.
