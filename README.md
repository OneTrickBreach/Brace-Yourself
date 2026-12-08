# Brace Yourself

**Is the JSON "tax" on LLM reasoning paid by the format, or by the field order?**

CS6180 Generative AI (Fall 2026) final project.
**Team:** Ishan Biswas · Pranav Gupta · Vivek Gopalakrishnan Iyer

> **Status (Dec 7):** all runs are done: pilot, `main`, the GSM8K top-up and every robustness check (2,048 tokens, 3 sampled seeds, Llama at 16-bit). Scoring is frozen at `a8e5743`. Results are in `results/tables/main+topup/` and `results/tables/robustness/`. The error audit is coded: [`data/annotations/error_audit.csv`](data/annotations/error_audit.csv). Read PLAN.md's "Dec 2 review", robustness results and error-audit results before quoting numbers.
> **👉 Who does what, and when: [PLAN.md](PLAN.md).**
> **Design of record:** [M1 proposal](docs/M1%20project%20Proposal.pdf), with the updates in PLAN.md. **Team rules:** [charter](docs/Project%20Charter.pdf).

---

## Research question

When an LLM must return JSON, how much of any change in task accuracy is attributable to:
1. the output **constraint**
2. the generated **order** of reasoning and answer
3. the semantic cues carried by **field names**

| | Hypothesis |
|---|---|
| **H1: Order effect** | On multi-step reasoning, R→A beats A→R when the order is actually enforced. A→R scores land close to the answer-only floor. |
| **H2: Constraint effect** | With R→A, enforced JSON is *equivalent* to free text for most models: paired difference within ±2 pp, by a TOST test run per model, pooled across tasks. At least one model family shows a larger gap. |
| **H3: Name/order interaction** | Neutral keys (`field_a`/`field_b`) weaken the order effect. |
| **H4: Task moderation** | Order effects are smaller on the low-reasoning Sports control. |

## Experimental design

| Condition | Order | What it tests |
|---|---|---|
| Free text / prompted JSON / enforced JSON (6 core cells) | R→A and A→R | Constraint × generation-order interaction |
| Answer-only (control) | no reasoning field | Value of visible reasoning (floor) |
| Two-pass (reference) | reason, then format | Cost and quality of separating the steps |
| Neutral-key subset (enforced JSON) | R→A and A→R | Field-label semantics vs. position |

| | |
|---|---|
| **Tasks** | GSM8K test (500-item first wave, of 1,319) · Last Letter Concatenation (500) · BIG-Bench Hard Sports Understanding (248). That is 1,248 items per condition, or 2,067 with the GSM8K top-up. |
| **Models** | Qwen3-4B-Instruct-2507 · Gemma-3-4B-it · Llama-3.1-8B-Instruct (4-bit) · Phi-4-mini-instruct |
| **Engine** | vLLM + XGrammar · greedy decoding · 1,024-token cap |
| **Budget** | 12,232 generations per model (48,928 in total); 19,603 per model with the top-up |
| **Stats** | Wilson CIs · exact McNemar + Holm · TOST (±2 pp) · mixed-effects logit (item random effect) |

Everything above is encoded in [`configs/`](configs/). `pytest` checks it against the numbers in [PLAN.md](PLAN.md).

## Repository layout

```
.
├── configs/                  all experimental settings (no knobs in code)
│   ├── conditions.yaml       3×2 core + answer-only + two-pass + neutral-key
│   ├── schemas/              JSON Schemas; declared key order = intended generation order
│   ├── models/               one YAML per model (HF id, revision, dtype, quantization)
│   ├── tasks/                one YAML per task (source, size, seed, scoring rule)
│   └── experiments/          pilot.yaml, main.yaml (500-first), topup.yaml
├── prompts/                  prompt templates; only the format block varies per condition
├── data/
│   ├── raw/                  downloads (gitignored)
│   ├── processed/            frozen item files, one JSONL per task (committed)
│   └── annotations/          hand labels: extractor check, error audit (committed)
├── src/brace/                the Python package
│   ├── data/                 Item type, loaders, task builders
│   ├── prompts.py            prompt rendering
│   ├── generation/           vLLM engine wrapper, run planner and loop
│   ├── scoring/              JSON validity + key order, answer extractor, metrics
│   ├── analysis/             statistics and plots
│   └── utils/                I/O, seeding, provenance
├── scripts/                  CLI entry points (prepare → generate → score → analyze)
├── notebooks/                exploration only
├── results/
│   ├── generations/          raw outputs (gitignored; *.meta.json committed)
│   ├── scored/               per-item scores (gitignored)
│   ├── tables/               aggregate CSVs (committed)
│   └── figures/              final figures (committed)
├── reports/                  M2 poster, M3 NeurIPS paper (+ references.bib)
├── docs/                     submitted M1 proposal and team charter
└── tests/                    config consistency, validity, run plan, stats, fake-data fixtures
```

## Setup

Scoring, analysis and tests run on any OS. **Generation needs Linux or WSL2 with CUDA**, because vLLM does not run natively on Windows. [`requirements.txt`](requirements.txt) pins the scoring and analysis stack, and [`requirements-gen.txt`](requirements-gen.txt) pins the generation stack (vLLM 0.34.0, torch 2.14.0, xgrammar 0.2.8, transformers 5.22.2), as recorded in every run's `meta.json`. `pyproject.toml` has the same packages with looser bounds (`pip install -e ".[dev]"`, `".[gen]"`).

```bash
# inside WSL2 (Ubuntu) or Linux
git clone https://github.com/OneTrickBreach/Brace-Yourself.git
cd Brace-Yourself
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e . --no-deps   # the exact versions we used
# for generation instead (Linux/WSL2 + CUDA only), in its own venv:
#   pip install -r requirements-gen.txt && pip install -e .
cp .env.example .env           # add HF_TOKEN (Gemma is gated)
pytest                         # all green = configs are consistent
```

Under WSL2, keep the **HF cache** on the Linux filesystem (the default `~/.cache/huggingface` is fine), not under `/mnt/c` or `/mnt/d`: loading weights from there is much slower. Running the code itself from the Windows checkout (`/mnt/d/...`) with a Linux venv works fine.

Before the main runs, measure each model with `python scripts/benchmark.py --model <name>` (throughput, key order, truncation, runaway whitespace). Then `--whitespace-table` compares the enforced-JSON whitespace settings (one setting for all models, PLAN.md) and `--summary` gives the Dec 1 gate verdict.

## Pipeline

```bash
python scripts/prepare_data.py                                  # 1. build data/processed/*.jsonl (frozen after the pilot)
python scripts/run_generation.py --experiment pilot --dry-run   # 2a. print the job plan and generation counts
python scripts/run_generation.py --experiment pilot             # 2b. generate (GPU)
python scripts/score.py --experiment pilot                      # 3. validity, key order, extraction, correctness
python scripts/analyze.py --experiment main topup --fit-mixed   # 4. tables, figures, mixed-effects fits (main + top-up pooled)
python scripts/free_text_first_answer.py                        # 5. free-text A->R scored on the first answer (sensitivity)
python scripts/h4_sports_moderation.py                          # 6. H4: order penalty by task (descriptive table + figure)
python scripts/h4_bootstrap.py                                  # 7. H4: bootstrap CIs, Holm-adjusted tests
python scripts/robustness.py                                    # 8. robustness checks vs main (after scoring robust_*)
python scripts/error_audit.py summarize --labels <3 sheets>     # 9. error audit: agreement, codes by stratum
python scripts/paper_extras.py                                  # 10. extra paper tables (paired effects with CIs, H3 by task, lenient, fences)
python reports/m3_paper/make_assets.py                          # 11. the paper's figures and LaTeX tables (committed tables only)
```

Steps 4–10 read the scored files in `results/scored/`, which are not in git (raw outputs are on the team Drive). Their outputs are committed in `results/tables/`, `results/figures/` and `data/annotations/`. Step 11 needs only the committed tables. The final report is [`reports/m3_paper/Brace_Yourself_M3_report.pdf`](reports/m3_paper/Brace_Yourself_M3_report.pdf).

## Implementation status

| Component | Status |
|---|---|
| Configs, schemas, experiment plans (`main` = 500-first, `topup`) | Done. Model revisions and the 4-bit Llama build are pinned at the pilot. |
| `scoring/validity.py`: JSON parse, schema validity, **emitted key order** | Done and tested |
| `generation/runner.plan_jobs` + `--dry-run` (reproduces the PLAN.md budget) | Done and tested |
| `analysis/stats.py`: Wilson CI, exact McNemar, Holm | Done and tested |
| GSM8K builder, subset id lists, `prepare_data.py` | Done (`data/processed/gsm8k*.json*`) |
| Fake generations + expected scores, synthetic scored data (`tests/fixtures/`) | Done |
| Sports builder (`data/processed/sports_understanding.jsonl`) | Done (Vivek, PR #3) |
| Last Letter builder (`data/processed/last_letter.jsonl`, neutral-key subset) | Done (Pranav, PR #6) |
| `prompts.py` + `prompts/templates.yaml` wording | Done (Vivek, PR #3/#4); frozen at the pilot |
| `generation/engine.py` + `run_experiment` (vLLM + XGrammar), `scripts/benchmark.py` | Done. Unit-tested with a fake engine; verified end to end on the GPU (WSL2). All 4 models benchmarked with the final prompts on GSM8K and Sports (`results/benchmarks/`). |
| `scoring/extract.py` + `scoring/metrics.py` | Done (Pranav, PR #6; fixes PR #9 Last Letter, PR #14 GSM8K worked answers). Frozen Dec 2 after the extractor check (`scripts/extractor_check.py`): 49/49 agreement with hand labels |
| TOST, mixed-effects model, H2/H3 tests, `scripts/analyze.py`, plots | Done (Vivek, PR #8/#10); mixed-effects fits for all 3 tasks in PR #30 |
| H4 (task moderation): `scripts/h4_sports_moderation.py`, `scripts/h4_bootstrap.py` | Done (Vivek, PR #29/#30) |
| Robustness checks (`scripts/robustness.py`) and error audit (`scripts/error_audit.py`) | Done (PR #23/#27, PR #26/#28) |
| Runs | Pilot and `main` done Dec 1 (all 4 models, all 3 tasks). GSM8K top-up done Dec 2 (all 4 models; 1,319 GSM8K items in total). Robustness reruns Dec 3 and Dec 7. `*.meta.json` in `results/generations/` |

Pilot checks to pass before the main runs (Dec 1, see PLAN.md):
1. Keys are emitted in schema order (including whitespace and `additionalProperties` handling).
2. Throughput and VRAM fit on the RTX 5070 Ti (12 GB). Apply the top-up gate.
3. The extractor is validated on 50 hand-checked items ([how](data/annotations/README.md)). Passed Dec 2: 49/49 on format-valid outputs.

## Schedule

The day-by-day schedule and who owns what are in [PLAN.md](PLAN.md). Milestones: **M2** (video + poster, preliminary results) on **Dec 6** ([requirements](reports/m2_poster/README.md)); **M3** (NeurIPS-format report, 7–12 pp, + code) on **Dec 14**.

## Working agreement (from the [team charter](docs/Project%20Charter.pdf))

- **Tasks.** [PLAN.md](PLAN.md) is the task list: one owner and a due date per task. Issues are optional.
- **Branches.** Branch off `main` (`feat/…`, `fix/…`, `exp/…`) and open a PR. **Another member approves before it merges.**
- **Internal deadlines.** These are 48 h before each external deadline. Model runs finish at least 24 h before analysis starts.
- **Reproducibility.** Use fixed seeds, keep prompts in `prompts/` and settings in `configs/`, and commit run metadata. Make no undocumented manual edits.
- **Never commit:** raw data downloads, raw generations, model weights, `.env`.
- **Integrity.** Report results honestly, including negative ones. Cite sources. Disclose AI-tool use.
