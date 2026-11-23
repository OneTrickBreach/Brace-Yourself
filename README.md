# Brace Yourself

**Is the JSON "tax" on LLM reasoning paid by the format, or by the field order?**

CS6180 Generative AI (Fall 2026) final project.
**Team:** Ishan Biswas · Pranav Gupta · Vivek Gopalakrishnan Iyer

> **Status:** repository scaffold. The harness and pilot are in progress.
> **Design of record:** [M1 proposal](docs/M1%20project%20Proposal.pdf). **Team rules:** [charter](docs/Project%20Charter.pdf).

---

## Research question

When an LLM must return JSON, how much of any change in task accuracy is attributable to:
1. the output **constraint**
2. the generated **order** of reasoning and answer
3. the semantic cues carried by **field names**

| | Hypothesis |
|---|---|
| **H1: Order effect** | On multi-step reasoning, R→A beats A→R when the order is actually enforced. A→R scores land close to the answer-only floor. |
| **H2: Constraint effect** | With R→A, enforced JSON is *equivalent* to free text for most models: paired difference within ±2 pp, by a TOST test. At least one model family shows a larger gap. |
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
| **Tasks** | GSM8K test (1,319) · Last Letter Concatenation (500) · BIG-bench Sports Understanding (300). That is 2,119 items per condition. |
| **Models** | Qwen3-4B-Instruct-2507 · Gemma-3-4B-it · Llama-3.1-8B-Instruct (4-bit) · Phi-4-mini-instruct |
| **Engine** | vLLM + XGrammar · greedy decoding · 1,024-token cap |
| **Budget** | 20,071 generations per model, about 80k in total |
| **Stats** | Wilson CIs · exact McNemar + Holm · TOST (±2 pp) · mixed-effects logit (item random effect) |

Everything above is encoded in [`configs/`](configs/). `pytest` checks it against the proposal's numbers.

## Repository layout

```
.
├── configs/                  all experimental settings (no knobs in code)
│   ├── conditions.yaml       3×2 core + answer-only + two-pass + neutral-key
│   ├── schemas/              JSON Schemas; declared key order = intended generation order
│   ├── models/               one YAML per model (HF id, revision, dtype, quantization)
│   ├── tasks/                one YAML per task (source, size, seed, scoring rule)
│   └── experiments/          pilot.yaml, main.yaml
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
└── tests/                    config consistency, validity, run plan, stats
```

## Setup

Scoring, analysis and tests run on any OS. **Generation needs Linux or WSL2 with CUDA**, because vLLM does not run natively on Windows.

```bash
# inside WSL2 (Ubuntu) or Linux
git clone https://github.com/OneTrickBreach/Brace-Yourself.git
cd Brace-Yourself
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"        # core + tests
pip install -e ".[gen]"        # + vLLM (Linux/WSL2 + CUDA only)
cp .env.example .env           # add HF_TOKEN (Gemma and Llama are gated)
pytest                         # all green = configs are consistent
```

Under WSL2, keep the repo and the HF cache on the Linux filesystem (`~/…`), not under `/mnt/c` or `/mnt/d`. Model loading from `/mnt/c` or `/mnt/d` is much slower.

## Pipeline

```bash
python scripts/prepare_data.py                                  # 1. build data/processed/*.jsonl (frozen after the pilot)
python scripts/run_generation.py --experiment pilot --dry-run   # 2a. print the job plan and generation counts
python scripts/run_generation.py --experiment pilot             # 2b. generate (GPU)
python scripts/score.py --experiment pilot                      # 3. validity, key order, extraction, correctness
python scripts/analyze.py --experiment main                     # 4. tables and figures for the poster and paper
```

## Implementation status

| Component | Status |
|---|---|
| Configs, schemas, experiment plans (from the M1 proposal) | Done. Model revisions and the 4-bit Llama build are still to be pinned in the pilot. |
| `scoring/validity.py`: JSON parse, schema validity, **emitted key order** | Done and tested |
| `generation/runner.plan_jobs` + `--dry-run` (reproduces the 20,071/model budget) | Done and tested |
| `analysis/stats.py`: Wilson CI, exact McNemar, Holm | Done and tested |
| `data/tasks.py` builders and `prepare_data.py` | TODO (data owners) |
| `prompts/templates.yaml` wording | TODO (draft in the pilot, then freeze) |
| `generation/engine.py` + `run_experiment` (vLLM + XGrammar) | TODO |
| `scoring/extract.py` (common extractor + pre-registered normalisation) | TODO (freeze before main results) |
| `scoring/metrics.py`, TOST, mixed-effects model, plots | TODO |

Pilot checks to pass before the main runs (M1 §3–4):
1. Keys are emitted in schema order (including whitespace and `additionalProperties` handling).
2. Throughput and VRAM fit on the RTX 5070 Ti (12 GB).
3. The extractor is validated on 50 hand-checked items.

## Schedule

| Dates | Work |
|---|---|
| Nov 14–21 | Harness, verified order control, pilot |
| Nov 22 – Dec 3 | Primary runs (Qwen and Gemma first) |
| **Dec 4** | **M2:** video + poster with preliminary results |
| Dec 5–14 | Neutral-key ablation, error analysis (~150 coded failures), paper |
| **Dec 14** | **M3:** NeurIPS-format report (7–12 pp) + code |

## Working agreement (from the [team charter](docs/Project%20Charter.pdf))

- **Tasks.** Each task is a GitHub Issue with one owner, a due date and a status. Use the *Task* issue template.
- **Branches.** Branch off `main` (`feat/…`, `fix/…`, `exp/…`) and open a PR. **Another member approves before it merges.**
- **Internal deadlines.** These are 48 h before each external deadline. Model runs finish at least 24 h before analysis starts.
- **Reproducibility.** Use fixed seeds, keep prompts in `prompts/` and settings in `configs/`, and commit run metadata. Make no undocumented manual edits.
- **Never commit:** raw data downloads, raw generations, model weights, `.env`.
- **Integrity.** Report results honestly, including negative ones. Cite sources. Disclose AI-tool use.
