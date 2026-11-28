# configs/

Every experimental knob lives here, not in code. A run is fully described by an
experiment file plus the model, task, condition, schema and prompt files it references.

| Path | What it defines |
|---|---|
| `experiments/pilot.yaml` | Pilot: 155 generations per model to check throughput, VRAM and **key-order compliance** |
| `experiments/main.yaml` | Main runs, 500-first (GSM8K first wave + all Last Letter and Sports items): 12,232 generations per model, including the neutral-key subset. Also the robustness reruns (2,048 tokens, sampled seeds, Llama fp16) |
| `experiments/topup.yaml` | The other 819 GSM8K items, run only if the pilot gate allows (PLAN.md): 7,371 generations per model |
| `conditions.yaml` | The 3×2 core (free / prompted / enforced × R→A / A→R), answer-only control, two-pass reference, neutral-key pair |
| `schemas/*.json` | JSON Schemas for the JSON conditions. **Declared property order = intended generation order.** |
| `models/*.yaml` | One file per model: HF id, pinned revision, dtype, quantization, license |
| `tasks/*.yaml` | One file per task: source, item count, sampling seed, answer type, scoring rule |

Prompt templates live in [`../prompts/`](../prompts/).

## Conventions

- **Pin before you run.** Every `revision: null` / `TODO(pilot)` must be filled in before the main runs. The runner writes the resolved values into each run's `*.meta.json`.
- **Seeds.** `6180` is the project-wide default seed (item sampling and decoding). Change it only before `data/processed/` is frozen.
- **Answers are typed `string` in every schema.** That way one schema serves all three tasks, and the common extractor normalises them. Figure 1 of the proposal shows a numeric answer. If we switch GSM8K to `number`, do it for both orders and note it in the paper.
- **Key order is verified, not assumed.** JSON Schema does not fix generation order. The scorer logs the emitted key order of every JSON output (`src/brace/scoring/validity.py`). Order deviations are recorded and never silently reassigned.
- `tests/test_configs.py` checks these files for internal consistency. Run `pytest` after editing them.
