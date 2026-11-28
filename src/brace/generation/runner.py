"""Experiment planning and execution.

``plan_jobs`` expands an experiment config into (model, task, condition) jobs and counts
generations. It needs no GPU, so ``scripts/run_generation.py --dry-run`` can check a plan
against the PLAN.md budget (12,232 generations per model for ``main``, 7,371 for ``topup``).
``run_experiment`` executes the plan; it is still a stub.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from brace.config import load_conditions, load_task_config, resolve_conditions


@dataclass(frozen=True)
class Job:
    model: str
    task: str
    condition: str
    n_items: int
    passes: int  # 2 for the two-pass reference, else 1
    subset: str  # "full" | "sample" | "neutral_key" | an item_subsets file stem, e.g. "gsm8k_500"

    @property
    def n_generations(self) -> int:
        return self.n_items * self.passes


def plan_jobs(experiment: dict[str, Any]) -> list[Job]:
    """Expand an experiment config (configs/experiments/*.yaml) into jobs.

    - ``n_items_per_task`` (pilot) caps every job at that many items.
    - ``item_subsets`` (main, topup) restricts a task to a frozen id list in data/processed/.
    - Neutral-key conditions run only on tasks with ``neutral_key_items > 0``.
    - A ``neutral_key`` block (main) adds the neutral-key conditions on its item subset.
    """
    conditions = load_conditions()
    sample_n: int | None = experiment.get("n_items_per_task")
    selected = resolve_conditions(experiment["conditions"], conditions)
    item_subsets: dict[str, dict[str, Any]] = experiment.get("item_subsets") or {}

    neutral = experiment.get("neutral_key") or {}
    neutral_conds = (
        resolve_conditions(neutral.get("conditions", ["neutral_key"]), conditions)
        if neutral.get("enabled")
        else []
    )

    jobs: list[Job] = []
    for model in experiment["models"]:
        for task in experiment["tasks"]:
            task_cfg = load_task_config(task)
            for cid in selected:
                spec = conditions[cid]
                passes = 2 if "pass1" in spec else 1
                if spec["group"] == "neutral_key":
                    cap = task_cfg.get("neutral_key_items", 0)
                    if cap == 0:
                        continue
                    n = min(sample_n, cap) if sample_n else cap
                    subset = "sample" if sample_n else "neutral_key"
                elif sample_n:
                    n, subset = sample_n, "sample"
                elif task in item_subsets:
                    n = item_subsets[task]["n_items"]
                    subset = item_subsets[task]["file"].removesuffix(".json")
                else:
                    n, subset = task_cfg["n_items"], "full"
                jobs.append(Job(model, task, cid, n, passes, subset))
            for cid in neutral_conds:
                if cid in selected:
                    continue
                n = (neutral.get("items") or {}).get(task, 0)
                if n:
                    jobs.append(Job(model, task, cid, n, 1, "neutral_key"))
    return jobs


def run_experiment(experiment: dict[str, Any], models: list[str] | None = None) -> None:
    """Execute every job in the plan and write outputs as specified in results/README.md.

    Plan of record:
    - Load each model's engine once and run its jobs (models in config order: Qwen and
      Gemma first, so complete results exist even if Llama or Phi hit setup problems).
    - Write ``results/generations/<experiment>/<model>/<task>/<condition>.jsonl`` plus a
      ``.meta.json`` sidecar (model revision, vLLM/XGrammar versions, decoding settings,
      prompt-template version, git commit, GPU, timestamps).
    - Resume safely: skip (item, condition) pairs already present in the output file.
    - Two-pass: pass 1 free-form, then pass 2 enforced JSON with the pass-1 output inserted.
    """
    raise NotImplementedError("TODO(harness): implement the generation loop")
