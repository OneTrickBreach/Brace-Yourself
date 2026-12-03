"""Experiment planning and execution.

``plan_jobs`` expands an experiment config into (model, task, condition) jobs and counts
generations. It needs no GPU, so ``scripts/run_generation.py --dry-run`` can check a plan
against the PLAN.md budget (12,232 generations per model for ``main``, 7,371 for ``topup``).

``run_experiment`` executes the plan:
- one engine per model, loaded once and reused for every task and condition
- outputs in ``results/generations/<experiment>/<model>/<task>/<condition>.jsonl``
  (record format: results/README.md), written in chunks so a crash loses little
- safe resume: (item, pass) pairs already in the output file are skipped
- two-pass: pass 1 free-form, then pass 2 formats the pass-1 output as JSON
- a ``<condition>.meta.json`` sidecar per job with provenance and throughput
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from brace import prompts
from brace.config import (
    DATA_DIR,
    RESULTS_DIR,
    load_conditions,
    load_model_config,
    load_prompt_templates,
    load_schema,
    load_task_config,
    resolve_conditions,
)
from brace.data.tasks import Item, draw_subset, load_items, load_subset_ids
from brace.utils.io import read_jsonl, write_json, write_jsonl
from brace.utils.provenance import environment_info
from brace.utils.seed import DEFAULT_SEED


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


# --- Items -------------------------------------------------------------------------------


def select_items(job: Job, experiment: dict[str, Any],
                 processed_dir: Path = DATA_DIR / "processed") -> list[Item]:
    """The exact items a job runs on, in source order. Raises if the count is off."""
    items = load_items(job.task, processed_dir)
    by_id = {i.id: i for i in items}
    if job.subset == "full":
        ids = list(by_id)
    elif job.subset == "sample":
        # Same seed for every condition, so the pilot's items are paired across conditions.
        ids = draw_subset(list(by_id), job.n_items, experiment.get("item_seed", DEFAULT_SEED))
    elif job.subset == "neutral_key":
        ids = [i for i in load_subset_ids("neutral_key_subset.json", processed_dir)
               if i in by_id]
    else:
        # A subset file may list several tasks' ids (robustness reuses neutral_key_subset.json);
        # keep this task's. The count check below still catches a missing or mistyped id.
        ids = [i for i in load_subset_ids(f"{job.subset}.json", processed_dir) if i in by_id]
    chosen = [by_id[i] for i in ids]
    if len(chosen) != job.n_items:
        raise ValueError(f"{job.task}/{job.condition}: {len(chosen)} items for subset "
                         f"{job.subset!r}, plan expects {job.n_items}")
    return chosen


# --- Running -------------------------------------------------------------------------------

EngineFactory = Callable[[dict[str, Any], dict[str, Any]], Any]


def output_path(out_root: Path, experiment: str, job: Job) -> Path:
    return out_root / experiment / job.model / job.task / f"{job.condition}.jsonl"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _record(job: Job, item: Item, pass_: int, result: Any) -> dict[str, Any]:
    return {
        "item_id": item.id,
        "model": job.model,
        "task": job.task,
        "condition": job.condition,
        "pass": pass_,
        "prompt": result.prompt,
        "output": result.output,
        "n_prompt_tokens": result.n_prompt_tokens,
        "n_output_tokens": result.n_output_tokens,
        "finish_reason": result.finish_reason,
        "latency_s": round(result.latency_s, 4),
    }


def _chunks(seq: list[Any], size: int) -> list[list[Any]]:
    return [seq[i:i + size] for i in range(0, len(seq), size)]


class _Stats:
    def __init__(self) -> None:
        self.n, self.out_tokens, self.wall_s = 0, 0, 0.0

    def add(self, results: list[Any], wall_s: float) -> None:
        self.n += len(results)
        self.out_tokens += sum(r.n_output_tokens for r in results)
        self.wall_s += wall_s


def _generate_into(engine: Any, path: Path, job: Job, pass_: int, items: list[Item],
                   messages: list[list[dict[str, str]]], decoding: dict[str, Any],
                   schema: dict[str, Any] | None, chunk_size: int, stats: _Stats) -> None:
    for item_chunk, msg_chunk in zip(_chunks(items, chunk_size), _chunks(messages, chunk_size),
                                     strict=True):
        start = time.perf_counter()
        results = engine.generate(msg_chunk, decoding, schema)
        stats.add(results, time.perf_counter() - start)
        if len(results) != len(item_chunk):
            raise RuntimeError(f"engine returned {len(results)} results for {len(item_chunk)}")
        write_jsonl(path, (_record(job, it, pass_, r) for it, r in zip(item_chunk, results,
                                                                        strict=True)),
                    append=True)


def repair_tail(path: Path) -> bool:
    """Drop a half-written last line (a crash mid-write). Returns True if it cut anything."""
    if not path.exists():
        return False
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return False
    path.write_bytes(data[: data.rfind(b"\n") + 1])
    return True


def run_job(engine: Any, job: Job, items: list[Item], experiment: dict[str, Any],
            templates: dict[str, Any], path: Path, chunk_size: int = 256) -> _Stats:
    """Generate whatever is missing from ``path`` for one job. Returns this run's stats."""
    spec = load_conditions()[job.condition]
    decoding = experiment["decoding"]
    if repair_tail(path):
        print(f"repaired a half-written last line in {path}", flush=True)
    done = {(r["item_id"], r["pass"]): r for r in read_jsonl(path)} if path.exists() else {}
    stats = _Stats()

    if job.passes == 1:
        todo = [it for it in items if (it.id, 1) not in done]
        schema = (load_schema(spec["schema"], job.task) if spec.get("constraint") == "enforced"
                  else None)
        msgs = [prompts.render_messages(it, job.condition, templates) for it in todo]
        _generate_into(engine, path, job, 1, todo, msgs, decoding, schema, chunk_size, stats)
        return stats

    # Two-pass: pass 1 is free-form reasoning; pass 2 formats it (spec["pass2"]).
    todo1 = [it for it in items if (it.id, 1) not in done]
    msgs1 = [prompts.render_messages(it, job.condition, templates) for it in todo1]
    _generate_into(engine, path, job, 1, todo1, msgs1, decoding, None, chunk_size, stats)

    pass1 = {r["item_id"]: r["output"] for r in read_jsonl(path) if r["pass"] == 1}
    todo2 = [it for it in items if (it.id, 2) not in done]
    msgs2 = [prompts.render_two_pass_followup(it, pass1[it.id], templates) for it in todo2]
    p2 = spec["pass2"]
    schema2 = load_schema(p2["schema"], job.task) if p2.get("constraint") == "enforced" else None
    _generate_into(engine, path, job, 2, todo2, msgs2, decoding, schema2, chunk_size, stats)
    return stats


def _write_meta(path: Path, job: Job, experiment: dict[str, Any], templates: dict[str, Any],
                engine_info: dict[str, Any], env: dict[str, Any], started: str,
                stats: _Stats) -> None:
    """Create or extend ``<condition>.meta.json``. Each invocation appends one run entry."""
    meta_path = path.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {
        "experiment": experiment["name"], "model": job.model, "task": job.task,
        "condition": job.condition, "subset": job.subset, "n_items": job.n_items,
        "passes": job.passes, "runs": [],
    }
    n_records = len(read_jsonl(path)) if path.exists() else 0
    meta["n_records"] = n_records
    meta["complete"] = n_records == job.n_generations
    meta["runs"].append({
        "started_at": started,
        "finished_at": _now(),
        "n_generated": stats.n,
        "wall_s": round(stats.wall_s, 2),
        "gens_per_s": round(stats.n / stats.wall_s, 3) if stats.wall_s else None,
        "output_tokens_per_s": round(stats.out_tokens / stats.wall_s, 1) if stats.wall_s
        else None,
        "decoding": experiment["decoding"],
        "prompt_template_version": templates.get("version"),
        "model": engine_info,
        "env": env,
    })
    write_json(meta_path, meta)


def run_experiment(
    experiment: dict[str, Any],
    models: list[str] | None = None,
    *,
    engine_factory: EngineFactory | None = None,
    out_root: Path = RESULTS_DIR / "generations",
    processed_dir: Path = DATA_DIR / "processed",
    templates: dict[str, Any] | None = None,
    chunk_size: int = 256,
) -> dict[str, list[str]]:
    """Execute every job in the plan. Returns ``{"done": [...], "skipped": [...]}`` job labels.

    - Models run in config order (Qwen and Gemma first). One model per process is the
      safest way to get all GPU memory back between models.
    - A job whose task has no ``data/processed/<task>.jsonl`` yet is skipped with a note,
      so the pilot can run before every dataset exists. Re-running later fills the gaps.
    - Nothing is regenerated: complete jobs cost nothing, and no engine is loaded for a
      model whose jobs are all complete.
    """
    if engine_factory is None:
        from brace.generation.engine import load_engine

        engine_factory = load_engine
    templates = templates if templates is not None else load_prompt_templates()
    jobs = plan_jobs(experiment)
    wanted = [m for m in experiment["models"] if models is None or m in models]
    report: dict[str, list[str]] = {"done": [], "skipped": []}

    for model in wanted:
        work: list[tuple[Job, list[Item], Path]] = []
        for job in (j for j in jobs if j.model == model):
            label = f"{job.model}/{job.task}/{job.condition}"
            if not (processed_dir / f"{job.task}.jsonl").exists():
                report["skipped"].append(f"{label} (no data/processed/{job.task}.jsonl yet)")
                continue
            path = output_path(out_root, experiment["name"], job)
            repair_tail(path)
            if path.exists() and len(read_jsonl(path)) >= job.n_generations:
                report["done"].append(f"{label} (already complete)")
                continue
            try:
                items = select_items(job, experiment, processed_dir)
            except FileNotFoundError as exc:  # e.g. neutral_key_subset.json before Last Letter
                report["skipped"].append(f"{label} (missing {Path(exc.filename).name})")
                continue
            work.append((job, items, path))
        if not work:
            continue

        engine = engine_factory(load_model_config(model), experiment)
        engine_info = engine.info() if hasattr(engine, "info") else {}
        env = environment_info()
        try:
            for job, items, path in work:
                started = _now()
                print(f"[{model}] {job.task}/{job.condition}: {job.n_generations} generations",
                      flush=True)
                stats = run_job(engine, job, items, experiment, templates, path, chunk_size)
                _write_meta(path, job, experiment, templates, engine_info, env, started, stats)
                report["done"].append(f"{job.model}/{job.task}/{job.condition}")
        finally:
            if hasattr(engine, "close"):
                engine.close()

    for line in report["skipped"]:
        print(f"skipped: {line}")
    return report
