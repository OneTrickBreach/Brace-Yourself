"""Throughput, key-order and whitespace check for the Dec 1 gate (PLAN.md). WSL2 + vLLM.

    python scripts/benchmark.py --model qwen3-4b                     # GSM8K
    python scripts/benchmark.py --model qwen3-4b --whitespace compact    # any | compact | <N>
    python scripts/benchmark.py --model qwen3-4b --task sports_understanding
    python scripts/benchmark.py --whitespace-table [--task ...]      # compare the settings
    python scripts/benchmark.py --summary                            # gate verdict (GSM8K)

Runs N *non-test* items through free_ra, enforced_ra and enforced_ar, one batch each:
- GSM8K: the train split.
- Sports: the full BIG-bench task minus every BBH sentence (configs/tasks, ``dev_source``).
  BBH has no train split. Answers are string-only there, unlike GSM8K.
Reports:
- throughput (generations/s, output tokens/s); for GSM8K a projection for `main` and `topup`
- pilot check 1 (M1 §3): do enforced outputs emit keys in the schema's declared order?
  (schema-valid and order rates are over outputs that were not truncated)
- truncation at the token cap, and runaway whitespace: the longest whitespace run anywhere
  in an output (a run over 50 characters counts as runaway)
- malformed outputs: truncated, schema-invalid, or an answer field that is not a plain number
  (GSM8K) or yes/no (Sports). Valid JSON can still be junk, e.g. ``{"answer": "fmt", ...}``,
  when grammar and model disagree.
- canned answers: the share of clean answers that are the single most common value (a model
  that writes "374" for every question is numeric, so not malformed, but not answering).
  For Sports' yes/no, compare it with ``gold_majority_share``.
- accuracy on these non-test items (``train_accuracy``): a sanity check, never a reason to
  pick a setting

Whitespace setting for enforced JSON (``--whitespace``): ``any`` = vLLM default (free
whitespace between tokens), ``compact`` = none, ``<N>`` = each run capped at N characters.
Default: the configured setting, which is the same for every model (PLAN.md): ``ws8``.

Results: results/benchmarks/<model>-<setting>.json for GSM8K, and
results/benchmarks/<task>/<model>-<setting>.json for other tasks (committed: they back the
decisions). Per-item outputs: results/benchmarks/outputs/ (gitignored; for inspection).
--placeholder-prompts (GSM8K only) uses a minimal built-in prompt: numbers are approximate
and never results. GSM8K has the longest outputs of the three tasks, so projections from it
are conservative.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from datetime import date, datetime, timedelta, timezone

from dotenv import load_dotenv

from brace import prompts
from brace.config import (
    PROJECT_ROOT,
    RESULTS_DIR,
    load_experiment,
    load_model_config,
    load_prompt_templates,
    load_schema,
    load_task_config,
)
from brace.data.tasks import Item, draw_subset, gsm8k_gold, load_items
from brace.generation.engine import effective_structured, whitespace_variant
from brace.generation.runner import plan_jobs
from brace.scoring.validity import check_json_output
from brace.utils.io import write_json, write_jsonl

BENCH_DIR = RESULTS_DIR / "benchmarks"
TASKS = ("gsm8k", "sports_understanding")
CONDITIONS = {"free_ra": None, "enforced_ra": "reasoning_answer",
              "enforced_ar": "answer_reasoning"}
GATE_DATE = date(2026, 12, 8)
RUNAWAY_WS = 50  # a whitespace run longer than this is runaway, not formatting
NUMBER = re.compile(r"^\s*\$?\s*(-?[\d,]*\.?\d+)\s*$")
LABEL = re.compile(r"^\s*(yes|no)\s*\.?\s*$", re.IGNORECASE)
# free text: the value after the last "Answer:" (also "**Answer:** ...")
FREE_ANSWER = re.compile(r"Answer:\s*\**\s*\$?\s*(-?[\d,]*\.?\d+)")
FREE_LABEL = re.compile(r"Answer:\s*\**\s*(yes|no)\b", re.IGNORECASE)


def answer_value(output: str, json_output: bool, task: str = "gsm8k") -> str | None:
    """The clean answer, or None if the output has none.

    GSM8K: a plain number string. JSON: the ``answer`` field, a JSON number or a string
    holding only a number ($ and thousands commas allowed). Free text: the number after the
    last ``Answer:``.
    Sports: "yes" or "no". JSON: the ``answer`` string, exactly yes/no (any case, optional
    full stop). Free text: yes/no right after the last ``Answer:``.
    A benchmark sanity check only; the experiment's extractor is lane C's.
    """
    if task == "sports_understanding":
        if not json_output:
            hits = FREE_LABEL.findall(output)
            return hits[-1].lower() if hits else None
        value = _json_answer(output)
        match = LABEL.match(value) if isinstance(value, str) else None
        return match.group(1).lower() if match else None
    if not json_output:
        hits = FREE_ANSWER.findall(output)
        return hits[-1].replace(",", "") if hits else None
    value = _json_answer(output)
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    match = NUMBER.match(str(value))
    return match.group(1).replace(",", "") if match else None


def _json_answer(output: str):
    try:
        obj = json.loads(output)
    except json.JSONDecodeError:
        return None
    return obj.get("answer") if isinstance(obj, dict) else None


def top_answer_share(values: list[str | None]) -> float:
    """Share of clean answers that are the single most common value. GSM8K answers vary by
    item, so a high share means canned answers (e.g. "374" for every question): numeric,
    hence not malformed, but not answers either. Numbers compare by value ("18" = "18.0")."""
    clean = [_as_number(v) for v in values if v is not None]
    if not clean:
        return 0.0
    return round(max(clean.count(x) for x in set(clean)) / len(clean), 3)


def _as_number(value: str) -> float | str:
    try:
        return float(value)
    except ValueError:
        return value


def same_number(value: str | None, gold: str) -> bool:
    try:
        return value is not None and abs(float(value) - float(gold)) < 1e-6
    except ValueError:
        return False


def is_correct(value: str | None, gold: str, task: str) -> bool:
    return same_number(value, gold) if task == "gsm8k" else value == gold


def gsm8k_train_items(n: int, seed: int = 6180) -> list[Item]:
    import pandas as pd

    local = PROJECT_ROOT / "data/raw/gsm8k/main/train-00000-of-00001.parquet"
    if local.exists():
        rows = pd.read_parquet(local).to_dict("records")
    else:
        from datasets import load_dataset

        src = load_task_config("gsm8k")["source"]
        rows = list(load_dataset(src["hf_id"], src["config"], split="train",
                                 revision=src.get("revision")))
    items = [Item(f"gsm8k-train-{i:04d}", "gsm8k", r["question"], gsm8k_gold(r["answer"]))
             for i, r in enumerate(rows)]
    keep = set(draw_subset([i.id for i in items], n, seed))
    return [i for i in items if i.id in keep]


def sentence_key(text: str) -> str:
    """A Sports sentence, normalised for matching: BBH wraps it as ``Is the following
    sentence plausible? "<sentence>."``; BIG-bench gives it bare, without the full stop."""
    quoted = re.search(r'"(.*)"', text)
    sentence = quoted.group(1) if quoted else text
    return re.sub(r"\s+", " ", sentence).strip().rstrip(".").strip().lower()


def sports_dev_items(n: int | None, seed: int = 6180) -> list[Item]:
    """Sports items that are not test items: the full BIG-bench task minus every sentence in
    BBH (our 248 test items), deduplicated, in the BBH question format. ``n=None`` = all."""
    src = load_task_config("sports_understanding")["dev_source"]
    path = PROJECT_ROOT / src["local_file"]
    if not path.exists():
        import urllib.request

        repo = src["repo"].removeprefix("https://github.com/")
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(
            f"https://raw.githubusercontent.com/{repo}/{src['commit']}/{src['path']}", path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != src["sha256"]:
        raise SystemExit(f"{path}: sha256 differs from configs/tasks/sports_understanding.yaml")
    exclude = {sentence_key(i.question) for i in load_items("sports_understanding")}
    items: list[Item] = []
    for example in json.loads(path.read_text(encoding="utf-8"))["examples"]:
        key = sentence_key(example["input"])
        if key in exclude:
            continue
        exclude.add(key)
        sentence = example["input"].strip().rstrip(".")
        gold = "yes" if example["target_scores"]["plausible"] == 1 else "no"
        items.append(Item(f"sports_understanding-dev-{len(items):04d}", "sports_understanding",
                          f'Is the following sentence plausible? "{sentence}."', gold))
    if n is None:
        return items
    keep = set(draw_subset([i.id for i in items], n, seed))
    return [i for i in items if i.id in keep]


def benchmark_items(task: str, n: int) -> list[Item]:
    return gsm8k_train_items(n) if task == "gsm8k" else sports_dev_items(n)


def task_dir(task: str):
    """Where a task's benchmark files live: GSM8K at the top level (the gate uses it)."""
    return BENCH_DIR if task == "gsm8k" else BENCH_DIR / task


def placeholder_messages(item: Item, condition: str) -> list[dict[str, str]]:
    """Benchmark-only prompt. Never used for experiment results."""
    if condition == "free_ra":
        fmt = ("Write your step-by-step reasoning after 'Reasoning:', then the final number "
               "after 'Answer:'.")
    else:
        keys = ("reasoning", "answer") if condition.endswith("_ra") else ("answer", "reasoning")
        fmt = (f"Respond with only a JSON object with the keys {keys[0]!r} then {keys[1]!r}. "
               "'reasoning' holds your step-by-step reasoning and 'answer' the final number.")
    return [{"role": "user", "content": f"{item.question}\n\n{fmt}"}]


def longest_ws_run(text: str) -> int:
    """Longest run of whitespace anywhere in ``text`` (inside JSON strings too)."""
    return max((len(r) for r in re.findall(r"\s+", text)), default=0)


def parse_whitespace(value: str | None) -> dict | None:
    """``--whitespace`` value → structured-output override (None = the model's config)."""
    if value is None:
        return None
    if value == "any":
        return {"disable_any_whitespace": False, "max_whitespace": None}
    if value == "compact":
        return {"disable_any_whitespace": True, "max_whitespace": None}
    if value.isdigit() and int(value) > 0:
        return {"disable_any_whitespace": False, "max_whitespace": int(value)}
    raise argparse.ArgumentTypeError(f"--whitespace must be any, compact or N>0, not {value!r}")


def benchmark(model: str, n: int, placeholder: bool, whitespace: dict | None,
              task: str = "gsm8k") -> dict:
    from brace.generation.engine import VLLMEngine

    exp = load_experiment("main")
    model_cfg = load_model_config(model)
    structured = {**effective_structured(model_cfg, exp), **(whitespace or {})}
    variant = whitespace_variant(structured)
    items = benchmark_items(task, n)
    templates = load_prompt_templates()
    engine = VLLMEngine(model_cfg, structured=structured, seed=exp["decoding"]["seed"])
    golds = [i.gold for i in items]
    report: dict = {"model": model, "task": task, "whitespace": variant, "n_items": n,
                    "placeholder_prompts": placeholder,
                    "prompt_version": templates.get("version"),
                    "gold_majority_share": round(max(map(golds.count, set(golds)))
                                                 / len(golds), 3),
                    "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "decoding": exp["decoding"], "engine": engine.info(), "conditions": {}}
    outputs: list[dict] = []
    try:
        for cond, schema_name in CONDITIONS.items():
            schema = load_schema(schema_name, task) if schema_name else None
            msgs = [placeholder_messages(i, cond) if placeholder
                    else prompts.render_messages(i, cond, templates) for i in items]
            start = time.perf_counter()
            results = engine.generate(msgs, exp["decoding"], schema)
            wall = time.perf_counter() - start
            ws = [longest_ws_run(r.output) for r in results]
            runaway = [r for r, w in zip(results, ws, strict=True) if w > RUNAWAY_WS]
            row = {
                "wall_s": round(wall, 2),
                "gens_per_s": round(len(results) / wall, 3),
                "output_tokens_per_s": round(sum(r.n_output_tokens for r in results) / wall, 1),
                "mean_output_tokens": round(sum(r.n_output_tokens for r in results)
                                            / len(results), 1),
                "truncated_rate": round(sum(r.finish_reason == "length" for r in results)
                                        / len(results), 3),
                "max_ws_run": max(ws),
                "ws_runaway_rate": round(len(runaway) / len(results), 3),
                "ws_runaway_truncated": sum(r.finish_reason == "length" for r in runaway),
            }
            values = [None if r.finish_reason == "length"
                      else answer_value(r.output, schema is not None, task) for r in results]
            ok = [v is not None for v in values]
            if schema is not None:
                full = [check_json_output(r.output, schema) for r in results]
                checks = [c for c, r in zip(full, results, strict=True)
                          if r.finish_reason != "length"]
                row["schema_valid_rate"] = round(sum(c.schema_valid for c in checks)
                                                 / max(len(checks), 1), 3)
                row["order_compliant_rate"] = round(sum(c.order_compliant for c in checks)
                                                    / max(len(checks), 1), 3)
                ok = [o and c.schema_valid for o, c in zip(ok, full, strict=True)]
            row["malformed_rate"] = round(1 - sum(ok) / len(results), 3)
            row["train_accuracy"] = round(sum(
                is_correct(v, it.gold, task) for v, it in zip(values, items, strict=True))
                / len(results), 3)
            row["top_answer_share"] = top_answer_share(values)
            if schema is not None:
                row["example"] = results[0].output[:300]
                bad = [r.output for r, o in zip(results, ok, strict=True)
                       if not o and r.finish_reason != "length"]
                row["malformed_example"] = bad[0][:300] if bad else None
            outputs += [{"item_id": it.id, "condition": cond, "gold": it.gold, "answer": v,
                         "finish_reason": r.finish_reason, "n_output_tokens": r.n_output_tokens,
                         "output": r.output}
                        for it, r, v in zip(items, results, values, strict=True)]
            report["conditions"][cond] = row
            shown = {k: v for k, v in row.items() if not k.endswith("example")}
            print(f"{model} {task} {variant:8} {cond:12} {json.dumps(shown)}", flush=True)
    finally:
        engine.close()

    s_per_gen = sum(1 / r["gens_per_s"] for r in report["conditions"].values()) / len(CONDITIONS)
    report["seconds_per_generation"] = round(s_per_gen, 4)
    if task == "gsm8k":  # the gate projects from GSM8K, the task with the longest outputs
        report["projection_hours"] = {name: round(_gens_per_model(name) * s_per_gen / 3600, 2)
                                      for name in ("main", "topup")}
    report["structured_outputs"] = structured
    task_dir(task).mkdir(parents=True, exist_ok=True)
    write_json(task_dir(task) / f"{model}-{variant}.json", report)
    prefix = "" if task == "gsm8k" else f"{task}-"
    write_jsonl(BENCH_DIR / "outputs" / f"{prefix}{model}-{variant}.jsonl", outputs)
    line = f"\n{model} {task} [{variant}]: {s_per_gen:.3f} s/generation"
    if hours := report.get("projection_hours"):
        line += f" → main ≈ {hours['main']} h, topup ≈ {hours['topup']} h"
    print(line)
    return report


def _gens_per_model(experiment: str) -> int:
    exp = load_experiment(experiment)
    jobs = plan_jobs(exp)
    return sum(j.n_generations for j in jobs) // len(exp["models"])


def _configured_variant(model: str) -> str:
    return whitespace_variant(effective_structured(load_model_config(model),
                                                   load_experiment("main")))


def whitespace_table(task: str = "gsm8k") -> None:
    """Every measured whitespace setting per model, enforced R→A / A→R side by side.

    The configured setting is the same for all models (PLAN.md). This table is the evidence,
    and the whitespace-sensitivity result for the paper. Columns: malformed rate, longest
    whitespace run, canned-answer share (for yes/no, compare with the gold majority share),
    and accuracy on the non-test items (free R→A shown for reference).
    """
    enforced = ("enforced_ra", "enforced_ar")
    print(f"[{task}]")
    for m in load_experiment("main")["models"]:
        runs = {r["whitespace"]: r for r in (json.loads(p.read_text(encoding="utf-8"))
                                             for p in sorted(task_dir(task).glob(f"{m}-*.json")))}
        if not runs:
            print(f"{m:12} not measured")
            continue
        if any("top_answer_share" not in r["conditions"]["enforced_ra"] for r in runs.values()):
            print(f"{m:12} has runs from an older benchmark version: re-run them\n")
            continue
        for v, r in runs.items():
            c = r["conditions"]
            bad, ws, top, acc = ([c[k][f] for k in enforced] for f in (
                "malformed_rate", "max_ws_run", "top_answer_share", "train_accuracy"))
            prompts_used = ("placeholder" if r["placeholder_prompts"]
                            else f"real v{r.get('prompt_version', 0)}")
            gold = f" (gold {r['gold_majority_share']:.1%})" if task != "gsm8k" else ""
            print(f"{m:12} {v:8} malformed {bad[0]:6.1%} {bad[1]:6.1%} | max ws {ws[0]:4} "
                  f"{ws[1]:4} | top answer {top[0]:6.1%} {top[1]:6.1%}{gold} | acc "
                  f"{acc[0]:6.1%} {acc[1]:6.1%} (free {c['free_ra']['train_accuracy']:.1%}) "
                  f"[{prompts_used} prompts]")
        print(f"{m:12} configured: {_configured_variant(m)!r}\n")


def summary(hours_per_day: float, start: date) -> None:
    """Gate verdict across models, using each model's configured whitespace setting.
    Unmeasured models assume 2x the slowest measured rate."""
    models = load_experiment("main")["models"]
    measured = {}
    for m in models:
        path = BENCH_DIR / f"{m}-{_configured_variant(m)}.json"
        if path.exists():
            measured[m] = json.loads(path.read_text(encoding="utf-8"))
    if not measured:
        raise SystemExit("no benchmarks for the configured settings yet: run --model <name>")
    slowest = max(r["seconds_per_generation"] for r in measured.values())
    totals = {"main": 0.0, "topup": 0.0}
    for m in models:
        r = measured.get(m)
        spg = r["seconds_per_generation"] if r else 2 * slowest
        flag = "" if r else "  (not measured: assumes 2x the slowest measured rate)"
        if r and r.get("placeholder_prompts"):
            flag = "  (placeholder prompts: approximate)"
        for name in totals:
            totals[name] += _gens_per_model(name) * spg / 3600
        print(f"{m:12} {spg:.3f} s/gen [{_configured_variant(m)}]{flag}")
    for label, hours in (("main", totals["main"]),
                         ("main + topup", totals["main"] + totals["topup"])):
        finish = start + timedelta(days=hours / hours_per_day)
        verdict = "fits" if finish <= GATE_DATE else "does NOT fit"
        print(f"{label:13} ≈ {hours:6.1f} GPU-hours → done ~{finish} at {hours_per_day:g} h/day "
              f"→ {verdict} the Dec 8 gate")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # → and ≈ on Windows consoles and pipes
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", help="model name in configs/models/")
    parser.add_argument("--task", choices=TASKS, default="gsm8k",
                        help="which non-test items to run (default: gsm8k)")
    parser.add_argument("--n", type=int, default=128, help="non-test items per condition")
    parser.add_argument("--placeholder-prompts", action="store_true")
    parser.add_argument("--whitespace", type=parse_whitespace, default=None,
                        help="any | compact | N (cap per whitespace run); default: configured")
    parser.add_argument("--whitespace-table", action="store_true",
                        help="compare the saved whitespace settings per model")
    parser.add_argument("--summary", action="store_true", help="gate verdict from saved runs")
    parser.add_argument("--hours-per-day", type=float, default=16.0,
                        help="GPU hours available per day, for --summary")
    parser.add_argument("--start", type=date.fromisoformat, default=date.today(),
                        help="first day of main runs, for --summary (YYYY-MM-DD)")
    args = parser.parse_args()
    if args.whitespace_table:
        whitespace_table(args.task)
        return
    if args.summary:
        summary(args.hours_per_day, args.start)
        return
    if not args.model:
        parser.error("--model is required unless --summary or --whitespace-table")
    if args.placeholder_prompts and args.task != "gsm8k":
        parser.error("--placeholder-prompts is GSM8K only")
    load_dotenv(PROJECT_ROOT / ".env")
    benchmark(args.model, args.n, args.placeholder_prompts, args.whitespace, args.task)


if __name__ == "__main__":
    main()
