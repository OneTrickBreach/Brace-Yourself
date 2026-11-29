"""Throughput, key-order and whitespace check for the Dec 1 gate (PLAN.md). WSL2 + vLLM.

    python scripts/benchmark.py --model qwen3-4b                     # needs prompts.py
    python scripts/benchmark.py --model qwen3-4b --placeholder-prompts   # before prompts exist
    python scripts/benchmark.py --model qwen3-4b --whitespace compact    # any | compact | <N>
    python scripts/benchmark.py --whitespace-table                   # compare the settings
    python scripts/benchmark.py --summary                            # gate verdict

Runs N GSM8K *train* items (never test items) through free_ra, enforced_ra and enforced_ar,
one batch each. Reports:
- throughput (generations/s, output tokens/s) and a projection for `main` and `topup`
- pilot check 1 (M1 §3): do enforced outputs emit keys in the schema's declared order?
  (schema-valid and order rates are over outputs that were not truncated)
- truncation at the token cap, and runaway whitespace: the longest whitespace run anywhere
  in an output (a run over 50 characters counts as runaway)
- malformed outputs: truncated, schema-invalid, or an answer field that is not a plain number
  (valid JSON can still be junk, e.g. ``{"answer": "fmt", ...}``: grammar and model disagree)
- canned answers: the share of clean answers that are the single most common value (a model
  that writes "374" for every question is numeric, so not malformed, but not answering)
- accuracy on these *train* items: a sanity check, never a reason to pick a setting

Whitespace setting for enforced JSON (``--whitespace``): ``any`` = vLLM default (free
whitespace between tokens), ``compact`` = none, ``<N>`` = each run capped at N characters.
Default: the configured setting, which is the same for every model (PLAN.md): ``ws8``.

Results: results/benchmarks/<model>-<setting>.json (committed: they back the decisions).
Per-item outputs: results/benchmarks/outputs/ (gitignored; for inspection).
--placeholder-prompts uses a minimal built-in prompt: numbers are approximate and never
results. GSM8K has the longest outputs of the three tasks, so projections are conservative.
"""

from __future__ import annotations

import argparse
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
from brace.data.tasks import Item, draw_subset, gsm8k_gold
from brace.generation.engine import effective_structured, whitespace_variant
from brace.generation.runner import plan_jobs
from brace.scoring.validity import check_json_output
from brace.utils.io import write_json, write_jsonl

BENCH_DIR = RESULTS_DIR / "benchmarks"
CONDITIONS = {"free_ra": None, "enforced_ra": "reasoning_answer",
              "enforced_ar": "answer_reasoning"}
GATE_DATE = date(2026, 12, 8)
RUNAWAY_WS = 50  # a whitespace run longer than this is runaway, not formatting
NUMBER = re.compile(r"^\s*\$?\s*(-?[\d,]*\.?\d+)\s*$")
FREE_ANSWER = re.compile(r"Answer:\s*\$?\s*(-?[\d,]*\.?\d+)")


def answer_value(output: str, json_output: bool) -> str | None:
    """The GSM8K answer as a plain number string, or None if the output has no clean one.

    JSON: the ``answer`` field, either a JSON number or a string holding only a number
    ($ and thousands commas allowed). Free text: the number after the last ``Answer:``.
    A benchmark sanity check only; the experiment's extractor is lane C's.
    """
    if not json_output:
        hits = FREE_ANSWER.findall(output)
        return hits[-1].replace(",", "") if hits else None
    try:
        obj = json.loads(output)
    except json.JSONDecodeError:
        return None
    value = obj.get("answer") if isinstance(obj, dict) else None
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    match = NUMBER.match(str(value))
    return match.group(1).replace(",", "") if match else None


def top_answer_share(values: list[str | None]) -> float:
    """Share of clean answers that are the single most common value. GSM8K answers vary by
    item, so a high share means canned answers (e.g. "374" for every question): numeric,
    hence not malformed, but not answers either."""
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return 0.0
    return round(max(clean.count(x) for x in set(clean)) / len(clean), 3)


def same_number(value: str | None, gold: str) -> bool:
    try:
        return value is not None and abs(float(value) - float(gold)) < 1e-6
    except ValueError:
        return False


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


def benchmark(model: str, n: int, placeholder: bool, whitespace: dict | None) -> dict:
    from brace.generation.engine import VLLMEngine

    exp = load_experiment("main")
    model_cfg = load_model_config(model)
    structured = {**effective_structured(model_cfg, exp), **(whitespace or {})}
    variant = whitespace_variant(structured)
    items = gsm8k_train_items(n)
    templates = load_prompt_templates()
    engine = VLLMEngine(model_cfg, structured=structured, seed=exp["decoding"]["seed"])
    report: dict = {"model": model, "whitespace": variant, "n_items": n,
                    "placeholder_prompts": placeholder,
                    "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "decoding": exp["decoding"], "engine": engine.info(), "conditions": {}}
    outputs: list[dict] = []
    try:
        for cond, schema_name in CONDITIONS.items():
            schema = load_schema(schema_name, "gsm8k") if schema_name else None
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
                      else answer_value(r.output, schema is not None) for r in results]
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
                same_number(v, it.gold) for v, it in zip(values, items, strict=True))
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
            print(f"{model} {variant:8} {cond:12} {json.dumps(shown)}", flush=True)
    finally:
        engine.close()

    s_per_gen = sum(1 / r["gens_per_s"] for r in report["conditions"].values()) / len(CONDITIONS)
    report["seconds_per_generation"] = round(s_per_gen, 4)
    report["projection_hours"] = {name: round(_gens_per_model(name) * s_per_gen / 3600, 2)
                                  for name in ("main", "topup")}
    report["structured_outputs"] = structured
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    write_json(BENCH_DIR / f"{model}-{variant}.json", report)
    write_jsonl(BENCH_DIR / "outputs" / f"{model}-{variant}.jsonl", outputs)
    hours = report["projection_hours"]
    print(f"\n{model} [{variant}]: {s_per_gen:.3f} s/generation → main ≈ {hours['main']} h, "
          f"topup ≈ {hours['topup']} h")
    return report


def _gens_per_model(experiment: str) -> int:
    exp = load_experiment(experiment)
    jobs = plan_jobs(exp)
    return sum(j.n_generations for j in jobs) // len(exp["models"])


def _configured_variant(model: str) -> str:
    return whitespace_variant(effective_structured(load_model_config(model),
                                                   load_experiment("main")))


def whitespace_table() -> None:
    """Every measured whitespace setting per model, enforced R→A / A→R side by side.

    The configured setting is the same for all models (PLAN.md). This table is the evidence,
    and the whitespace-sensitivity result for the paper. Columns: malformed rate, longest
    whitespace run, canned-answer share, and train accuracy (free R→A shown for reference).
    """
    enforced = ("enforced_ra", "enforced_ar")
    for m in load_experiment("main")["models"]:
        runs = {r["whitespace"]: r for r in (json.loads(p.read_text(encoding="utf-8"))
                                             for p in sorted(BENCH_DIR.glob(f"{m}-*.json")))}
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
            prompts_used = "placeholder" if r["placeholder_prompts"] else "real"
            print(f"{m:12} {v:8} malformed {bad[0]:6.1%} {bad[1]:6.1%} | max ws {ws[0]:4} "
                  f"{ws[1]:4} | top answer {top[0]:6.1%} {top[1]:6.1%} | train acc "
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
    parser.add_argument("--n", type=int, default=128, help="GSM8K train items per condition")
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
        whitespace_table()
        return
    if args.summary:
        summary(args.hours_per_day, args.start)
        return
    if not args.model:
        parser.error("--model is required unless --summary or --whitespace-table")
    load_dotenv(PROJECT_ROOT / ".env")
    benchmark(args.model, args.n, args.placeholder_prompts, args.whitespace)


if __name__ == "__main__":
    main()
