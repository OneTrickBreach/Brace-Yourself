"""Run an experiment's generations (Linux / WSL2 + vLLM).

    python scripts/run_generation.py --experiment pilot --dry-run   # print the plan (no GPU needed)
    python scripts/run_generation.py --experiment pilot --model qwen3-4b
    python scripts/run_generation.py --experiment main --model qwen3-4b   # one model per process

Re-running the same command resumes: finished generations are never redone.
HF_TOKEN (for the gated Gemma and Llama models) is read from .env.
"""

from __future__ import annotations

import argparse
from collections import Counter

from dotenv import load_dotenv

from brace.config import PROJECT_ROOT, load_experiment
from brace.generation.runner import plan_jobs, run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--experiment", default="pilot",
                        help="name in configs/experiments/ or a path")
    parser.add_argument("--model", action="append", help="restrict to these model(s)")
    parser.add_argument("--dry-run", action="store_true", help="print the job plan and exit")
    parser.add_argument("--chunk-size", type=int, default=256,
                        help="prompts per engine call; results are saved after each chunk")
    args = parser.parse_args()

    experiment = load_experiment(args.experiment)
    if args.model:
        unknown = set(args.model) - set(experiment["models"])
        if unknown:
            raise SystemExit(f"not in this experiment's models: {sorted(unknown)}")
        experiment["models"] = [m for m in experiment["models"] if m in args.model]

    if args.dry_run:
        jobs = plan_jobs(experiment)
        per_model = Counter()
        for job in jobs:
            per_model[job.model] += job.n_generations
            print(f"{job.model:12} {job.task:22} {job.condition:20} "
                  f"items={job.n_items:5} passes={job.passes} gens={job.n_generations:6} "
                  f"[{job.subset}]")
        print()
        for model, n in per_model.items():
            print(f"{model:12} {n:7,} generations")
        print(f"{'TOTAL':12} {sum(per_model.values()):7,} generations")
        return

    load_dotenv(PROJECT_ROOT / ".env")
    report = run_experiment(experiment, models=args.model, chunk_size=args.chunk_size)
    print(f"\ndone: {len(report['done'])} jobs, skipped: {len(report['skipped'])} jobs")


if __name__ == "__main__":
    main()
