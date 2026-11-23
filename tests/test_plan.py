"""The run plan must reproduce the M1 feasibility-gate arithmetic."""

from __future__ import annotations

from collections import Counter

from brace.config import load_experiment
from brace.generation.runner import plan_jobs


def _per_model(name: str) -> Counter:
    totals: Counter = Counter()
    for job in plan_jobs(load_experiment(name)):
        totals[job.model] += job.n_generations
    return totals


def test_main_plan_matches_feasibility_gate():
    # 6 core × 2,119 + answer-only 2,119 + two-pass 2 × 2,119 + neutral-key 2 × 500 = 20,071
    totals = _per_model("main")
    assert set(totals.values()) == {20_071}
    assert len(totals) == 4


def test_main_neutral_subset_is_300_gsm8k_200_last_letter():
    jobs = [j for j in plan_jobs(load_experiment("main")) if j.subset == "neutral_key"]
    per_task = {(j.task, j.n_items) for j in jobs}
    assert per_task == {("gsm8k", 300), ("last_letter", 200)}


def test_pilot_is_within_100_to_200_generations_per_model():
    assert all(100 <= n <= 200 for n in _per_model("pilot").values())
