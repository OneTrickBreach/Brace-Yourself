"""The run plan must reproduce the PLAN.md budget (500-first GSM8K, then an optional top-up)."""

from __future__ import annotations

from collections import Counter

from brace.config import load_experiment
from brace.generation.runner import plan_jobs


def _per_model(name: str) -> Counter:
    totals: Counter = Counter()
    for job in plan_jobs(load_experiment(name)):
        totals[job.model] += job.n_generations
    return totals


def test_main_plan_matches_budget():
    # 9 per item × (500 GSM8K + 500 Last Letter + 248 Sports) + neutral-key 2 × 500 = 12,232
    totals = _per_model("main")
    assert set(totals.values()) == {12_232}
    assert len(totals) == 4


def test_main_runs_gsm8k_on_first_wave_only():
    jobs = [j for j in plan_jobs(load_experiment("main"))
            if j.task == "gsm8k" and j.subset != "neutral_key"]
    assert {(j.subset, j.n_items) for j in jobs} == {("gsm8k_500", 500)}


def test_topup_completes_the_full_design():
    # main + topup = the full 1,319-item GSM8K design: 9 × 2,067 + 1,000 = 19,603 per model
    topup = _per_model("topup")
    assert set(topup.values()) == {7_371}
    main = _per_model("main")
    assert {main[m] + topup[m] for m in main} == {19_603}


def test_main_neutral_subset_is_300_gsm8k_200_last_letter():
    jobs = [j for j in plan_jobs(load_experiment("main")) if j.subset == "neutral_key"]
    per_task = {(j.task, j.n_items) for j in jobs}
    assert per_task == {("gsm8k", 300), ("last_letter", 200)}


def test_pilot_is_within_100_to_200_generations_per_model():
    assert all(100 <= n <= 200 for n in _per_model("pilot").values())
