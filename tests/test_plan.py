"""The run plan must reproduce the PLAN.md budget (500-first GSM8K, then an optional top-up)."""

from __future__ import annotations

from collections import Counter

import pytest

from brace.config import load_experiment, load_model_config
from brace.generation.runner import plan_jobs, select_items

ROBUST_LOCAL = ["robust_long", "robust_seed1", "robust_seed2", "robust_seed3"]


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


@pytest.mark.parametrize("name", ROBUST_LOCAL)
def test_robustness_plan_is_300_gsm8k_items_core_only(name):
    # 6 core conditions × 300 items = 1,800 per model, all 4 models
    jobs = plan_jobs(load_experiment(name))
    assert {(j.task, j.subset, j.n_items, j.passes) for j in jobs} == {
        ("gsm8k", "neutral_key_subset", 300, 1)
    }
    assert {j.condition for j in jobs} == {
        f"{c}_{o}" for c in ("free", "prompted", "enforced") for o in ("ra", "ar")
    }
    totals = _per_model(name)
    assert set(totals.values()) == {1_800} and len(totals) == 4


def test_robustness_items_are_the_neutral_key_gsm8k_items():
    """Every robustness check reuses the 300 GSM8K neutral-key items (PLAN.md)."""
    robust = load_experiment("robust_long")
    job = next(j for j in plan_jobs(robust) if j.condition == "free_ra")
    main = load_experiment("main")
    nk_job = next(j for j in plan_jobs(main) if j.task == "gsm8k" and j.subset == "neutral_key")
    ids = [i.id for i in select_items(job, robust)]
    assert ids == [i.id for i in select_items(nk_job, main)]
    assert len(ids) == len(set(ids)) == 300


def test_seed_checks_differ_only_in_seed():
    configs = [load_experiment(f"robust_seed{s}") for s in (1, 2, 3)]

    def shared(cfg):
        return {k: v for k, v in cfg.items() if k not in ("name", "output_dir", "decoding")}

    assert shared(configs[0]) == shared(configs[1]) == shared(configs[2])
    assert [c["decoding"]["seed"] for c in configs] == [1, 2, 3]
    assert {(c["decoding"]["temperature"], c["decoding"]["max_tokens"]) for c in configs} == {
        (0.7, 1024)
    }
    assert len({c["output_dir"] for c in configs}) == 3


def test_long_budget_only_changes_max_tokens():
    long, main = load_experiment("robust_long"), load_experiment("main")
    assert long["decoding"] == {**main["decoding"], "max_tokens": 2048}
    assert long["structured_outputs"] == main["structured_outputs"]


def test_llama_fp16_reference_matches_the_pinned_base_model():
    assert _per_model("robust_llama_fp16") == {"llama31-8b-fp16": 1_800}
    fp16 = load_model_config("llama31-8b-fp16")
    ref = load_model_config("llama31-8b")["fp16_reference"]
    assert (fp16["hf_id"], fp16["revision"], fp16["dtype"]) == (
        ref["hf_id"], ref["revision"], ref["dtype"]
    )
    assert fp16["quantization"] is None


def test_pilot_is_within_100_to_200_generations_per_model():
    assert all(100 <= n <= 200 for n in _per_model("pilot").values())
