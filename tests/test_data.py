"""Freeze guard: the committed files in data/processed/ must match what the code derives.

If one of these fails after you changed a seed, a config or a builder, you are about to
change frozen data. See the freezing rule in data/README.md.
"""

from __future__ import annotations

from brace.config import DATA_DIR, load_task_config
from brace.data import load_items
from brace.data.tasks import build_subsets, load_subset_ids

PROCESSED = DATA_DIR / "processed"


def test_gsm8k_items_are_complete_and_clean():
    items = load_items("gsm8k")
    assert len(items) == load_task_config("gsm8k")["n_items"]
    assert [i.id for i in items] == [f"gsm8k-{k:04d}" for k in range(len(items))]
    assert all(i.gold.lstrip("-").isdigit() for i in items)


def test_committed_subsets_match_the_code():
    derived = build_subsets(PROCESSED)
    assert {"gsm8k_500.json", "gsm8k_topup.json"} <= set(derived)
    for name, ids in derived.items():
        assert (PROCESSED / name).exists(), f"{name} not committed; run scripts/prepare_data.py"
        assert load_subset_ids(name) == ids, f"{name} differs from what the code derives"


def test_first_wave_and_topup_partition_gsm8k():
    first = set(load_subset_ids("gsm8k_500.json"))
    topup = set(load_subset_ids("gsm8k_topup.json"))
    assert len(first) == 500
    assert not first & topup
    assert first | topup == {i.id for i in load_items("gsm8k")}
