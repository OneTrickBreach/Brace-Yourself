"""Consistency checks for configs/ and prompts/. Run after editing any config."""

from __future__ import annotations

import pytest
from jsonschema import Draft202012Validator

from brace.config import (
    CONFIG_DIR,
    load_conditions,
    load_experiment,
    load_model_config,
    load_prompt_templates,
    load_schema,
    load_task_config,
    schema_answer_key,
)

CONDITIONS = load_conditions()
SCHEMA_NAMES = sorted(p.stem for p in (CONFIG_DIR / "schemas").glob("*.json"))
GROUPS = {"core", "control", "reference", "neutral_key"}
TASKS = ("gsm8k", "last_letter", "sports_understanding")


def _json_specs():
    """(condition id, spec) for every JSON-producing spec, including two-pass pass 2."""
    for cid, spec in CONDITIONS.items():
        if "schema" in spec:
            yield cid, spec
        for p in ("pass1", "pass2"):
            if spec.get(p, {}).get("schema"):
                yield f"{cid}.{p}", spec[p]


def test_core_is_full_3x2():
    core = {(s["constraint"], s["order"]) for s in CONDITIONS.values() if s["group"] == "core"}
    assert core == {(c, o) for c in ("free", "prompted", "enforced") for o in ("ra", "ar")}


def test_groups_are_known():
    assert {s["group"] for s in CONDITIONS.values()} <= GROUPS


@pytest.mark.parametrize("name", SCHEMA_NAMES)
def test_schema_is_valid_and_strict(name):
    schema = load_schema(name)
    Draft202012Validator.check_schema(schema)
    assert schema["additionalProperties"] is False
    assert schema["required"] == list(schema["properties"]), "required must list keys in order"


@pytest.mark.parametrize("cid,spec", list(_json_specs()))
def test_schema_key_order_matches_condition_order(cid, spec):
    props = list(load_schema(spec["schema"])["properties"])
    keys = spec["keys"]
    assert set(keys.values()) == set(props), f"{cid}: keys must cover exactly the schema fields"
    if "reasoning" in keys:
        r, a = props.index(keys["reasoning"]), props.index(keys["answer"])
        order = CONDITIONS[cid.split(".")[0]]["order"]
        assert (r < a) == (order == "ra"), f"{cid}: schema order contradicts order={order}"


def test_prompted_and_enforced_share_schemas():
    for o in ("ra", "ar"):
        assert CONDITIONS[f"prompted_{o}"]["schema"] == CONDITIONS[f"enforced_{o}"]["schema"]


def test_neutral_keys_sort_in_positional_order():
    """field_a must come first so an alphabetically sorting engine can't flip the order."""
    for cid, spec in CONDITIONS.items():
        if spec["group"] == "neutral_key":
            props = list(load_schema(spec["schema"])["properties"])
            assert props == sorted(props), cid


def test_every_condition_has_a_format_block():
    templates = load_prompt_templates()
    single_pass = {cid for cid, s in CONDITIONS.items() if "pass1" not in s}
    assert set(templates["format_blocks"]) == single_pass
    assert {"pass1", "pass2"} <= set(templates["two_pass"])


@pytest.mark.parametrize("name", ["pilot", "main", "topup"])
def test_experiment_references_exist(name):
    exp = load_experiment(name)
    for m in exp["models"]:
        assert load_model_config(m)["name"] == m
    for t in exp["tasks"]:
        assert load_task_config(t)["name"] == t
    assert exp["decoding"]["max_tokens"] == 1024
    assert exp["decoding"]["temperature"] == 0.0


def test_task_sizes_match_plan():
    sizes = {t: load_task_config(t)["n_items"] for t in ("gsm8k", "last_letter",
                                                         "sports_understanding")}
    assert sizes == {"gsm8k": 1319, "last_letter": 500, "sports_understanding": 248}
    assert load_task_config("gsm8k")["first_wave"]["n_items"] == 500


def test_neutral_key_gsm8k_items_fit_inside_first_wave():
    gsm8k = load_task_config("gsm8k")
    assert gsm8k["neutral_key_items"] <= gsm8k["first_wave"]["n_items"]


def test_item_subset_sizes_add_up():
    """gsm8k_500 + gsm8k_topup must partition the full GSM8K test set."""
    main = load_experiment("main")["item_subsets"]["gsm8k"]["n_items"]
    topup = load_experiment("topup")["item_subsets"]["gsm8k"]["n_items"]
    assert main == load_task_config("gsm8k")["first_wave"]["n_items"]
    assert main + topup == load_task_config("gsm8k")["n_items"]


def test_sports_labels_are_strings():
    """Bare yes/no in YAML would load as booleans."""
    assert load_task_config("sports_understanding")["labels"] == ["yes", "no"]


@pytest.mark.parametrize("name", SCHEMA_NAMES)
def test_every_schema_has_exactly_one_answer_key(name):
    assert schema_answer_key(name) in load_schema(name)["properties"]


@pytest.mark.parametrize("task", TASKS)
def test_json_answer_types_give_valid_schemas(task):
    types = load_task_config(task)["json_answer_types"]
    assert "string" in types and set(types) <= {"string", "number"}
    for name in SCHEMA_NAMES:
        schema = load_schema(name, task)
        Draft202012Validator.check_schema(schema)
        assert list(schema["properties"]) == list(load_schema(name)["properties"])  # order kept
