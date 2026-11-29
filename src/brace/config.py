"""Project paths and config loaders.

Every experimental setting lives in ``configs/`` (see configs/README.md). Code reads it
through these helpers so that nothing is hard-coded.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"
PROMPTS_DIR = PROJECT_ROOT / "prompts"
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_model_config(name: str) -> dict[str, Any]:
    return load_yaml(CONFIG_DIR / "models" / f"{name}.yaml")


def load_task_config(name: str) -> dict[str, Any]:
    return load_yaml(CONFIG_DIR / "tasks" / f"{name}.yaml")


def load_conditions() -> dict[str, dict[str, Any]]:
    """Condition id -> spec, in file order (see configs/conditions.yaml)."""
    return load_yaml(CONFIG_DIR / "conditions.yaml")["conditions"]


def load_schema(name: str, task: str | None = None) -> dict[str, Any]:
    """Load a JSON Schema. ``json`` preserves key order, which here is the generation order.

    Pass ``task`` wherever a schema meets real items: generation (the enforced constraint),
    prompts (the schema shown to the model) and scoring (validation). The answer field then
    takes the task's ``json_answer_types`` from configs/tasks/ (GSM8K: string or number;
    Last Letter and Sports: string only; decided Nov 29), so all three always agree.
    """
    with open(CONFIG_DIR / "schemas" / f"{name}.json", encoding="utf-8") as f:
        schema = json.load(f)
    if task is not None:
        types = load_task_config(task).get("json_answer_types") or ["string"]
        schema["properties"][schema_answer_key(name)]["type"] = (
            types[0] if len(types) == 1 else list(types))
    return schema


def schema_answer_key(name: str) -> str:
    """The property of schema ``name`` holding the answer (``keys.answer``, conditions.yaml)."""
    keys = {s["keys"]["answer"] for spec in load_conditions().values()
            for s in (spec, spec.get("pass2") or {}) if s.get("schema") == name}
    if len(keys) != 1:
        raise KeyError(f"schema {name!r}: answer key is {sorted(keys) or 'not defined'}")
    return keys.pop()


def load_experiment(name_or_path: str | Path) -> dict[str, Any]:
    """Accept ``pilot`` / ``main`` or a path to an experiment YAML."""
    path = Path(name_or_path)
    if not path.suffix:
        path = CONFIG_DIR / "experiments" / f"{name_or_path}.yaml"
    return load_yaml(path)


def load_prompt_templates() -> dict[str, Any]:
    return load_yaml(PROMPTS_DIR / "templates.yaml")


def resolve_conditions(
    selector: str | Iterable[str], conditions: dict[str, dict[str, Any]] | None = None
) -> list[str]:
    """Expand ``"all"`` or a list of group names / condition ids into condition ids.

    Order follows configs/conditions.yaml, so runs are deterministic.
    """
    conditions = conditions if conditions is not None else load_conditions()
    if selector == "all":
        return list(conditions)
    wanted = set(selector)
    unknown = wanted - set(conditions) - {spec["group"] for spec in conditions.values()}
    if unknown:
        raise KeyError(f"Unknown condition ids/groups: {sorted(unknown)}")
    return [cid for cid, spec in conditions.items() if cid in wanted or spec["group"] in wanted]
