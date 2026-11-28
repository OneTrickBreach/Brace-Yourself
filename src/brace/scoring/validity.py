"""JSON validity and key-order checks (M1 §3 "Ordering control", §5 "Primary").

Run on every output of a JSON condition (prompted, enforced, answer-only, neutral-key,
two-pass pass 2). Parsing is strict: the whole output must be one JSON object, so
prompted-JSON outputs wrapped in prose or code fences count as parse failures.

Decided (PLAN.md): strict parsing is primary for every JSON arm. A code fence or prose
around the JSON is a parse failure. The lenient re-score (strip fences, recover the answer
from broken JSON) is a separate sensitivity field, ``lenient_correct``, computed in
scoring/extract.py and scoring/metrics.py, not here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import best_match


@dataclass(frozen=True)
class ValidityResult:
    parsed_ok: bool  # output is exactly one JSON object
    schema_valid: bool  # ...and it validates against the condition's schema
    emitted_keys: tuple[str, ...]  # top-level keys in the order they were generated
    order_compliant: bool  # emitted_keys == the schema's declared property order
    obj: dict[str, Any] | None
    error: str | None = None


def parse_json_object(text: str) -> tuple[dict[str, Any] | None, tuple[str, ...], str | None]:
    """Parse ``text`` as a single JSON object, keeping the emitted top-level key order.

    Returns ``(obj, emitted_keys, error)``. Duplicate keys are kept in ``emitted_keys``
    (they are an order/validity signal) and reported as an error.
    """
    calls: list[list[str]] = []

    def hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        calls.append([k for k, _ in pairs])
        return dict(pairs)

    try:
        obj = json.loads(text, object_pairs_hook=hook)
    except json.JSONDecodeError as exc:
        return None, (), f"json_decode_error: {exc.msg}"
    if not isinstance(obj, dict):
        return None, (), f"not_an_object: {type(obj).__name__}"
    keys = tuple(calls[-1])  # the outermost object's hook call runs last
    if len(keys) != len(set(keys)):
        return obj, keys, "duplicate_keys"
    return obj, keys, None


def check_json_output(text: str, schema: dict[str, Any]) -> ValidityResult:
    """Parse, validate and check key order for one JSON-condition output."""
    expected = tuple(schema.get("properties", {}))
    obj, keys, error = parse_json_object(text)
    if obj is None:
        return ValidityResult(False, False, (), False, None, error)

    schema_error = best_match(Draft202012Validator(schema).iter_errors(obj))
    schema_valid = error is None and schema_error is None
    if schema_error is not None and error is None:
        error = f"schema_error: {schema_error.message}"
    return ValidityResult(
        parsed_ok=True,
        schema_valid=schema_valid,
        emitted_keys=keys,
        order_compliant=keys == expected,
        obj=obj,
        error=error,
    )
