"""Per-item scoring and aggregate metrics for Brace Yourself.

Primary accuracy uses strict parsing and schema validation.
Lenient accuracy is reported separately as a sensitivity analysis.

Buckets are assigned in this priority:
truncated > format_fail > wrong > correct.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from brace.config import (
    DATA_DIR,
    load_conditions,
    load_schema,
    load_task_config,
)
from brace.scoring.extract import (
    extract_answer,
    extract_reasoning_claim,
    free_text_order,
    normalize,
)
from brace.scoring.validity import check_json_output
from brace.utils.io import read_jsonl


def _matches_gold(
    answer: str | None,
    gold: str,
    answer_type: str,
) -> bool:
    """Compare predicted and gold answers after normalization."""
    if answer is None:
        return False

    return (
        normalize(answer, answer_type)
        == normalize(gold, answer_type)
    )


def _recover_json_answer(
    output: str,
    answer_key: str,
) -> str | None:
    """Leniently recover a JSON answer for sensitivity analysis.

    Handles fenced JSON, surrounding prose, extra fields and
    incomplete JSON containing an already-emitted answer.

    Does not change primary strict-scoring results.
    """
    candidate = output.strip()

    fenced = re.search(
        r"```(?:json)?\s*(.*?)```",
        candidate,
        flags=re.IGNORECASE | re.DOTALL,
    )

    if fenced:
        candidate = fenced.group(1).strip()

    possible_objects = [candidate]

    first_brace = candidate.find("{")
    last_brace = candidate.rfind("}")

    if first_brace >= 0 and last_brace > first_brace:
        possible_objects.append(
            candidate[first_brace:last_brace + 1]
        )

    for text in possible_objects:
        try:
            obj = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            continue

        if isinstance(obj, dict):
            value = obj.get(answer_key)

            if isinstance(value, (str, int, float)) and not isinstance(
                value, bool
            ):
                return str(value)

    # Recover an explicitly emitted answer from incomplete JSON.
    # This is important when A->R output truncates after the answer.
    pattern = (
        r'"'
        + re.escape(answer_key)
        + r'"\s*:\s*(?:"((?:\\.|[^"\\])*)"|(-?\d+(?:\.\d+)?))'
    )

    match = re.search(pattern, candidate)

    if match is None:
        return None

    if match.group(1) is not None:
        try:
            return str(json.loads('"' + match.group(1) + '"'))
        except json.JSONDecodeError:
            return match.group(1)

    return match.group(2)


def _free_text_reasoning(
    output: str,
) -> str | None:
    """Return text belonging to the Reasoning: section."""
    reasoning_match = re.search(
        r"(?im)^\s*Reasoning\s*:\s*",
        output,
    )
    answer_match = re.search(
        r"(?im)^\s*Answer\s*:\s*",
        output,
    )

    if reasoning_match is None:
        return None

    start = reasoning_match.end()

    if (
        answer_match is not None
        and answer_match.start() > start
    ):
        return output[start:answer_match.start()].strip()

    return output[start:].strip()


def score_record(
    record: dict[str, Any],
    gold: str,
    condition_spec: dict[str, Any],
    task_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Score a single generation record.

    Adds parsing, schema validity, answer extraction, correctness,
    usability, truncation, reasoning claim and failure bucket.
    """
    spec = condition_spec.get("pass2", condition_spec)

    condition = record["condition"]
    task = record["task"]
    output = record["output"]

    truncated = record["finish_reason"] == "length"
    is_json = "schema" in spec

    answer_type = task_cfg["answer_type"]

    keys = spec.get("keys", {"answer": "answer"})
    answer_key = keys.get("answer", "answer")
    reasoning_key = keys.get("reasoning", "reasoning")

    parsed_ok = None
    schema_valid = None
    emitted_keys: list[str] = []
    order_compliant = None

    extracted_answer = None
    reasoning_claim = None

    format_failed = False
    compliant = False

    if is_json:
        schema = load_schema(spec["schema"], task)
        validity = check_json_output(output, schema)

        parsed_ok = validity.parsed_ok
        schema_valid = validity.schema_valid
        emitted_keys = list(validity.emitted_keys)

        if not validity.schema_valid:
            format_failed = True

        if validity.schema_valid and not truncated:
            order_compliant = validity.order_compliant

            extracted_answer = extract_answer(
                output,
                condition,
                keys,
            )

            if validity.obj is not None:
                reasoning = validity.obj.get(reasoning_key)

                if isinstance(reasoning, str):
                    reasoning_claim = extract_reasoning_claim(
                        reasoning,
                        task,
                    )

        compliant = (
            bool(schema_valid)
            and bool(order_compliant)
            and not truncated
        )

    else:
        if not truncated:
            extracted_answer = extract_answer(
                output,
                condition,
                answer_type=answer_type,
            )

        detected_order = free_text_order(output)
        expected_order = spec.get("order")

        format_failed = extracted_answer is None

        compliant = (
            extracted_answer is not None
            and detected_order == expected_order
            and not truncated
        )

        if not truncated:
            reasoning = _free_text_reasoning(output)

            if reasoning:
                reasoning_claim = extract_reasoning_claim(
                    reasoning,
                    task,
                )

    correct = _matches_gold(
        extracted_answer,
        gold,
        answer_type,
    )

    usable = correct and compliant

    # Lenient evaluation is independent of strict format validity.
    lenient_answer = extracted_answer

    if is_json and not correct:
        lenient_answer = _recover_json_answer(
            output,
            answer_key,
        )

    lenient_correct = correct or _matches_gold(
        lenient_answer,
        gold,
        answer_type,
    )

    # Mutually exclusive outcome categories.
    if truncated:
        bucket = "truncated"
    elif format_failed:
        bucket = "format_fail"
    elif correct:
        bucket = "correct"
    else:
        bucket = "wrong"

    return {
        **record,
        "gold": gold,
        "parsed_ok": parsed_ok,
        "schema_valid": schema_valid,
        "emitted_keys": emitted_keys,
        "order_compliant": order_compliant,
        "extracted_answer": extracted_answer,
        "correct": correct,
        "usable": usable,
        "truncated": truncated,
        "reasoning_claim": reasoning_claim,
        "bucket": bucket,
        "lenient_correct": lenient_correct,
    }


def score_experiment(
    generations_dir: Path,
    out_dir: Path,
    processed_dir: Path = DATA_DIR / "processed",
) -> None:
    """Score generation JSONL files while preserving directory layout.

    Two-pass conditions are scored only on pass 2.
    Gold answers are loaded from the processed dataset files.
    """
    generations_dir = Path(generations_dir)
    out_dir = Path(out_dir)
    processed_dir = Path(processed_dir)

    conditions = load_conditions()

    gold_cache: dict[str, dict[str, str]] = {}

    generation_files = sorted(
        generations_dir.rglob("*.jsonl")
    )

    if not generation_files:
        raise FileNotFoundError(
            f"No generation JSONL files in {generations_dir}"
        )

    total_scored = 0

    for input_file in generation_files:
        records = read_jsonl(input_file)

        if not records:
            continue

        scored_records = []

        for record in records:
            task = record["task"]
            condition = record["condition"]

            # For two-pass outputs, score only the formatting pass.
            if (
                condition == "two_pass"
                and record.get("pass") != 2
            ):
                continue

            if condition not in conditions:
                raise ValueError(
                    f"Unknown condition: {condition}"
                )

            if task not in gold_cache:
                dataset_file = processed_dir / f"{task}.jsonl"

                if not dataset_file.exists():
                    raise FileNotFoundError(dataset_file)

                items = read_jsonl(dataset_file)

                gold_cache[task] = {
                    item["id"]: item["gold"]
                    for item in items
                }

            item_id = record["item_id"]

            if item_id not in gold_cache[task]:
                raise KeyError(
                    f"Missing gold answer for {item_id}"
                )

            scored = score_record(
                record=record,
                gold=gold_cache[task][item_id],
                condition_spec=conditions[condition],
                task_cfg=load_task_config(task),
            )

            scored_records.append(scored)

        relative_path = input_file.relative_to(
            generations_dir
        )
        output_file = out_dir / relative_path

        if not scored_records:
            continue

        output_file.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with open(output_file, "w", encoding="utf-8") as f:
            for row in scored_records:
                f.write(
                    json.dumps(row, ensure_ascii=False) + "\n"
                )

        total_scored += len(scored_records)

    print(f"Scored {total_scored} generation records")


def _wilson_interval(
    successes: int,
    total: int,
    z: float = 1.96,
) -> tuple[float, float]:
    """Compute an approximate 95% Wilson confidence interval."""
    if total == 0:
        return float("nan"), float("nan")

    p = successes / total
    z2 = z * z

    denominator = 1 + z2 / total

    center = (
        p + z2 / (2 * total)
    ) / denominator

    half_width = (
        z
        * (
            (
                p * (1 - p) / total
                + z2 / (4 * total * total)
            ) ** 0.5
        )
        / denominator
    )

    return (
        max(0.0, center - half_width),
        min(1.0, center + half_width),
    )


def summarize(scored: pd.DataFrame) -> pd.DataFrame:
    """Summarize scored responses by model, task and condition.

    Reports:
    - sample size
    - strict accuracy and Wilson confidence intervals
    - usable-answer rate
    - JSON parse and schema-valid rates
    - order compliance
    - output tokens and latency
    - truncation and lenient accuracy
    """
    columns = [
        "model",
        "task",
        "condition",
        "n",
        "n_correct",
        "accuracy",
        "accuracy_ci_low",
        "accuracy_ci_high",
        "usable_rate",
        "parse_rate",
        "schema_valid_rate",
        "order_compliance_rate",
        "mean_output_tokens",
        "mean_latency_s",
        "truncation_rate",
        "lenient_accuracy",
    ]

    if scored.empty:
        return pd.DataFrame(columns=columns)

    required = {
        "model",
        "task",
        "condition",
        "correct",
        "usable",
        "parsed_ok",
        "schema_valid",
        "order_compliant",
        "n_output_tokens",
        "latency_s",
        "truncated",
        "lenient_correct",
    }

    missing = required - set(scored.columns)

    if missing:
        raise ValueError(
            f"Missing scored columns: {sorted(missing)}"
        )

    rows = []

    group_columns = [
        "model",
        "task",
        "condition",
    ]

    for group_key, group in scored.groupby(
        group_columns,
        sort=True,
    ):
        model, task, condition = group_key

        n = len(group)
        n_correct = int(group["correct"].sum())

        ci_low, ci_high = _wilson_interval(
            n_correct,
            n,
        )

        def optional_rate(column: str, group: pd.DataFrame = group) -> float:
            """Mean of a boolean field, ignoring non-applicable rows."""
            values = group[column].dropna()

            if values.empty:
                return float("nan")

            return float(values.astype(float).mean())

        rows.append(
            {
                "model": model,
                "task": task,
                "condition": condition,
                "n": n,
                "n_correct": n_correct,
                "accuracy": n_correct / n,
                "accuracy_ci_low": ci_low,
                "accuracy_ci_high": ci_high,
                "usable_rate": float(group["usable"].mean()),
                "parse_rate": optional_rate("parsed_ok"),
                "schema_valid_rate": optional_rate(
                    "schema_valid"
                ),
                "order_compliance_rate": optional_rate(
                    "order_compliant"
                ),
                "mean_output_tokens": float(
                    group["n_output_tokens"].mean()
                ),
                "mean_latency_s": float(
                    group["latency_s"].mean()
                ),
                "truncation_rate": float(
                    group["truncated"].mean()
                ),
                "lenient_accuracy": float(
                    group["lenient_correct"].mean()
                ),
            }
        )

    return pd.DataFrame(rows, columns=columns)
