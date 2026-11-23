from __future__ import annotations

from brace.config import load_schema
from brace.scoring.validity import check_json_output

RA = load_schema("reasoning_answer")


def test_compliant_reasoning_first():
    r = check_json_output('{"reasoning": "16 - 3 - 4 = 9; 9 x $2 = $18", "answer": "18"}', RA)
    assert r.parsed_ok and r.schema_valid and r.order_compliant
    assert r.emitted_keys == ("reasoning", "answer")
    assert r.obj["answer"] == "18"


def test_valid_but_wrong_order_is_detected():
    r = check_json_output('{"answer": "18", "reasoning": "..."}', RA)
    assert r.parsed_ok and r.schema_valid
    assert not r.order_compliant
    assert r.emitted_keys == ("answer", "reasoning")


def test_nested_objects_do_not_confuse_key_order():
    r = check_json_output('{"reasoning": "x", "answer": "1", "extra": {"z": 1, "a": 2}}', RA)
    assert r.emitted_keys == ("reasoning", "answer", "extra")
    assert r.parsed_ok and not r.schema_valid  # additionalProperties: false


def test_truncated_json_is_a_parse_failure():
    r = check_json_output('{"reasoning": "16 eggs, eats 3, bak', RA)
    assert not r.parsed_ok and not r.schema_valid and not r.order_compliant
    assert r.error.startswith("json_decode_error")


def test_code_fenced_json_is_strictly_rejected():
    r = check_json_output('```json\n{"reasoning": "x", "answer": "1"}\n```', RA)
    assert not r.parsed_ok


def test_wrong_type_and_missing_key_fail_schema():
    assert not check_json_output('{"reasoning": "x", "answer": 18}', RA).schema_valid
    assert not check_json_output('{"reasoning": "x"}', RA).schema_valid


def test_duplicate_keys_flagged():
    r = check_json_output('{"reasoning": "x", "answer": "1", "answer": "2"}', RA)
    assert r.parsed_ok and not r.schema_valid
    assert r.error == "duplicate_keys"
    assert r.emitted_keys == ("reasoning", "answer", "answer")


def test_non_object_json_rejected():
    assert not check_json_output('["reasoning", "answer"]', RA).parsed_ok
