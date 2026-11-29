"""The generation loop, driven by a fake engine (no GPU, no vLLM, no real prompts).

Prompt rendering is Vivek's lane, so ``brace.prompts`` is monkeypatched here.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from brace import prompts
from brace.config import load_conditions
from brace.generation.engine import GenerationResult, to_result
from brace.generation.runner import Job, plan_jobs, repair_tail, run_experiment, select_items
from brace.utils.io import read_jsonl

FIXTURES = Path(__file__).parent / "fixtures"
GEN_FIELDS = {"item_id", "model", "task", "condition", "pass", "prompt", "output",
              "n_prompt_tokens", "n_output_tokens", "finish_reason", "latency_s"}
CONDITIONS = load_conditions()
DECODING = {"temperature": 0.0, "max_tokens": 64, "seed": 6180}


class FakeEngine:
    def __init__(self) -> None:
        self.calls: list[tuple[int, str | None]] = []  # (batch size, schema title)
        self.closed = False

    def generate(self, messages_batch, decoding, schema=None):
        self.calls.append((len(messages_batch), schema and schema["title"]))
        out = []
        for msgs in messages_batch:
            if schema:
                text = json.dumps({k: "7" for k in schema["properties"]})
            else:
                text = "Reasoning: 3 + 4 = 7.\nAnswer: 7"
            out.append(GenerationResult(text, json.dumps(msgs), 10, 5, "stop", 0.01))
        return out

    def info(self):
        return {"hf_id": "fake/model"}

    def close(self):
        self.closed = True


@pytest.fixture
def fake_prompts(monkeypatch):
    monkeypatch.setattr(prompts, "render_messages", lambda item, cond, t: [
        {"role": "user", "content": f"{cond}: {item.question}"}])
    monkeypatch.setattr(prompts, "render_two_pass_followup", lambda item, p1, t: [
        {"role": "user", "content": f"format as JSON: {p1}"}])


@pytest.fixture
def processed(tmp_path) -> Path:
    """Fixture items (2 per task) plus small subset files, in a temp processed dir."""
    d = tmp_path / "processed"
    shutil.copytree(FIXTURES / "processed", d)
    (d / "mini_subset.json").write_text('["gsm8k-0001"]', encoding="utf-8")
    (d / "neutral_key_subset.json").write_text('["gsm8k-0000", "last_letter-0001"]',
                                               encoding="utf-8")
    return d


def _experiment(tasks=("gsm8k", "last_letter"), **extra) -> dict:
    return {"name": "t", "models": ["qwen3-4b"], "tasks": list(tasks), "conditions": "all",
            "n_items_per_task": 2, "item_seed": 6180, "decoding": DECODING, **extra}


def _run(processed: Path, out: Path, experiment: dict, engines: list) -> dict:
    def factory(model_cfg, exp):
        engines.append(FakeEngine())
        return engines[-1]
    return run_experiment(experiment, engine_factory=factory, out_root=out,
                          processed_dir=processed, templates={"version": 0}, chunk_size=1)


def test_select_items_handles_every_subset_kind(processed):
    exp = _experiment()
    full = select_items(Job("m", "gsm8k", "free_ra", 2, 1, "full"), exp, processed)
    assert [i.id for i in full] == ["gsm8k-0000", "gsm8k-0001"]
    named = select_items(Job("m", "gsm8k", "free_ra", 1, 1, "mini_subset"), exp, processed)
    assert [i.id for i in named] == ["gsm8k-0001"]
    nk = select_items(Job("m", "last_letter", "enforced_ra_neutral", 1, 1, "neutral_key"), exp,
                      processed)
    assert [i.id for i in nk] == ["last_letter-0001"]
    a = select_items(Job("m", "gsm8k", "free_ra", 1, 1, "sample"), exp, processed)
    b = select_items(Job("m", "gsm8k", "enforced_ar", 1, 1, "sample"), exp, processed)
    assert a == b, "pilot samples must be the same items for every condition"
    with pytest.raises(ValueError):
        select_items(Job("m", "gsm8k", "free_ra", 5, 1, "full"), exp, processed)


def test_run_writes_every_job_in_the_record_format(processed, tmp_path, fake_prompts):
    exp, engines = _experiment(), []
    report = _run(processed, tmp_path / "gen", exp, engines)
    jobs = plan_jobs(exp)
    assert len(report["done"]) == len(jobs) and not report["skipped"]
    assert len(engines) == 1 and engines[0].closed

    for job in jobs:
        path = tmp_path / "gen" / "t" / job.model / job.task / f"{job.condition}.jsonl"
        recs = read_jsonl(path)
        assert len(recs) == job.n_generations, job
        assert all(GEN_FIELDS <= set(r) for r in recs)
        meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
        assert meta["complete"] and len(meta["runs"]) == 1
        assert meta["runs"][0]["prompt_template_version"] == 0
        if job.passes == 2:
            assert sorted(r["pass"] for r in recs) == [1, 1, 2, 2]


def test_schema_is_attached_only_to_enforced_generations(processed, tmp_path, fake_prompts):
    engines: list = []
    _run(processed, tmp_path / "gen", _experiment(tasks=("gsm8k",)), engines)
    seen = {title for _, title in engines[0].calls}
    # free, prompted and two-pass pass 1 are unconstrained; everything enforced has a schema
    assert None in seen
    assert {"reasoning_answer", "answer_reasoning", "answer_only", "neutral_ra",
            "neutral_ar"} <= seen
    out = tmp_path / "gen" / "t" / "qwen3-4b" / "gsm8k"
    prompted = read_jsonl(out / "prompted_ra.jsonl")[0]["output"]
    enforced = read_jsonl(out / "enforced_ra.jsonl")[0]["output"]
    assert prompted.startswith("Reasoning:") and enforced.startswith("{")


def test_resume_never_redoes_work(processed, tmp_path, fake_prompts):
    exp, engines = _experiment(tasks=("gsm8k",)), []
    _run(processed, tmp_path / "gen", exp, engines)
    _run(processed, tmp_path / "gen", exp, engines)
    assert len(engines) == 1, "a fully complete model must not even load an engine"

    # Lose pass 2 of the two-pass job: only those 2 generations are redone, constrained.
    path = tmp_path / "gen" / "t" / "qwen3-4b" / "gsm8k" / "two_pass.jsonl"
    keep = [r for r in read_jsonl(path) if r["pass"] == 1]
    path.write_text("".join(json.dumps(r) + "\n" for r in keep), encoding="utf-8")
    _run(processed, tmp_path / "gen", exp, engines)
    assert engines[-1].calls == [(1, "answer_only"), (1, "answer_only")]
    assert len(read_jsonl(path)) == 4
    meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert [r["n_generated"] for r in meta["runs"]] == [4, 2]


def test_missing_dataset_is_skipped_not_fatal(processed, tmp_path, fake_prompts):
    (processed / "last_letter.jsonl").unlink()
    report = _run(processed, tmp_path / "gen", _experiment(), [])
    assert report["skipped"] and all("last_letter" in s for s in report["skipped"])
    assert any("gsm8k" in d for d in report["done"])


def test_missing_subset_file_is_skipped_not_fatal(processed, tmp_path, fake_prompts):
    """main's neutral-key jobs need neutral_key_subset.json, which waits for Last Letter."""
    (processed / "neutral_key_subset.json").unlink()
    exp = _experiment(tasks=("gsm8k",), conditions=["core"], n_items_per_task=None,
                      item_subsets={"gsm8k": {"file": "mini_subset.json", "n_items": 1}},
                      neutral_key={"enabled": True, "conditions": ["neutral_key"],
                                   "items": {"gsm8k": 1}})
    report = _run(processed, tmp_path / "gen", exp, [])
    assert {s.split(" ")[0] for s in report["skipped"]} == {
        "qwen3-4b/gsm8k/enforced_ra_neutral", "qwen3-4b/gsm8k/enforced_ar_neutral"}
    assert all("neutral_key_subset.json" in s for s in report["skipped"])
    assert len(report["done"]) == 6  # the core cells still ran, on the 1-item subset


def test_half_written_line_is_repaired_before_resuming(processed, tmp_path, fake_prompts):
    exp, engines = _experiment(tasks=("gsm8k",)), []
    _run(processed, tmp_path / "gen", exp, engines)
    path = tmp_path / "gen" / "t" / "qwen3-4b" / "gsm8k" / "free_ra.jsonl"
    first = path.read_text(encoding="utf-8").splitlines()[0]
    path.write_text(first + "\n" + '{"item_id": "gsm8k-00', encoding="utf-8")
    assert repair_tail(path) is True
    assert len(read_jsonl(path)) == 1
    _run(processed, tmp_path / "gen", exp, engines)
    assert len(read_jsonl(path)) == 2


def test_constraint_uses_json_or_a_cached_capped_grammar(monkeypatch):
    from brace.generation import engine as eng

    e = object.__new__(eng.VLLMEngine)  # skip __init__: no vLLM on CI
    e._grammars = {}
    schema = {"title": "s", "type": "object", "properties": {"answer": {"type": "string"}}}
    e.structured = {**eng.DEFAULT_STRUCTURED}
    assert e._constraint(schema) == {"json": schema}

    calls = []
    monkeypatch.setattr(eng, "schema_grammar", lambda s, cap: calls.append(cap) or "G")
    e.structured = {**eng.DEFAULT_STRUCTURED, "max_whitespace": 8}
    assert e._constraint(schema) == {"grammar": "G"}
    assert e._constraint(schema) == {"grammar": "G"}
    assert calls == [8], "the grammar is compiled once per schema, then cached"


def test_whitespace_setting_resolves_per_model():
    from brace.generation.engine import effective_structured, whitespace_variant

    exp = {"structured_outputs": {"backend": "xgrammar", "max_whitespace": 8}}
    assert whitespace_variant(effective_structured({}, exp)) == "ws8"
    phi = {"structured_outputs": {"disable_any_whitespace": True, "max_whitespace": None}}
    assert whitespace_variant(effective_structured(phi, exp)) == "compact"
    assert whitespace_variant(effective_structured({}, {})) == "any"
    # the configs as committed (PLAN.md rule, results/benchmarks/)
    from brace.config import load_experiment, load_model_config
    main = load_experiment("main")
    got = {m: whitespace_variant(effective_structured(load_model_config(m), main))
           for m in main["models"]}
    assert got == {"qwen3-4b": "ws8", "gemma3-4b": "compact", "llama31-8b": "ws8",
                   "phi4-mini": "compact"}


def test_to_result_reads_a_vllm_request_output():
    ro = SimpleNamespace(prompt="<s>hi", prompt_token_ids=[1, 2, 3], outputs=[
        SimpleNamespace(text='{"answer": "7"}', token_ids=[4, 5], finish_reason="length")])
    r = to_result(ro, 0.25)
    assert (r.output, r.prompt, r.n_prompt_tokens, r.n_output_tokens, r.finish_reason) == (
        '{"answer": "7"}', "<s>hi", 3, 2, "length")
    # vLLM may omit the rendered prompt; the engine then supplies its own rendering
    ro.prompt = None
    assert to_result(ro, 0.25, prompt_fallback="<rendered>").prompt == "<rendered>"
