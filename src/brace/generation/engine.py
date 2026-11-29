"""Thin wrapper around vLLM. Linux / WSL2 + CUDA only: ``pip install -e ".[gen]"``.

vLLM is imported lazily inside the class, so the rest of the package (scoring, analysis,
tests) works on Windows without it.

- One ``VLLMEngine`` per model, built from its config (configs/models/<name>.yaml) and
  reused for every task and condition.
- Greedy decoding with the experiment's token cap (``decoding`` block).
- ``enforced`` conditions get a JSON-schema constraint through vLLM's structured outputs
  with the XGrammar backend. vLLM renamed this API (``guided_decoding`` →
  ``structured_outputs``); both spellings are handled here.
- Prompted-JSON conditions get the same schema text in the prompt but generate
  *unconstrained* (``schema=None``).

``latency_s`` is amortized: one batch's wall-clock time divided by its size. vLLM runs a
batch concurrently, so a per-request latency would not mean much in offline inference.

The pilot verifies (M1 §3, "Ordering control") that emitted key order follows the schema,
and how whitespace and ``additionalProperties`` are handled (see scripts/benchmark.py).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

# max_whitespace (ours, not vLLM's): cap every whitespace run between JSON tokens at this many
# characters. Normal formatting ('{\n  "answer": ...') stays legal, runaway whitespace can't
# happen. vLLM 0.34 has no such option for JSON schemas, so the schema is compiled to an
# XGrammar grammar with ``max_whitespace_cnt`` and sent as a grammar instead (same key order).
DEFAULT_STRUCTURED = {"backend": "xgrammar", "disable_any_whitespace": False,
                      "max_whitespace": None}
VLLM_STRUCTURED_KEYS = ("backend", "disable_any_whitespace")

# Scheduler limits sized for a 12 GB laptop GPU that also drives the Windows display. They
# set throughput, not decoding settings. (vLLM greedy outputs can still differ slightly
# between runs because of batching; see results/benchmarks/README.md.) Override per model
# with ``engine_kwargs``.
DEFAULT_ENGINE_KWARGS = {"max_num_seqs": 64, "max_num_batched_tokens": 4096}


def schema_grammar(schema: dict[str, Any], max_whitespace: int) -> str:
    """EBNF for ``schema`` with whitespace runs capped at ``max_whitespace`` characters.

    Same key order as the schema, and no extra keys (XGrammar strict mode).
    """
    import xgrammar

    return str(xgrammar.Grammar.from_json_schema(
        json.dumps(schema), any_whitespace=True, max_whitespace_cnt=max_whitespace))


@dataclass(frozen=True)
class GenerationResult:
    output: str
    prompt: str  # the exact prompt after the model's chat template
    n_prompt_tokens: int
    n_output_tokens: int
    finish_reason: str  # "stop" | "length"
    latency_s: float


def to_result(request_output: Any, latency_s: float, prompt_fallback: str = "") -> GenerationResult:
    """Convert one ``vllm.RequestOutput`` into a GenerationResult."""
    completion = request_output.outputs[0]
    return GenerationResult(
        output=completion.text,
        prompt=request_output.prompt or prompt_fallback,
        n_prompt_tokens=len(request_output.prompt_token_ids or []),
        n_output_tokens=len(completion.token_ids),
        finish_reason=str(completion.finish_reason),
        latency_s=latency_s,
    )


class VLLMEngine:
    """One loaded model. ``generate`` is the only thing the runner needs."""

    def __init__(self, model_cfg: dict[str, Any], structured: dict[str, Any] | None = None,
                 seed: int = 6180) -> None:
        import vllm

        if not model_cfg.get("hf_id"):
            raise ValueError(f"{model_cfg['name']}: hf_id is not set in configs/models/")
        self.model_cfg = model_cfg
        self.structured = {**DEFAULT_STRUCTURED, **(structured or {})}
        self._new_api = _has_structured_outputs_api()

        kwargs: dict[str, Any] = {
            "model": model_cfg["hf_id"],
            "revision": model_cfg.get("revision"),
            "dtype": model_cfg.get("dtype", "auto"),
            "quantization": model_cfg.get("quantization"),
            "max_model_len": model_cfg.get("max_model_len"),
            # None = vLLM's default (sized from measured free memory)
            "gpu_memory_utilization": model_cfg.get("gpu_memory_utilization"),
            "seed": seed,
        }
        self.engine_kwargs = {**DEFAULT_ENGINE_KWARGS, **(model_cfg.get("engine_kwargs") or {})}
        kwargs.update(self.engine_kwargs)  # also e.g. limit_mm_per_prompt for Gemma
        if self._new_api:
            kwargs["structured_outputs_config"] = {k: self.structured[k]
                                                   for k in VLLM_STRUCTURED_KEYS}
        else:
            kwargs["guided_decoding_backend"] = self.structured["backend"]
        self.llm = vllm.LLM(**{k: v for k, v in kwargs.items() if v is not None})
        self._grammars: dict[str, str] = {}  # schema JSON -> capped-whitespace grammar

    def _constraint(self, schema: dict[str, Any]) -> dict[str, Any]:
        """Keyword arguments for Structured/GuidedDecodingParams for one schema.

        Compact JSON (``disable_any_whitespace``) wins over ``max_whitespace``.
        """
        cap = self.structured.get("max_whitespace")
        if cap is None or self.structured["disable_any_whitespace"]:
            return {"json": schema}
        key = json.dumps(schema, sort_keys=False)
        if key not in self._grammars:
            self._grammars[key] = schema_grammar(schema, cap)
        return {"grammar": self._grammars[key]}

    def sampling_params(self, decoding: dict[str, Any], schema: dict[str, Any] | None) -> Any:
        from vllm import SamplingParams

        kwargs: dict[str, Any] = {
            "temperature": decoding.get("temperature", 0.0),
            "max_tokens": decoding["max_tokens"],
            "seed": decoding.get("seed"),
        }
        if schema is not None:
            if self._new_api:
                from vllm.sampling_params import StructuredOutputsParams

                kwargs["structured_outputs"] = StructuredOutputsParams(**self._constraint(schema))
            else:
                from vllm.sampling_params import GuidedDecodingParams

                kwargs["guided_decoding"] = GuidedDecodingParams(
                    **self._constraint(schema), backend=self.structured["backend"],
                    disable_any_whitespace=self.structured["disable_any_whitespace"])
        return SamplingParams(**kwargs)

    def generate(self, messages_batch: list[list[dict[str, str]]], decoding: dict[str, Any],
                 schema: dict[str, Any] | None = None) -> list[GenerationResult]:
        """One completion per message list, in order."""
        if not messages_batch:
            return []
        params = self.sampling_params(decoding, schema)
        start = time.perf_counter()
        outputs = self.llm.chat(messages_batch, params, use_tqdm=False)
        latency = (time.perf_counter() - start) / len(messages_batch)
        return [to_result(o, latency, "" if o.prompt else self.render_prompt(m))
                for o, m in zip(outputs, messages_batch, strict=True)]

    def render_prompt(self, messages: list[dict[str, str]]) -> str:
        """The prompt string the model's chat template produces (fallback for records)."""
        return self.llm.get_tokenizer().apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)

    def info(self) -> dict[str, Any]:
        """What was actually loaded, for the run's meta.json."""
        cfg = self.model_cfg
        return {
            "hf_id": cfg["hf_id"],
            "revision": cfg.get("revision"),
            "revision_resolved": resolve_revision(cfg["hf_id"], cfg.get("revision")),
            "dtype": cfg.get("dtype"),
            "quantization": cfg.get("quantization"),
            "max_model_len": cfg.get("max_model_len"),
            "engine_kwargs": dict(self.engine_kwargs),
            "structured_outputs": dict(self.structured),
            "structured_outputs_api": "structured_outputs" if self._new_api else "guided_decoding",
        }

    def close(self) -> None:
        """Release the GPU. Run one model per process if memory is not fully returned."""
        import gc

        del self.llm
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except ImportError:
            pass


def _has_structured_outputs_api() -> bool:
    try:
        from vllm.sampling_params import StructuredOutputsParams  # noqa: F401
    except ImportError:
        return False
    return True


def resolve_revision(hf_id: str, revision: str | None) -> str | None:
    """The commit hash the Hub resolves ``revision`` to (None = main). Used to pin models."""
    try:
        from huggingface_hub import HfApi

        return HfApi().model_info(hf_id, revision=revision).sha
    except Exception:  # offline, gated without token, etc.; provenance is best effort
        return None


def effective_structured(model_cfg: dict[str, Any], experiment: dict[str, Any]) -> dict[str, Any]:
    """Structured-output settings: defaults < experiment ``structured_outputs`` < the model's
    own ``structured_outputs``. No model overrides it now: one setting for all (PLAN.md)."""
    return {**DEFAULT_STRUCTURED, **(experiment.get("structured_outputs") or {}),
            **(model_cfg.get("structured_outputs") or {})}


def whitespace_variant(structured: dict[str, Any]) -> str:
    """Short label for a whitespace setting: ``compact``, ``ws<N>`` or ``any``."""
    if structured.get("disable_any_whitespace"):
        return "compact"
    cap = structured.get("max_whitespace")
    return f"ws{cap}" if cap is not None else "any"


def load_engine(model_cfg: dict[str, Any], experiment: dict[str, Any]) -> VLLMEngine:
    """The default engine factory used by ``run_experiment``."""
    return VLLMEngine(model_cfg, structured=effective_structured(model_cfg, experiment),
                      seed=experiment.get("decoding", {}).get("seed", 6180))
