"""Thin wrapper around vLLM. Linux / WSL2 + CUDA only: ``pip install -e ".[gen]"``.

vLLM is imported lazily inside the functions, so the rest of the package (scoring,
analysis, tests) works on Windows without it.

Responsibilities:
- Build one ``vllm.LLM`` per model from its config (hf_id, revision, dtype, quantization,
  max_model_len, gpu_memory_utilization), and reuse it for every task and condition.
- Build sampling params from the experiment's ``decoding`` block (greedy, 1,024-token cap).
- For ``enforced`` conditions, attach a JSON-schema structured-output constraint using the
  XGrammar backend. The API name differs across vLLM versions (structured-outputs params
  in recent releases, guided-decoding params in older ones), so follow the docs for the
  version pinned in pyproject.toml.
- Return, per prompt: raw text, prompt/output token counts, finish_reason and latency.

Pilot must verify (M1 §3, "Ordering control"): the emitted key order follows the schema's
declared property order, and how whitespace and ``additionalProperties`` are handled.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class GenerationResult:
    output: str
    n_prompt_tokens: int
    n_output_tokens: int
    finish_reason: str  # "stop" | "length"
    latency_s: float


def load_engine(model_cfg: dict[str, Any]) -> Any:
    """Create the vLLM engine for one model config (configs/models/<name>.yaml)."""
    raise NotImplementedError("TODO(harness): construct vllm.LLM from model_cfg")


def generate(
    engine: Any,
    messages_batch: list[list[dict[str, str]]],
    decoding: dict[str, Any],
    schema: dict[str, Any] | None = None,
) -> list[GenerationResult]:
    """Generate one completion per message list.

    ``schema`` is given only for ``enforced`` conditions. Prompted-JSON conditions pass the
    same schema text in the prompt but generate *unconstrained*.
    """
    raise NotImplementedError("TODO(harness): chat-generate with optional JSON-schema constraint")
