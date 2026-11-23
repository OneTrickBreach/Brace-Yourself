"""Brace Yourself: is the JSON "tax" on LLM reasoning paid by the format, or by the field order?

Package layout (pipeline order):
    brace.data        load / build the frozen task items
    brace.prompts     render prompts (only the format block varies across conditions)
    brace.generation  vLLM engine wrapper and the experiment runner
    brace.scoring     JSON validity, key-order compliance, answer extraction, per-item scores
    brace.analysis    statistics (Wilson CIs, McNemar + Holm, TOST, mixed effects) and plots
    brace.utils       I/O, seeding, provenance
"""

__version__ = "0.1.0"
