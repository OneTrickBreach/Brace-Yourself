# prompts/

All prompt text used in any run lives in [`templates.yaml`](templates.yaml). No prompt strings belong in Python code.

## Composition rule

```
system  +  task_instructions[task]  +  question  +  format_blocks[condition]
```

- **Only `format_blocks` may differ between conditions.** The question, task wording, token budget and decoding settings are identical across arms. This answers the prompt-mismatch critique of Tam et al. raised by Kurt (M1 refs [1], [2]).
- **Prompted and enforced JSON use the same wording.** The only difference is whether the grammar constraint is switched on.
- **R→A and A→R blocks mirror each other.** They use the same instructions with the field order swapped.
- **Neutral-key blocks** explain each field's role in words (`field_a` = …), because the key names no longer carry meaning.
- **No answer leakage.** A schema example in a prompt must never contain a gold answer.

## Freezing

Templates are drafted during the pilot and then frozen. After that freeze:
1. Bump `version` in `templates.yaml` on any change.
2. Every run records the template `version` in its `*.meta.json`.
3. Results from different template versions are never pooled.
