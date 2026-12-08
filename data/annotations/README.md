# data/annotations/

Hand labels. Committed: they are small and needed to reproduce the paper.

| File | What | Written by |
|---|---|---|
| `extractor_check.csv` | The extractor check: 50 pilot outputs, hand label vs extractor | `scripts/extractor_check.py evaluate` |
| `error_audit.csv` | The error audit: 150 failures + 10 shared rows, one code each (shared rows by majority) | `scripts/error_audit.py summarize` |
| `error_audit_shared.csv` | The 10 shared rows as each of the three coded them, for the agreement figure | `scripts/error_audit.py summarize` |

## Extractor check (PLAN.md, lane D)

Before the scoring freeze we check the answer extractor against a person on 50 **pilot** outputs. Pilot items are test items, but checking the extractor on them is what the pilot is for. Main-run accuracy stays unseen.

**The sample** is fixed: seed 6180, 20 GSM8K, 15 Last Letter, 15 Sports. About 70% of it is free text, where extraction can go wrong; the rest is JSON. It is spread over the 4 models and leaves out truncated outputs, which have nothing to extract.

**Steps:**
1. `python scripts/extractor_check.py sample` writes the blind sheet to `results/scored/pilot/extractor_check_sheet.csv`. That folder is gitignored, because the sheet holds raw outputs.
2. Fill in `human_answer` for each row (Excel or Google Sheets), following the rules below.
3. `python scripts/extractor_check.py evaluate --labels <filled sheet>` re-scores the pilot, compares, prints the report and writes `extractor_check.csv` here: ids, labels and extractor answers, with no output text.

**How to label.** Read `output` and write down the final answer the model gives, in the place shown in `answer_field`. For free text that's under the `Answer:` heading; for JSON it's the named field.
- Copy the answer roughly as written: `$18`, `18 dollars`, `R-E-R-E` and `Yes.` are all fine. The script normalises both sides the same way.
- If the answer is a worked line or several lines of working, write the final value it lands on.
- If there is no final answer, write `NONE`. That covers an empty answer, no answer field, or two different answers with no way to tell which one is meant.
- JSON wrapped in a code fence or prose still counts: write its answer. Strict scoring calls that a format failure on purpose, and the report keeps those rows apart.
- Don't check correctness or look up the gold answer. The sheet doesn't show it, on purpose.
- Use `notes` for anything odd.

**The report gives:**
- **Extraction agreement on format-valid outputs.** This is the extractor's accuracy, the number for the paper.
- **Strict-correct vs hand-correct.**
- **How many format failures still contain an answer a person can read.**
- **Lenient-correct vs hand-correct.**

**Result (Dec 2, labelled by Vivek):**

| Check | Result |
|---|---|
| Extraction agreement, format-valid outputs | **49/49** (95% Wilson CI 92.7–100%): GSM8K 19/19, Last Letter 15/15, Sports 15/15 |
| Strict-correct = hand-correct, format-valid outputs | 49/49 |
| Format failures where a person still finds an answer | 1/1 (Gemma, fenced JSON) |
| Lenient-correct = hand-correct, all 50 outputs | 50/50 |

One caveat for the paper. Row 11 (`llama31-8b/gsm8k/free_ra/gsm8k-0633`, answer written as `75 / 15 = 5`) agrees only because of the PR #14 rule, and that rule was written while this sheet was being built. Without it, agreement is 48/49.

## Error audit (PLAN.md, lane E)

We read failed outputs and code what went wrong, so the paper can say *why* accuracy drops, not only by how much. This is the "stratified audit of about 150 failures" from the M1 proposal.

**The sample** is fixed: seed 6180, from the primary analysis (main + top-up, frozen scorer, the 6 core conditions). Each stratum is spread evenly over the 4 models × 3 tasks.

| Stratum | Rows | A failure here is |
|---|---|---|
| `json_cost` | 48 | grammar-enforced JSON, reasoning first, wrong, where free text got the same item right |
| `order` | 48 | grammar-enforced JSON, answer first, wrong, where reasoning first got it right |
| `prompted` | 30 | JSON asked for in the prompt (no grammar), either order, wrong |
| `free_text` | 24 | free text, reasoning first, wrong (the baseline) |

Each of us gets 50 rows of our own plus **10 shared rows** that all three of us code. They're mixed in and not marked, and they give the agreement figure for the paper. So each sheet has 60 rows.

**Steps:**
1. `python scripts/error_audit.py sample` writes `results/scored/audit/error_audit_sheet_{ishan,pranav,vivek}.csv` and the key file. That folder is gitignored, because the sheets hold raw outputs. The sheets don't show the model.
2. Fill in `code`, `reaches_gold` and, if needed, `second_code` and `notes` for every row (Excel or Google Sheets). Keep the file name; it tells the script who coded it.
3. `python scripts/error_audit.py summarize --labels <the 3 filled sheets>` checks the codes, reports agreement on the shared rows and writes `error_audit.csv` and `error_audit_shared.csv` here (ids and codes, no output text), plus the counts by stratum and condition to `results/tables/main+topup/error_audit.csv`.

**Columns you read:** `task`, `format` (which condition), `question`, `gold` (the right answer), `scored_answer` (what the scorer took as the model's answer), `bucket` (`wrong`, `format_fail` or `truncated`), `finish_reason` (`length` means it hit the token cap) and `output` (the full model output).

**`code`: pick exactly one, using the first rule that applies:**

| Code | Use it when |
|---|---|
| `scorer_error` | The model's final answer is actually right and the scorer missed it, e.g. a format the extractor doesn't read. |
| `escaping` | The JSON broke or the text got mangled by characters inside a string: an unescaped `"`, a backslash, a raw newline, LaTeX. |
| `parse_failure` | The JSON is unusable for any other reason: wrapped in a code fence or prose, missing or extra keys, keys in the wrong order. Use it even if the answer inside is right. |
| `premature_commitment` | The answer is written before the reasoning (answer-first formats, or an early answer in free text) and that committed answer is wrong. Use it also when the output then loops, trying to reconcile the two answers, until it hits the token cap. |
| `truncation` | It hit the token cap for any other reason: endless working, a repetition loop, runaway whitespace. |
| `reasoning_error` | The reasoning comes first and is itself wrong: an arithmetic slip, a misread question, wrong letters, a wrong sports fact. |
| `other` | None of the above. Say what in `notes`. |

**`second_code`** (optional): another code from the same list if a second cause clearly contributed, e.g. `truncation` under `premature_commitment`. Leave it empty otherwise.

**`reaches_gold`: `yes` or `no`.** Does the output, anywhere (the reasoning included), arrive at the gold answer as its own result? A number that only appears in passing doesn't count. This measures how often a model works out the right answer but has already committed to a wrong one.

**`notes`:** anything odd, or a short quote that shows the cause.
