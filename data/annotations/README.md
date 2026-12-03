# data/annotations/

Hand labels. Committed: they are small and needed to reproduce the paper.

| File | What | Written by |
|---|---|---|
| `extractor_check.csv` | The extractor check: 50 pilot outputs, hand label vs extractor | `scripts/extractor_check.py evaluate` |
| *(Dec 8–10)* error audit | 150 failures, coded by type (PLAN.md, lane E) | the team |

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
