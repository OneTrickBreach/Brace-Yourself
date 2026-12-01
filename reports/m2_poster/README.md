# M2: poster + video

**Due Sunday Dec 6, 8pm ET** (Canvas brief, Dec 1). Internal deadline (charter: 48 h early): drafts by **Dec 4**. Owners are in [PLAN.md](../../PLAN.md), lane E.

## What to hand in

| | Requirement |
|---|---|
| **Poster** | PNG/JPG (PDF also accepted on Canvas), **landscape 40" × 27"**, ≥ 250 PPI, **< 15 MB**. Visual, minimal text. |
| **Video** | **< 4 min**, our own voices (**no AI-generated voice**). Shared by URL (unlisted YouTube, Google Drive or OneDrive), viewable without asking for access. |
| **Canvas** | Poster as the file; video URL as a submission comment. |
| **Showcase form** (MS Lists, one per team) | Project Title, TeamID (**Team 15**, Canvas groups), Team Members, Abstract (100–150 words), Poster image, Demo Video URL. To change it after submitting, email the course staff; don't submit twice. |
| **Async Q&A** | Each of us asks ≥ 1 meaningful question on ≥ 2 other teams' cards by **Fri Dec 11, 6pm**. We answer the questions on our card by **Mon Dec 14, 6pm**. |

The rubric covers organisation and flow, technical depth, progress, clear communication, visuals (charts, heatmaps), time management and Q&A engagement. Missing a requirement counts as late until it's fixed.

## Content (both poster and video)

The brief asks for three parts, plus an opening and next steps:
1. **Introduction & objectives.** The problem, why it matters, who benefits. Apps force LLM output into JSON, and the literature disagrees on whether that hurts reasoning. We separate the constraint, the field order and the field names.
2. **Methods, pipeline, progress.** The 3×2 grid plus controls, the 4 models, vLLM + XGrammar, scoring buckets. Include what works (screenshots welcome) and who did what.
3. **Results & future work.** First main-run figures (`results/figures/`), key insights, then the plan for the last week: what's left, who does it, and the risks.

Poster layout, from the course guide (`_archive/course-materials/M2/`, local only):
- A title band about 15% of the height, with names, Khoury College / Northeastern, and the logo.
- Then three columns: intro and background | method | results and conclusion.
- Headings 72–120 pt, body 24–36 pt, captions 18–24 pt, 2–3 colours (Northeastern palette).
- A QR code to the repo is a good idea.

The course templates are 48×36, 36×24 and 24×18 in, so whichever we use must be resized to 40×27.

## Abstract for the showcase form (draft, update the last sentence after the main runs)

> Applications increasingly force LLM outputs into JSON, and studies disagree on whether this hurts reasoning. We ask what the cost actually comes from: the output constraint, the order in which reasoning and answer are generated, or the meaning of the field names. Four open models (Qwen3-4B, Gemma-3-4B, Llama-3.1-8B, Phi-4-mini) solve GSM8K, Last Letter Concatenation and BIG-Bench Hard Sports Understanding in free text, prompted JSON and grammar-enforced JSON (vLLM + XGrammar), each with reasoning-first and answer-first field orders, plus answer-only, two-pass and neutral-key controls. Every output is classed as truncated, format failure, wrong or correct, so format failures are kept apart from reasoning errors. Early results on development items point to field order: answering first cuts GSM8K accuracy in every model (Qwen: 96% → 36%), while the cost of the JSON constraint itself ranges from none (Qwen, Phi) to 18 points (Llama).

The numbers are GSM8K train items (`results/benchmarks/`). Replace them with main-run numbers before submitting.
