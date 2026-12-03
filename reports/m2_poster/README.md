# M2: poster + video

**Due Sunday Dec 6, 8pm ET** (6pm Arizona; Canvas brief Dec 1, confirmed on Piazza @83 Dec 2). Internal deadline (charter: 48 h early): drafts by **Dec 4**. Owners are in [PLAN.md](../../PLAN.md), lane E.

## What to hand in

| | Requirement |
|---|---|
| **Poster** | PNG/JPG (PDF also accepted on Canvas), **landscape 40" × 27"**, ≥ 250 PPI, **< 15 MB**. Visual, minimal text. |
| **Video** | **3–4 min, under 4 min**. Real voices only (**no AI-generated voice**). Prof. Rad confirmed on Piazza (Dec 2): not every member has to speak, a camera is recommended but not required, and no live demo is needed (the form's "Demo Video" is now just "Video"). **Minimum: every member's name and headshot on the first slide.** We use one narrator (Vivek), no camera. Shared by URL (unlisted YouTube, Google Drive or OneDrive), viewable without asking for access. Still show what works: screenshots of the pipeline and its outputs in the slides. |
| **Canvas** | Poster as the file; video URL as a submission comment. |
| **Showcase form** (MS Lists, one per team) | Project Title, TeamID (**Team 15**, confirmed in the instructors' list, Piazza @83), Team Members, Abstract (100–150 words), Poster image, Video URL. To change it after submitting, email the course staff; don't submit twice. |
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

## Video plan (agreed Dec 1)

Steps:
1. Vivek makes the slides.
2. Ishan writes a script for each slide.
3. Vivek records the voice-over over the slides.

The slides need numbers, so the results slide waits for the scoring freeze; use a placeholder until then.

Aim for about 3:40 (20 seconds of slack under the 4-minute limit) and roughly 8 slides:

| # | Slide | ~Time | Content |
|---|---|---|---|
| 1 | Opening | 0:15 | Title, Team 15, **names + a headshot of each of us (required)** |
| 2 | Why it matters | 0:30 | Apps force LLM output into JSON. Does that hurt reasoning, and is it the format or the field order? |
| 3 | Questions + design | 0:35 | H1–H3. The 3×2 grid (free / prompted / enforced × R→A / A→R) plus answer-only, two-pass and neutral keys. 4 models, 3 tasks |
| 4 | Pipeline | 0:30 | vLLM + XGrammar (grammar-enforced JSON), strict scoring into truncated / format fail / wrong / correct |
| 5 | What's working | 0:30 | Screenshots: a run, an enforced JSON output, a key-order check. All main runs done: 4 models × 3 tasks |
| 6 | Results so far | 0:40 | Headline figure (stacked buckets), first H2/H3 numbers, the answer-first truncation finding, Gemma/Phi fencing JSON |
| 7 | Plan for the last week | 0:30 | Top-up + robustness, error audit (150 failures), M3 paper. Who does what, plus risks |
| 8 | Closing | 0:10 | One-line takeaway, repo QR |

The plan slide must name owners ("who's doing them" is in the brief). Team contributions go on the poster.

## Abstract for the showcase form (draft with main-run numbers, 148 words)

> Applications increasingly force LLM outputs into JSON, and studies disagree on whether this hurts reasoning. We ask what the cost actually comes from: the output constraint, the order in which reasoning and answer are generated, or the meaning of the field names. Four open models (Qwen3-4B, Gemma-3-4B, Llama-3.1-8B, Phi-4-mini) solve GSM8K, Last Letter Concatenation and BIG-Bench Hard Sports Understanding in free text, prompted JSON and grammar-enforced JSON (vLLM + XGrammar), each with reasoning-first and answer-first field orders, plus answer-only, two-pass and neutral-key controls. Every output is classed as truncated, format failure, wrong or correct, so format failures are kept apart from reasoning errors. Field order dominates: answering first cuts enforced-JSON GSM8K accuracy from 54–92% to 9–27% in every model and Last Letter to 0%, and neutral key names barely shrink this cost. With reasoning first, the constraint itself costs 0–6 points (Gemma, Qwen, Phi) but 31 for Llama.

Where the numbers come from:
- They are main + top-up results (`results/tables/main+topup/`), scored with the frozen scorer.
- **Order:** `enforced_ra` vs `enforced_ar` in `accuracy_summary.csv`.
- **Constraint cost:** H2, `enforced_ra` − `free_ra` pooled over the 3 tasks (`h2_tost.csv`):
  - Gemma +0.05 points, equivalent within ±2;
  - Qwen −2.6 points;
  - Phi −5.8 points;
  - Llama −31.2 points.
- **Neutral keys:** H3 (`h3_order_interaction.csv`). The answer-first cost is 2–6 points smaller with `field_a`/`field_b` keys than with the standard keys, against a cost of 40–63 points with the standard keys.
