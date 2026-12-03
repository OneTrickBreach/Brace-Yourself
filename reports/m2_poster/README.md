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

## Video plan (updated Dec 2)

Steps:
1. Ishan makes the slides and the per-slide script. The deck is a Claude Slides artifact, shared from its Share menu; it downloads as .pptx or PDF.
2. Ishan adds the three headshots to slide 1.
3. Vivek records the voice-over over the slides.

The script, timed at about 3:30, is in [video_script.md](video_script.md) and in each slide's speaker notes. The 9 slides:

| # | Slide | ~Time | Content |
|---|---|---|---|
| 1 | Cover | 0:12 | Title, Team 15, **names + a headshot of each of us (required)**, who did what |
| 2 | The problem | 0:25 | JSON changes three things at once: constraint, order, field names |
| 3 | Design | 0:30 | 3 formats × 2 orders, answer-only / two-pass / neutral-key controls, 4 models, 3 tasks |
| 4 | Pipeline | 0:25 | Data → prompts → vLLM + XGrammar → strict scoring; the four buckets; the statistics |
| 5 | What works today | 0:25 | A real enforced output; 144/144 jobs; 35,160/35,160 valid with keys in order; extractor 49/49 |
| 6 | Result 1: order | 0:35 | GSM8K bar chart: answer-first falls to the answer-only floor; Last Letter 0%; the Qwen "rde" → "rntet" output |
| 7 | Result 2: constraint + names | 0:35 | H2 interval plot (Gemma 0, Qwen −2.6, Phi −5.8, Llama −31.2); neutral keys shrink the order cost by only 2–6 pts; Gemma fences 98.5% of prompted JSON |
| 8 | Plan for the last week | 0:30 | Robustness reruns, error audit, final stats, M3 paper: owners, dates, risks |
| 9 | Takeaway | 0:10 | "If you need JSON, put the reasoning first." |

The repo is private, so the deck has no QR code.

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
