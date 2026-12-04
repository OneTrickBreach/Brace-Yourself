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

**The poster (Dec 4):** [Brace_Yourself_M2_poster.pdf](Brace_Yourself_M2_poster.pdf) (vector, 40×27 in) and [Brace_Yourself_M2_poster.jpg](Brace_Yourself_M2_poster.jpg) (10,000×6,750 px, 250 PPI, 5 MB). It's built by [poster/build_poster.py](poster/build_poster.py), which reads every result number from `results/tables/`; the Khoury logo is the one in the course template.

Poster layout, from the course guide (`_archive/course-materials/M2/`, local only):
- A title band about 15% of the height, with names, Khoury College / Northeastern, and the logo.
- Then three columns: intro and background | method | results and conclusion.
- Headings 72–120 pt, body 24–36 pt, captions 18–24 pt, 2–3 colours (Northeastern palette).
- A QR code to the repo is a good idea.

The course templates are 48×36, 36×24 and 24×18 in, so whichever we use must be resized to 40×27.

## Video plan (updated Dec 2)

Steps:
1. Ishan makes the slides and the per-slide script. The deck is [Brace_Yourself_M2_video.pptx](Brace_Yourself_M2_video.pptx), with the script as each slide's speaker notes. It's built by [deck/build_deck.js](deck/build_deck.js) from the results tables and the script.
2. Headshots on slide 1: all three are in (Dec 3; Pranav's and Vivek's from their LinkedIn photos, cropped to leave out the #OpenToWork frame). The source photos stay in the gitignored `_archive/headshots/`.
3. Vivek records the voice-over over the slides.

The script, timed at about 3:40, is in [video_script.md](video_script.md) and in each slide's speaker notes. The 9 slides:

| # | Slide | ~Time | Content |
|---|---|---|---|
| 1 | Cover | 0:12 | Title, Team 15, **names + a headshot of each of us (required)**, who did what |
| 2 | The problem | 0:25 | JSON changes three things at once: constraint, order, field names |
| 3 | Design | 0:30 | 3 formats × 2 orders, answer-only / two-pass / neutral-key controls, 4 models, 3 tasks |
| 4 | Pipeline | 0:25 | Data → prompts → vLLM + XGrammar → strict scoring; the four buckets; the statistics |
| 5 | What works today | 0:25 | A real enforced output; 144/144 jobs; 35,160/35,160 valid with keys in order; extractor 49/49 |
| 6 | Result 1: order | 0:40 | GSM8K bar chart: answer-first falls to the answer-only floor or below; Last Letter 0%; the Qwen "rde" → "rntet" output; free text hides it (Qwen revises; first answer 28%) |
| 7 | Result 2: constraint + names | 0:35 | Per-task cost chart: within 2.4 points on GSM8K for 3 models, Last Letter up to −58; H2 holds for Gemma only (a cancellation); neutral names hurt reasoning-first on Last Letter; Gemma fences every prompted-JSON output |
| 8 | Plan for the last week | 0:30 | Robustness done Dec 3 (2,048 tokens, 3 sampled seeds: both results hold); still to do: 16-bit Llama on Colab, error audit, final stats, M3 paper. Owners, dates, risks |
| 9 | Takeaway | 0:10 | "If you need JSON, put the reasoning first." |

The repo is private, so the deck has no QR code.

## Abstract for the showcase form (148 words; revised after the Dec 2 review, robustness added Dec 3)

> Applications increasingly force LLM outputs into JSON, and studies disagree on whether this hurts reasoning. We ask whether the cost comes from the output constraint, the order of reasoning and answer, or the field names. Four open models (Qwen3-4B, Gemma-3-4B, Llama-3.1-8B, Phi-4-mini) solve GSM8K, Last Letter Concatenation and BIG-Bench Hard Sports Understanding in free text, prompted JSON and grammar-enforced JSON, each in both field orders, plus answer-only, two-pass and neutral-key controls. Scoring separates format failures and truncation from wrong answers. Field order dominates: answering first cuts enforced-JSON GSM8K accuracy from 54–92% to 9–27%, at or below the no-reasoning floor, and Last Letter to 0% in every model. With reasoning first, JSON stays within 2.4 points of free text on GSM8K for three models but costs Llama 27 points, and Last Letter costs up to 58. Order effects and Llama's JSON cost survive a doubled token budget and sampling.

Where the numbers come from (main + top-up, `results/tables/main+topup/`, frozen scorer):
- **Order:** `enforced_ra` vs `enforced_ar` vs `answer_only` in `accuracy_summary.csv`. Qwen and Gemma sit at the answer-only floor; Phi and Llama are about 3.5–3.9 points below it.
- **Constraint cost** (`enforced_ra` − `free_ra`, `accuracy_summary.csv`), in points:

  | | GSM8K | Last Letter | Sports | Pooled H2 (`h2_tost.csv`) |
  |---|---|---|---|---|
  | Qwen3-4B | −0.2 | −9.0 | −2.0 | −2.6 |
  | Gemma-3-4B | −2.4 | +7.2 | −1.6 | +0.05, the only one equivalent within ±2 |
  | Phi-4-mini | +0.1 | −23.0 | −2.0 | −5.8 |
  | Llama-3.1-8B | −27.1 | −58.2 | +1.2 | −31.2 |

  H2 ("equivalent for most models") holds for 1 of 4, and Gemma's pooled zero is a cancellation across tasks.
- **Neutral keys** (H3, `h3_order_interaction.csv`):
  - The interaction is small but nonzero for 3 models: 2–6 points against an order cost of 40–63.
  - On Last Letter it comes from neutral keys lowering *reasoning-first* (Gemma 27% → 11%), since answer-first is 0% either way.
  - See PLAN.md, "Dec 2 review".
- **Free-text answer-first** is scored on the model's last `Answer:`, which is often a revision (PLAN.md, "Dec 2 review"). Don't quote `free_ar` numbers without the first-answer column from `free_text_first_answer.csv`.
