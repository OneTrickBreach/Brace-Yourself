# M2 video script (voice-over, ~3:30)

One narrator (Vivek) reads this over the slides; no camera. The same text is in each slide's speaker notes in [the deck](Brace_Yourself_M2_video.pptx).

- About 540 words: 3:37 at 150 words a minute, 3:52 at 140, under the 4:00 limit either way.
- Numbers come from `results/tables/main+topup/` (frozen scorer, Dec 2), revised after the Dec 2 review (PLAN.md). Slide 8's robustness numbers come from `results/tables/robustness/` (Dec 3).

| # | Slide | Time | Script |
|---|---|---|---|
| 1 | Cover: title, Team 15, names + headshots | 0:12 | Hi, we’re Team 15: Ishan Biswas, Pranav Gupta and Vivek Gopalakrishnan Iyer. Our project is Brace Yourself. When a language model has to answer in JSON, what actually costs it accuracy? |
| 2 | The problem | 0:25 | Apps increasingly force model output into JSON. Published studies disagree on whether that hurts reasoning. The catch is that a JSON format changes three things at once: a grammar constrains every token, the fields fix whether the reasoning comes before or after the answer, and the key names themselves can cue the model. We pull these three apart. |
| 3 | Design | 0:30 | We cross three formats (free text, JSON requested in the prompt, and JSON enforced by a grammar) with two orders: reasoning then answer, or answer then reasoning. Three controls: answer-only as a no-reasoning floor, two-pass, and neutral keys, field A and field B. Four open models, three tasks: GSM8K math, Last Letter, and BIG-Bench Sports. |
| 4 | Pipeline | 0:25 | Everything runs through one harness: vLLM, with XGrammar for enforced JSON, greedy decoding and a 1,024-token budget, on a single 12-gigabyte laptop GPU. Each of the 70,144 scored outputs lands in exactly one bucket: truncated, format failure, wrong, or correct. So a broken JSON object is never counted as a reasoning error. For statistics we use TOST equivalence tests, McNemar with Holm correction, and bootstrap intervals. |
| 5 | What works today | 0:25 | What works today: every generation run is complete, 144 jobs, including the full 1,319-question GSM8K test set. Every grammar-constrained output that finished is valid JSON, with its keys in the order we asked for. And before looking at any main results, we froze the scorer and checked it against blind hand labels: 49 out of 49 agreed. |
| 6 | Result 1: order | 0:40 | Result one: order. With enforced JSON and reasoning first, GSM8K accuracy is 54 to 92 percent. Put the answer first and it drops to 9 to 27 percent, at or below the answer-only floor, the grey bar. On Last Letter, answer-first JSON scores zero for all four models. On the right is why: Qwen commits to “rde”, then reasons its way to the correct “rntet”, but the answer field is already written. Free text hides this: Qwen often writes a second answer after its reasoning, and on its first answer it scores only 28 percent. |
| 7 | Result 2: constraint and names | 0:35 | Result two: the constraint itself, with reasoning first. On GSM8K, enforced JSON stays within about two points of free text for Qwen, Gemma and Phi, while Llama loses 27. Last Letter is harsher: Phi loses 23 points and Llama 58. So our pre-registered equivalence test passes only for Gemma, and only because its loss and gain cancel across tasks. Renaming the keys barely changes the answer-first penalty, but it does hurt reasoning-first on Last Letter. |
| 8 | Plan for the last week | 0:30 | For the last week. We already reran 300 GSM8K items with a doubled token budget and three sampled seeds. Both results hold: answer-first JSON stays at or below the no-reasoning floor, and Llama still loses 25 to 33 points to the grammar. Next, Ishan runs Llama at 16-bit on Colab, all three of us audit 150 failures, Vivek finishes the statistics and figures, and we split the paper three ways. The main risk is Colab time; without it, 16-bit Llama becomes a stated limitation. |
| 9 | Takeaway | 0:10 | The takeaway: if you need JSON, put the reasoning first. Field order costs far more than the format. Thanks for watching. |

## Recording tips

- **Timing:** read at a normal pace and time the first take. Over 3:55 means trimming slide 3 or 7 first.
- **Setup:** open [the deck](Brace_Yourself_M2_video.pptx) in PowerPoint and use Slide Show > Record (it keeps the notes in Presenter View), or present full screen and record the screen plus your microphone with OBS.
- **Upload:** unlisted YouTube, or Drive/OneDrive with "anyone with the link can view".
