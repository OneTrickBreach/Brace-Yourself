// Builds reports/m2_poster/Brace_Yourself_M2_video.pptx, the M2 video deck.
//
// Chart values come from results/tables/main+topup/accuracy_summary.csv, and each
// slide's speaker notes come from reports/m2_poster/video_script.md, so the deck
// can't drift from either.
// Headshots: _archive/headshots/<IB|PG|VI>.jpg (local only, never committed) or,
// when missing, the grey initials placeholder in this folder. In PowerPoint, right-click a
// placeholder > Change Picture to swap in a photo.
//
// Run from the repo root (needs Node and pptxgenjs 3.12, installed anywhere):
//   npm install --prefix <dir> pptxgenjs@3.12.0
//   NODE_PATH=<dir>/node_modules node reports/m2_poster/deck/build_deck.js
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "../../..");
const OUT = path.join(ROOT, "reports/m2_poster/Brace_Yourself_M2_video.pptx");

// ---------- data ----------
function readCsv(file) {
  const [head, ...lines] = fs.readFileSync(file, "utf8").trim().split(/\r?\n/);
  const cols = head.split(",");
  return lines.map((l) => Object.fromEntries(l.split(",").map((v, i) => [cols[i], v])));
}
const acc = {};
for (const r of readCsv(path.join(ROOT, "results/tables/main+topup/accuracy_summary.csv"))) {
  acc[`${r.model}|${r.task}|${r.condition}`] = 100 * Number(r.accuracy);
}
const get = (m, t, c) => {
  const v = acc[`${m}|${t}|${c}`];
  if (v === undefined) throw new Error(`missing ${m} ${t} ${c}`);
  return v;
};
const MODELS = [
  ["qwen3-4b", "Qwen3-4B"],
  ["gemma3-4b", "Gemma-3-4B"],
  ["phi4-mini", "Phi-4-mini"],
  ["llama31-8b", "Llama-3.1-8B"],
];
const TASKS = [
  ["gsm8k", "GSM8K"],
  ["last_letter", "Last Letter"],
  ["sports_understanding", "Sports"],
];

// Speaker notes: one row per slide in the script table, "[~0:12] text".
const notes = [];
for (const line of fs.readFileSync(path.join(ROOT, "reports/m2_poster/video_script.md"), "utf8").split(/\r?\n/)) {
  const m = line.match(/^\| (\d) \| [^|]+ \| ([\d:]+) \| (.+) \|$/);
  if (m) notes[Number(m[1]) - 1] = `[~${m[2]}] ${m[3].trim()}`;
}
if (notes.filter(Boolean).length !== 9) throw new Error(`expected 9 script rows, got ${notes.length}`);

// ---------- look ----------
const INK = "1A1A1A", INK2 = "444444", MUTED = "555555", FOOT = "6B6B6B";
const RED = "C8102E", CODEBG = "F3F3F3", RULE = "D4D4D4", HEAD = "EFEFEF";
const SERIES = ["257DE0", "F47230", "00B894", "F2A600"]; // validated categorical order
const FLOOR = "8C8C8C";
const L = 0.83, W = 11.67, TOP = 1.75; // left margin, content width, content top (inches)
const body = { fontFace: "Arial", color: INK };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.title = "Brace Yourself: M2 video";
pres.author = "Team 15 (CS6180)";
pres.theme = { headFontFace: "Arial", bodyFontFace: "Arial" };

pres.defineSlideMaster({
  title: "Cover",
  background: { color: "FFFFFF" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: L, y: 0.83, w: W, h: 0.8, fontSize: 36, bold: true, color: INK, fontFace: "Arial", margin: 0, valign: "top", align: "left" }, text: "" } },
    { placeholder: { options: { name: "subtitle", type: "body", x: L, y: 1.75, w: 10.4, h: 0.9, fontSize: 20, color: "333333", fontFace: "Arial", margin: 0, valign: "top", align: "left" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "Title only",
  background: { color: "FFFFFF" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: L, y: 0.55, w: W, h: 1.0, fontSize: 28, bold: true, color: INK, fontFace: "Arial", margin: 0, valign: "top", align: "left" }, text: "" } },
    { text: { text: "CS6180 · Team 15 · Brace Yourself", options: { x: L, y: 6.94, w: 6, h: 0.3, fontSize: 12, color: FOOT, fontFace: "Arial", margin: 0, valign: "top" } } },
  ],
  slideNumber: { x: 11.9, y: 6.94, w: 0.6, h: 0.3, fontSize: 12, color: FOOT, fontFace: "Arial", align: "right", margin: 0 },
});

const tb = (o) => ({ isTextBox: true, margin: 0, valign: "top", ...body, ...o });
function bullets(slide, items, o) {
  const runs = [];
  items.forEach((it, i) => {
    const level = it.level || 0;
    const parts = Array.isArray(it.text) ? it.text : [{ text: it.text }];
    parts.forEach((p, j) => {
      const last = j === parts.length - 1;
      runs.push({
        text: p.text,
        options: {
          ...(j === 0 ? { bullet: { indent: 18 }, indentLevel: level, paraSpaceBefore: i === 0 ? 0 : 9 } : {}),
          ...(p.bold ? { bold: true } : {}),
          ...(p.soft ? { softBreakBefore: true } : {}),
          ...(last && i < items.length - 1 ? { breakLine: true } : {}),
        },
      });
    });
  });
  slide.addText(runs, tb({ fontSize: 16, ...o }));
}
function codeBox(slide, lines, o) {
  // lines: [text] or [{text, hl}]; hl lines are red.
  const runs = lines.map((l, i) => {
    const t = typeof l === "string" ? { text: l } : l;
    return { text: t.text, options: { color: t.hl ? RED : INK, breakLine: i < lines.length - 1 } };
  });
  slide.addText(runs, {
    isTextBox: true, fontFace: "Consolas", fontSize: 12, color: INK, valign: "top",
    fill: { color: CODEBG }, line: { color: RULE, width: 0.75 }, margin: [10, 10, 8, 8], ...o,
  });
}
const label = (slide, text, o) => slide.addText(text, tb({ fontSize: 12, bold: true, color: INK2, ...o }));
const cap = (slide, text, o) => slide.addText(text, tb({ fontSize: 12, color: MUTED, ...o }));
const chartText = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", titleFontFace: "+mn-lt" };

// ---------- 1 cover ----------
pres.addSection({ title: "Who we are and the question we ask" });
let s = pres.addSlide({ masterName: "Cover", sectionTitle: "Who we are and the question we ask" });
s.addText("Brace Yourself", { placeholder: "title" });
s.addText("Is the JSON “tax” on LLM reasoning paid by the format, or by the field order?", { placeholder: "subtitle" });
const people = [
  ["IB", "Ishan Biswas", "Generation harness (vLLM + XGrammar), all runs"],
  ["PG", "Pranav Gupta", "Last Letter data, answer extraction, scoring"],
  ["VI", "Vivek Gopalakrishnan Iyer", "GSM8K and Sports data, prompts, statistics"],
];
people.forEach(([ini, name, role], i) => {
  const x = L + i * 3.83;
  const photo = path.join(ROOT, "_archive/headshots", `${ini}.jpg`);
  const img = fs.existsSync(photo) ? photo : path.join(__dirname, `placeholder_${ini}.png`);
  s.addImage({ path: img, x, y: 3.0, w: 1.25, h: 1.25, rounding: true, altText: `Headshot of ${name}`, objectName: `Headshot ${ini}` });
  // Thin ring, so a photo with a white background still reads as a circle.
  s.addShape(pres.shapes.OVAL, { x, y: 3.0, w: 1.25, h: 1.25, line: { color: "BDBDBD", width: 1 }, objectName: `Ring ${ini}` });
  s.addText(name, tb({ x, y: 4.42, w: 3.6, h: 0.35, fontSize: 16, bold: true, objectName: `Name ${ini}` }));
  s.addText(role, tb({ x, y: 4.8, w: 3.6, h: 0.5, fontSize: 12, color: MUTED, objectName: `Role ${ini}` }));
});
s.addText(
  [
    { text: "CS6180 Generative AI, Fall 2026 · Team 15", options: { breakLine: true } },
    { text: "Khoury College of Computer Sciences, Northeastern University" },
  ],
  tb({ x: L, y: 6.3, w: W, h: 0.7, fontSize: 12, color: INK2, lineSpacingMultiple: 1.3 })
);
s.addNotes(notes[0]);

// ---------- 2 problem ----------
pres.addSection({ title: "Why JSON might cost accuracy" });
s = pres.addSlide({ masterName: "Title only", sectionTitle: "Why JSON might cost accuracy" });
s.addText("Apps force LLM output into JSON. Does that hurt reasoning?", { placeholder: "title" });
bullets(s, [
  { text: "Structured output is now routine: APIs, agents, tool calls" },
  { text: "Published results disagree on whether JSON costs accuracy" },
  { text: "A JSON format changes three things at once:" },
  { text: "a grammar constrains every token", level: 1 },
  { text: "the field order decides if reasoning comes first", level: 1 },
  { text: "key names like “reasoning” may cue the model", level: 1 },
  { text: "We vary each of the three separately" },
], { x: L, y: TOP, w: 6.9, h: 4.6 });
const cx = 8.16, cw = 4.34;
[["Reasoning first (R→A)", '{"reasoning": "…", "answer": "…"}'], ["Answer first (A→R)", '{"answer": "…", "reasoning": "…"}'], ["Neutral keys", '{"field_a": "…", "field_b": "…"}']].forEach(([h, c], i) => {
  const y = TOP + i * 1.0;
  label(s, h, { x: cx, y, w: cw, h: 0.3 });
  codeBox(s, [c], { x: cx, y: y + 0.32, w: cw, h: 0.45 });
});
cap(s, "With enforced JSON, a grammar makes the model emit the keys in exactly this order.", { x: cx, y: TOP + 3.05, w: cw, h: 0.6 });
s.addNotes(notes[1]);

// ---------- 3 design ----------
s = pres.addSlide({ masterName: "Title only", sectionTitle: "Why JSON might cost accuracy" });
s.addText("We cross 3 formats with 2 orders, plus 3 controls", { placeholder: "title" });
const th = (t) => ({ text: t, options: { bold: true, fill: { color: HEAD } } });
s.addTable(
  [
    [th("Format"), th("Reasoning → answer"), th("Answer → reasoning")],
    ["Free text", "free_ra", "free_ar"],
    ["Prompted JSON", "prompted_ra", "prompted_ar"],
    ["Enforced JSON (grammar)", "enforced_ra", "enforced_ar"],
  ],
  { x: L, y: TOP, w: 7.22, colW: [2.62, 2.3, 2.3], fontFace: "Arial", fontSize: 14, color: INK, border: { type: "solid", pt: 0.75, color: RULE }, margin: [0.08, 0.12, 0.08, 0.12], rowH: 0.48 }
);
bullets(s, [
  { text: [{ text: "Answer-only: ", bold: true }, { text: "no reasoning field at all (the floor)" }] },
  { text: [{ text: "Two-pass: ", bold: true }, { text: "reason in free text, then format as JSON" }] },
  { text: [{ text: "Neutral keys: ", bold: true }, { text: "field_a / field_b instead of reasoning / answer" }] },
], { x: L, y: 4.15, w: 7.22, h: 1.8 });
const rx = 8.44, rw = 4.06;
s.addText("Models", tb({ x: rx, y: TOP, w: rw, h: 0.35, fontSize: 16, bold: true }));
s.addText("Qwen3-4B, Gemma-3-4B, Llama-3.1-8B (4-bit AWQ), Phi-4-mini", tb({ x: rx, y: TOP + 0.4, w: rw, h: 0.8, fontSize: 16 }));
s.addText("Tasks (test sets)", tb({ x: rx, y: TOP + 1.5, w: rw, h: 0.35, fontSize: 16, bold: true }));
s.addText(
  [
    { text: "GSM8K math: 1,319", options: { breakLine: true } },
    { text: "Last Letter Concatenation: 500", options: { breakLine: true } },
    { text: "BIG-Bench Hard Sports: 248" },
  ],
  tb({ x: rx, y: TOP + 1.9, w: rw, h: 1.2, fontSize: 16, lineSpacingMultiple: 1.2 })
);
s.addNotes(notes[2]);

// ---------- 4 pipeline ----------
pres.addSection({ title: "The pipeline and what works today" });
s = pres.addSlide({ masterName: "Title only", sectionTitle: "The pipeline and what works today" });
s.addText("One pipeline produces all 70,144 scored outputs", { placeholder: "title" });
const boxes = [
  ["Data", "2,067 test items from GSM8K, Last Letter and Sports"],
  ["Prompts", "One template set, frozen before the main runs"],
  ["Generation", "vLLM + XGrammar, greedy decoding, 1,024-token cap, one 12 GB laptop GPU"],
  ["Scoring", "Strict JSON parse and schema check, one shared answer extractor"],
];
boxes.forEach(([t, d], i) => {
  const x = L + i * 3.01;
  s.addText(
    [
      { text: t, options: { bold: true, fontSize: 16, color: INK, breakLine: true } },
      { text: d, options: { fontSize: 12, color: INK2, paraSpaceBefore: 6 } },
    ],
    { isTextBox: true, x, y: 1.85, w: 2.5, h: 1.35, fontFace: "Arial", valign: "top", margin: [11, 11, 11, 11], line: { color: "8C8C8C", width: 1.5 }, fill: { color: "FFFFFF" }, objectName: `Step ${t}` }
  );
  if (i < boxes.length - 1) {
    s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 2.6, y: 2.42, w: 0.31, h: 0.2, fill: { color: "8C8C8C" }, line: { color: "8C8C8C", width: 0 }, objectName: `Arrow ${i + 1}` });
  }
});
bullets(s, [
  { text: [{ text: "Each output gets exactly one label, checked in this order:" }, { text: "truncated → format failure → wrong → correct", bold: true, soft: true }] },
  { text: "So a broken JSON object is never counted as a reasoning error" },
  { text: "Statistics: TOST equivalence test (±2 points), McNemar with Holm correction, bootstrap intervals" },
], { x: L, y: 3.65, w: W, h: 2.4 });
s.addNotes(notes[3]);

// ---------- 5 working ----------
s = pres.addSlide({ masterName: "Title only", sectionTitle: "The pipeline and what works today" });
s.addText("All runs are finished and every check passes", { placeholder: "title" });
bullets(s, [
  { text: "144 of 144 generation jobs complete, including all 1,319 GSM8K test questions" },
  { text: "35,160 of 35,160 finished grammar-constrained outputs are valid JSON with keys in the requested order" },
  { text: "Scorer checked against blind hand labels on 50 pilot outputs: 49 of 49 format-valid outputs agree" },
  { text: "Scoring was frozen before anyone looked at main-run accuracy" },
], { x: L, y: TOP, w: 5.56, h: 4.6 });
label(s, "A real enforced-JSON output (Qwen3-4B, GSM8K, reasoning first)", { x: 6.78, y: TOP, w: 5.72, h: 0.3 });
codeBox(s, [
  '{"reasoning": "In the first month, the program had',
  "60 downloads. … three times the first month:",
  "3 × 60 = 180 downloads. … 70% of the second",
  "month's downloads remain: 0.70 × 180 = 126",
  "downloads. Total downloads over the three",
  'months: 60 + 180 + 126 = 366.",',
  { text: '"answer": "366"}', hl: true },
], { x: 6.78, y: TOP + 0.38, w: 5.72, h: 1.6 });
s.addNotes(notes[4]);

// ---------- 6 order ----------
pres.addSection({ title: "Results" });
s = pres.addSlide({ masterName: "Title only", sectionTitle: "Results" });
s.addText("Answering first drops GSM8K accuracy to the no-reasoning floor or below", { placeholder: "title" });
s.addChart(
  pres.charts.BAR,
  [
    { name: "Reasoning first", labels: MODELS.map((m) => m[1]), values: MODELS.map(([m]) => get(m, "gsm8k", "enforced_ra")) },
    { name: "Answer first", labels: MODELS.map((m) => m[1]), values: MODELS.map(([m]) => get(m, "gsm8k", "enforced_ar")) },
    { name: "Answer-only floor (no reasoning)", labels: MODELS.map((m) => m[1]), values: MODELS.map(([m]) => get(m, "gsm8k", "answer_only")) },
  ],
  {
    x: L, y: TOP, w: 7.5, h: 4.75, barDir: "col", barGrouping: "clustered", barGapWidthPct: 60, barOverlapPct: -6,
    chartColors: [SERIES[0], SERIES[1], FLOOR],
    showTitle: true, title: "GSM8K accuracy (%), grammar-enforced JSON, 1,319 items per model", titleFontSize: 12, titleColor: INK2,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", dataLabelFontSize: 10, dataLabelColor: INK,
    valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 25, valAxisLabelFontSize: 10, valAxisLabelColor: MUTED,
    valGridLine: { color: "E6E6E6", size: 0.75 }, catGridLine: { style: "none" },
    catAxisLabelFontSize: 12, catAxisLabelColor: INK, catAxisLineShow: true,
    showLegend: true, legendPos: "b", legendFontSize: 11, legendColor: INK,
    altText: "Bar chart of GSM8K accuracy with grammar-enforced JSON: reasoning first, answer first, and the answer-only floor for each model.",
    ...chartText,
  }
);
const ox = 8.72, ow = 3.78;
s.addText("Last Letter, answer-first JSON: 0% for all four models", tb({ x: ox, y: TOP, w: ow, h: 0.75, fontSize: 16, bold: true }));
label(s, "Qwen3-4B, a real output", { x: ox, y: TOP + 0.85, w: ow, h: 0.3 });
codeBox(s, [
  { text: '{"answer": "rde",', hl: true },
  '"reasoning": "… the last letters',
  "are: r, n, t, e, t. … the correct",
  "answer is 'rntet'.\"}",
], { x: ox, y: TOP + 1.18, w: ow, h: 1.08 });
cap(s, "The model commits to an answer, then reasons its way to the right one after the answer is already written.", { x: ox, y: TOP + 2.45, w: ow, h: 0.75 });
s.addText(
  [
    { text: "Free text hides this: ", options: { bold: true, color: INK } },
    { text: "Qwen often writes a second “Answer:” after its reasoning (nearly half of its GSM8K outputs). Scored on its first answer it gets 28%, not 74%." },
  ],
  tb({ x: ox, y: TOP + 3.32, w: ow, h: 1.2, fontSize: 12, color: MUTED })
);
s.addNotes(notes[5]);

// ---------- 7 constraint ----------
s = pres.addSlide({ masterName: "Title only", sectionTitle: "Results" });
s.addText("With reasoning first, JSON is close to free text on GSM8K but costly on Last Letter", { placeholder: "title" });
s.addChart(
  pres.charts.BAR,
  MODELS.map(([m, name]) => ({
    name,
    labels: TASKS.map((t) => t[1]),
    values: TASKS.map(([t]) => get(m, t, "enforced_ra") - get(m, t, "free_ra")),
  })),
  {
    x: L, y: TOP, w: 7.36, h: 4.2, barDir: "col", barGrouping: "clustered", barGapWidthPct: 70, barOverlapPct: -6,
    chartColors: SERIES,
    showTitle: true, title: "Enforced JSON minus free text, reasoning first (points)", titleFontSize: 12, titleColor: INK2,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "+0.0;-0.0;0.0", dataLabelFontSize: 10, dataLabelColor: INK,
    valAxisMinVal: -60, valAxisMaxVal: 10, valAxisMajorUnit: 10, valAxisLabelFontSize: 10, valAxisLabelColor: MUTED,
    valGridLine: { color: "E6E6E6", size: 0.75 }, catGridLine: { style: "none" },
    catAxisLabelFontSize: 12, catAxisLabelColor: INK, catAxisLabelPos: "low",
    showLegend: true, legendPos: "b", legendFontSize: 11, legendColor: INK,
    altText: "Grouped bar chart of enforced JSON minus free-text accuracy with reasoning first, per task and model.",
    ...chartText,
  }
);
cap(s, "GSM8K 1,319, Last Letter 500, Sports 248 items per model. The pre-registered equivalence margin is ±2 points.", { x: L, y: TOP + 4.3, w: 7.36, h: 0.45 });
bullets(s, [
  { text: [{ text: "H2, pooled over tasks (±2 points): ", bold: true }, { text: "equivalent only for Gemma, and only because its GSM8K loss and Last Letter gain cancel. Not supported for 3 of 4 models." }] },
  { text: [{ text: "H3, key names: ", bold: true }, { text: "field_a / field_b barely move the answer-first penalty on GSM8K (−3 to +5 points), but lower reasoning-first on Last Letter (Gemma 27% → 11%)." }] },
  { text: [{ text: "No grammar: ", bold: true }, { text: "Gemma wraps every prompted-JSON output in ```json fences, so strict parsing rejects all of them. Lenient scoring recovers 86% on GSM8K." }] },
], { x: 8.58, y: TOP, w: 3.92, h: 4.75, fontSize: 14 });
s.addNotes(notes[6]);

// ---------- 8 plan ----------
pres.addSection({ title: "Plan for the last week and the takeaway" });
s = pres.addSlide({ masterName: "Title only", sectionTitle: "Plan for the last week and the takeaway" });
s.addText("Remaining work until the final report (Dec 14)", { placeholder: "title" });
s.addText(
  [
    { text: "Done Dec 3: ", options: { bold: true } },
    { text: "reruns on 300 GSM8K items with a 2,048-token cap and 3 sampled seeds (T = 0.7). Answer-first JSON stays at or below the floor in every check; Llama’s reasoning-first JSON cost stays at 25–33 points." },
  ],
  tb({ x: L, y: TOP - 0.15, w: W, h: 0.75, fontSize: 14 })
);
s.addTable(
  [
    [th("Task"), th("Owner"), th("When")],
    ["Last robustness check: Llama at 16-bit (vs 4-bit) on the same 300 items, on Colab", "Ishan", "Dec 4–8"],
    ["Error audit: 150 failures coded by cause (early commitment, truncation, fences, reasoning)", "All three", "Dec 8–10"],
    ["Final statistics and figures: mixed-effects model, task moderation on Sports (H4)", "Vivek", "Dec 8–10"],
    ["Paper (NeurIPS format): intro (Pranav), method (Vivek), results (Ishan)", "All three", "Dec 14"],
  ],
  { x: L, y: TOP + 0.8, w: W, colW: [8.07, 1.8, 1.8], fontFace: "Arial", fontSize: 14, color: INK, border: { type: "solid", pt: 0.75, color: RULE }, margin: [0.08, 0.12, 0.08, 0.12], rowH: 0.42 }
);
s.addText("Risks", tb({ x: L, y: 5.0, w: W, h: 0.35, fontSize: 16, bold: true }));
bullets(s, [
  { text: "16-bit Llama needs a Colab L4 or A100; without one, it becomes a stated limitation" },
  { text: "Greedy vLLM decoding varies by about ±1% between runs" },
], { x: L, y: 5.4, w: W, h: 1.2 });
s.addNotes(notes[7]);

// ---------- 9 close ----------
s = pres.addSlide({ masterName: "Title only", sectionTitle: "Plan for the last week and the takeaway" });
s.addText("Takeaway: if you need JSON, put the reasoning first", { placeholder: "title" });
bullets(s, [
  { text: "Field order is the big effect: answer-first JSON lands at or below the no-reasoning floor" },
  { text: "With reasoning first, JSON is close to free text on GSM8K for three models, but Last Letter costs up to 58 points" },
  { text: "Key names matter far less than order, though not zero" },
], { x: L, y: TOP + 0.1, w: 10.4, h: 2.6, fontSize: 18 });
label(s, "The order to use", { x: L, y: 4.05, w: 6, h: 0.3 });
codeBox(s, [{ text: '{"reasoning": "…", "answer": "…"}' }], { x: L, y: 4.38, w: 4.34, h: 0.45 });
s.addText("Thank you! Questions are welcome on our showcase card.", tb({ x: L, y: 5.45, w: W, h: 0.4, fontSize: 16 }));
s.addText("Ishan Biswas · Pranav Gupta · Vivek Gopalakrishnan Iyer", tb({ x: L, y: 5.9, w: W, h: 0.35, fontSize: 12, color: INK2 }));
s.addNotes(notes[8]);

// Write without the zip's folder entries: they stop some cloud services opening the file.
(async () => {
  const JSZip = require("jszip"); // pptxgenjs dependency
  const src = await JSZip.loadAsync(await pres.write({ outputType: "nodebuffer" }));
  const out = new JSZip(); // copy files only; remove() on a folder would delete its contents too
  for (const [name, entry] of Object.entries(src.files)) {
    if (!entry.dir) out.file(name, await entry.async("nodebuffer"), { createFolders: false });
  }
  fs.writeFileSync(OUT, await out.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
  console.log("wrote", OUT);
})();
