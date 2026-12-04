"""Build the M2 poster (40 x 27 in, landscape) as a PDF, plus a 250-PPI JPG.

Every result number on the poster is read from the committed tables in results/tables/,
so the poster can't drift from the analysis. The few counts not in a table (jobs,
scored outputs, key-order checks, extractor agreement) are the ones recorded in PLAN.md.

    python reports/m2_poster/poster/build_poster.py

Needs pandas, Google Chrome (set CHROME if it isn't at the default Windows path) and
pdftoppm (Poppler, or MiKTeX's copy) on PATH for the JPG. Writes:
    reports/m2_poster/Brace_Yourself_M2_poster.pdf   (vector, 40 x 27 in)
    reports/m2_poster/Brace_Yourself_M2_poster.jpg   (10,000 x 6,750 px, < 15 MB)
The Khoury College logo is the one supplied in the course poster template.
"""

# ruff: noqa: E501  (the CSS and HTML templates below are clearer unwrapped)
from __future__ import annotations

import base64
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TABLES = ROOT / "results" / "tables"
OUT_PDF = ROOT / "reports" / "m2_poster" / "Brace_Yourself_M2_poster.pdf"
OUT_JPG = OUT_PDF.with_suffix(".jpg")
CHROME = os.environ.get("CHROME", r"C:\Program Files\Google\Chrome\Application\chrome.exe")

NAVY, RED, BLUE, GREY = "#0E2240", "#C8102E", "#2B5CAA", "#9AA1AB"
INK, MUTED, PANEL, RULE = "#1B1F24", "#4A525C", "#F1F3F6", "#D9DEE5"

MODELS = [("qwen3-4b", "Qwen3-4B"), ("gemma3-4b", "Gemma-3-4B"),
          ("phi4-mini", "Phi-4-mini"), ("llama31-8b", "Llama-3.1-8B")]
TASKS = [("gsm8k", "GSM8K"), ("last_letter", "Last Letter"), ("sports_understanding", "Sports")]

# Counts recorded in PLAN.md (not in a results table).
N_SCORED, N_JOBS, N_KEY_ORDER, EXTRACTOR = "70,144", "144 / 144", "35,160 / 35,160", "49 / 49"


# ---------------------------------------------------------------- numbers
def load_numbers() -> dict:
    acc = pd.read_csv(TABLES / "main+topup" / "accuracy_summary.csv")
    a = {(r.model, r.task, r.condition): 100 * r.accuracy for r in acc.itertuples()}

    def rng(vals, fmt="{:.0f}"):
        lo, hi = min(vals), max(vals)
        return f"{fmt.format(lo)}–{fmt.format(hi)}"

    order_gsm = [a[m, "gsm8k", "enforced_ra"] - a[m, "gsm8k", "enforced_ar"] for m, _ in MODELS]
    order_sports = [a[m, "sports_understanding", "enforced_ra"] - a[m, "sports_understanding", "enforced_ar"]
                    for m, _ in MODELS]
    ll_ar = [a[m, "last_letter", "enforced_ar"] for m, _ in MODELS]
    assert max(ll_ar) == 0, "Last Letter answer-first is no longer 0% for every model"

    h2 = pd.read_csv(TABLES / "main+topup" / "h2_tost.csv")
    equiv = h2[h2.equivalent]
    assert list(equiv.model) == ["gemma3-4b"], "H2 text assumes only Gemma is equivalent"

    h3 = pd.read_csv(TABLES / "main+topup" / "h3_order_interaction.csv")
    h3_excl = int(((h3.ci_low > 0) | (h3.ci_high < 0)).sum())

    first = pd.read_csv(TABLES / "main+topup" / "free_text_first_answer.csv")
    q = first[(first.model == "qwen3-4b") & (first.task == "gsm8k") & (first.condition == "free_ar")].iloc[0]

    eff = pd.read_csv(TABLES / "robustness" / "effects.csv")
    checks = eff[~eff.check.str.startswith("main")]
    llama_cost = checks[checks.model == "llama31-8b"].constraint_ra

    return {
        "a": a,
        "ra_range": rng([a[m, "gsm8k", "enforced_ra"] for m, _ in MODELS]),
        "ar_range": rng([a[m, "gsm8k", "enforced_ar"] for m, _ in MODELS]),
        "order_gsm": rng(order_gsm),
        "order_sports": rng(order_sports),
        "h3_inter": rng(100 * h3.interaction, "{:.0f}"),
        "h3_order": rng(-100 * h3.standard_order_effect),
        "h3_excl": h3_excl,
        "q_first": f"{100 * q.accuracy_first:.0f}",
        "q_final": f"{100 * q.accuracy_final:.0f}",
        "rob_order": rng(-checks.order_enforced),
        "rob_llama": rng(-llama_cost),
    }


# ---------------------------------------------------------------- pieces
def bar_chart(a: dict) -> str:
    """GSM8K accuracy with enforced JSON: reasoning first, answer first, answer-only floor."""
    w, h = 878, 392                      # viewBox units = points (12.2 x 5.4 in)
    left, right, top, bottom = 64, 870, 72, 328
    series = [("enforced_ra", "Reasoning first", BLUE), ("enforced_ar", "Answer first", RED),
              ("answer_only", "Answer-only floor (no reasoning)", GREY)]
    y = lambda v: bottom - (bottom - top) * v / 100  # noqa: E731
    out = [f'<svg viewBox="0 0 {w} {h}" width="12.2in" height="{h / 72:.3f}in" '
           f'font-family="Segoe UI, Arial, sans-serif" role="img" '
           f'aria-label="GSM8K accuracy with grammar-enforced JSON by model and field order">']
    for t in (0, 25, 50, 75, 100):
        out.append(f'<line x1="{left}" x2="{right}" y1="{y(t):.1f}" y2="{y(t):.1f}" '
                   f'stroke="{"#9AA1AB" if t == 0 else "#E3E7EC"}" stroke-width="{1.5 if t == 0 else 1}"/>')
        out.append(f'<text x="{left - 10}" y="{y(t) + 6:.1f}" font-size="17" fill="{MUTED}" '
                   f'text-anchor="end">{t}%</text>')
    lx = left
    for _, name, col in series:          # legend
        out.append(f'<rect x="{lx}" y="14" width="20" height="20" rx="3" fill="{col}"/>')
        out.append(f'<text x="{lx + 28}" y="31" font-size="21" fill="{INK}">{name}</text>')
        lx += 28 + 11.2 * len(name) + 34
    gw = (right - left) / len(MODELS)
    bw, gap = 54, 5
    for i, (m, label) in enumerate(MODELS):
        x0 = left + i * gw + (gw - (3 * bw + 2 * gap)) / 2
        for j, (cond, _, col) in enumerate(series):
            v = a[m, "gsm8k", cond]
            x = x0 + j * (bw + gap)
            out.append(f'<rect x="{x:.1f}" y="{y(v):.1f}" width="{bw}" height="{bottom - y(v):.1f}" '
                       f'rx="3" fill="{col}"/>')
            out.append(f'<text x="{x + bw / 2:.1f}" y="{y(v) - 8:.1f}" font-size="19" font-weight="600" '
                       f'fill="{INK}" text-anchor="middle">{v:.1f}</text>')
        out.append(f'<text x="{left + i * gw + gw / 2:.1f}" y="{bottom + 34}" font-size="23" '
                   f'font-weight="600" fill="{INK}" text-anchor="middle">{label}</text>')
    out.append("</svg>")
    return "".join(out)


def mix(c1: str, c2: str, t: float) -> str:
    p = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    q = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02X}" for x, y in zip(p, q, strict=True))


def heat_table(a: dict) -> str:
    """Enforced JSON minus free text with reasoning first, per model and task (diverging)."""
    rows = ['<table class="heat"><tr><th></th>' + "".join(f"<th>{t}</th>" for _, t in TASKS) + "</tr>"]
    for m, label in MODELS:
        cells = []
        for t, _ in TASKS:
            v = a[m, t, "enforced_ra"] - a[m, t, "free_ra"]
            s = min(abs(v) / 30, 1) ** 0.75
            bg = mix("#F4F5F7", RED if v < 0 else BLUE, s)
            fg = "#FFFFFF" if s > 0.55 else INK
            cells.append(f'<td style="background:{bg};color:{fg}">{v:+.1f}</td>')
        rows.append(f"<tr><th>{label}</th>{''.join(cells)}</tr>")
    return "".join(rows) + "</table>"


# ---------------------------------------------------------------- page
CSS = f"""
@page {{ size: 40in 27in; margin: 0; }}
* {{ box-sizing: border-box; }}
html, body {{ margin: 0; padding: 0; }}
body {{ width: 40in; height: 27in; overflow: hidden; background: #FFFFFF; color: {INK};
  font-family: "Segoe UI", Arial, sans-serif; font-size: 29pt; line-height: 1.3;
  -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
.abs {{ position: absolute; }}
h1, h2, h3, .num, .tag, .label {{ font-family: Bahnschrift, "Segoe UI", Arial, sans-serif; }}
.band {{ left: 0; top: 0; width: 40in; height: 3.95in; background: {NAVY}; }}
.rule {{ left: 0; top: 3.95in; width: 40in; height: 0.14in; background: {RED}; }}
.tag {{ display: inline-block; background: {RED}; color: #fff; font-size: 27pt; font-weight: 700;
  letter-spacing: 0.06em; padding: 0.06in 0.26in; border-radius: 0.3in; }}
h1 {{ margin: 0.1in 0 0; color: #fff; font-size: 138pt; font-weight: 700; line-height: 0.95;
  letter-spacing: -0.01em; }}
.sub {{ color: #DCE3EE; font-size: 46pt; margin-top: 0.06in; }}
.logo {{ right: 0.9in; top: 0.5in; width: 8.6in; height: 2.3in; background: #fff; border-radius: 0.18in;
  display: flex; align-items: center; justify-content: center; }}
.logo img {{ width: 7.6in; }}
.super {{ right: 0.9in; top: 3.0in; width: 8.6in; text-align: center; color: #DCE3EE; font-size: 27pt; }}
.names {{ left: 0; top: 4.09in; width: 40in; height: 1.12in; background: {PANEL}; }}
.person {{ top: 4.22in; width: 12.2in; }}
.person b {{ display: block; font-size: 35pt; color: {NAVY}; line-height: 1.15; }}
.person span {{ font-size: 24pt; color: {MUTED}; }}
.col {{ top: 5.5in; width: 12.2in; height: 18.0in; }}
h2 {{ margin: 0 0 0.2in; font-size: 70pt; font-weight: 700; color: {NAVY}; line-height: 1;
  padding-bottom: 0.14in; border-bottom: 3pt solid {RULE}; }}
h2 small {{ font-size: 40pt; color: {RED}; margin-right: 0.22in; vertical-align: 0.42em; }}
h3 {{ margin: 0.3in 0 0.12in; font-size: 36pt; font-weight: 700; color: {NAVY}; line-height: 1.15; }}
.label {{ font-size: 24pt; font-weight: 700; letter-spacing: 0.08em; color: {RED}; text-transform: uppercase;
  margin: 0.32in 0 0.12in; }}
p {{ margin: 0; }}
.lead {{ font-size: 31pt; }}
.card {{ background: {PANEL}; border-radius: 0.16in; padding: 0.24in 0.3in; }}
.factor {{ display: flex; gap: 0.26in; padding: 0.2in 0; border-bottom: 2pt solid #E3E7EC; }}
.factor:last-child {{ border-bottom: 0; }}
.badge {{ flex: 0 0 0.62in; height: 0.62in; border-radius: 0.12in; color: #fff; font-family: Bahnschrift;
  font-weight: 700; font-size: 32pt; display: flex; align-items: center; justify-content: center; }}
.factor b {{ font-size: 29pt; color: {NAVY}; }}
.factor p {{ font-size: 25pt; color: {MUTED}; line-height: 1.3; }}
code, .code {{ font-family: Consolas, "Courier New", monospace; }}
.factor code {{ font-size: 22pt; color: {INK}; background: #fff; border: 1.5pt solid {RULE}; border-radius: 0.06in;
  padding: 0 0.08in; }}
.rq {{ background: {NAVY}; color: #fff; border-radius: 0.16in; padding: 0.26in 0.32in; margin-top: 0.3in; }}
.rq .label {{ margin: 0 0 0.06in; color: #F3A9B6; }}
.rq p {{ font-size: 31pt; font-weight: 600; line-height: 1.25; }}
.hyp {{ display: grid; grid-template-columns: 0.95in 1fr; gap: 0.04in 0.22in; padding: 0.12in 0;
  border-bottom: 2pt solid #E3E7EC; }}
.hyp:last-child {{ border-bottom: 0; }}
.hyp .id {{ font-family: Bahnschrift; font-weight: 700; font-size: 34pt; color: {NAVY}; }}
.hyp .claim {{ font-size: 24pt; color: {INK}; line-height: 1.28; }}
.hyp .verdict {{ grid-column: 2; font-size: 23pt; color: {MUTED}; line-height: 1.28; }}
.chip {{ display: inline-block; font-family: Bahnschrift; font-weight: 700; font-size: 20pt; letter-spacing: 0.05em;
  padding: 0.02in 0.14in; border-radius: 0.08in; margin-right: 0.12in; color: #fff; }}
table {{ border-collapse: collapse; width: 100%; }}
.design th, .design td {{ font-size: 25pt; padding: 0.11in 0.16in; text-align: left; border-bottom: 1.5pt solid {RULE}; }}
.design th {{ background: {NAVY}; color: #fff; font-weight: 600; }}
.design td code {{ font-size: 23pt; }}
.design td.ra code {{ color: {BLUE}; }}
.design td.ar code {{ color: {RED}; }}
.small {{ font-size: 24pt; color: {MUTED}; line-height: 1.32; }}
.two {{ display: grid; grid-template-columns: 1fr 1fr; gap: 0.3in; }}
.two .card b {{ font-family: Bahnschrift; font-size: 25pt; letter-spacing: 0.05em; color: {RED}; }}
.two .card p {{ font-size: 25pt; line-height: 1.35; }}
.nw {{ white-space: nowrap; }}
.row {{ font-size: 25pt; line-height: 1.35; margin: 0.04in 0; }}
.row b {{ font-family: Bahnschrift; font-size: 23pt; letter-spacing: 0.05em; color: {RED}; margin-right: 0.18in; }}
.flow {{ display: flex; align-items: stretch; gap: 0.1in; }}
.step {{ flex: 1; background: {PANEL}; border-radius: 0.12in; padding: 0.16in 0.16in; }}
.step b {{ display: block; font-family: Bahnschrift; font-size: 25pt; color: {NAVY}; }}
.step span {{ font-size: 20pt; color: {MUTED}; line-height: 1.25; display: block; }}
.arrow {{ align-self: center; color: {RED}; font-size: 30pt; font-weight: 700; }}
.buckets {{ display: flex; gap: 0.1in; margin: 0.18in 0 0.12in; }}
.buckets span {{ flex: 1; text-align: center; color: #fff; font-family: Bahnschrift; font-weight: 700;
  font-size: 21pt; letter-spacing: 0.04em; padding: 0.1in 0; border-radius: 0.08in; }}
.tiles {{ display: grid; grid-template-columns: 1fr 1fr; gap: 0.2in; }}
.tile {{ border: 2.5pt solid {RULE}; border-radius: 0.14in; padding: 0.12in 0.22in; }}
.tile .num {{ font-size: 48pt; font-weight: 700; color: {NAVY}; line-height: 1.05; }}
.tile span {{ display: block; font-size: 22pt; color: {MUTED}; line-height: 1.25; margin-top: 0.04in; }}
.finding {{ font-size: 32pt; font-weight: 700; color: {NAVY}; font-family: Bahnschrift; line-height: 1.12; margin: 0 0 0.08in; }}
.callout {{ display: grid; grid-template-columns: 1fr 1fr; gap: 0.24in; align-items: start; margin-top: 0.1in; }}
.code {{ background: {PANEL}; border: 1.5pt solid {RULE}; border-radius: 0.1in; padding: 0.14in 0.2in; font-size: 19pt;
  line-height: 1.32; white-space: pre; }}
.code .hl {{ color: {RED}; font-weight: 700; }}
.heat th {{ font-size: 24pt; color: {MUTED}; font-weight: 600; padding: 0.06in 0.12in; text-align: center; }}
.heat tr th:first-child {{ text-align: left; color: {INK}; font-size: 25pt; }}
.heat td {{ font-family: Bahnschrift; font-weight: 700; font-size: 29pt; text-align: center; padding: 0.06in 0;
  border: 4pt solid #fff; border-radius: 0.1in; }}
.robust {{ border-left: 0.1in solid {BLUE}; background: #EEF3FA; padding: 0.16in 0.24in; border-radius: 0 0.12in 0.12in 0;
  font-size: 24pt; line-height: 1.3; margin-top: 0.2in; }}
.note {{ font-size: 20pt; color: {MUTED}; line-height: 1.3; margin-top: 0.16in; }}
.next {{ left: 0.9in; top: 23.75in; width: 38.2in; height: 1.75in; background: {PANEL}; border-radius: 0.18in;
  display: flex; align-items: center; padding: 0 0.4in; gap: 0.4in; }}
.next .head {{ flex: 0 0 4.9in; }}
.next .head .label {{ margin: 0; font-size: 26pt; }}
.next .head h3 {{ margin: 0.04in 0 0; font-size: 34pt; }}
.next .item {{ flex: 1; border-left: 3pt solid {RULE}; padding-left: 0.26in; }}
.next .item b {{ display: block; font-size: 25pt; color: {INK}; line-height: 1.25; }}
.next .item span {{ font-size: 22pt; color: {MUTED}; }}
.next .risk {{ flex: 0 0 6.6in; background: #FFF4E5; border-radius: 0.12in; padding: 0.16in 0.22in; font-size: 22pt;
  line-height: 1.28; }}
.foot {{ left: 0; top: 25.75in; width: 40in; height: 1.25in; background: {NAVY}; display: flex; align-items: center;
  justify-content: space-between; padding: 0 0.9in; color: #fff; }}
.foot .take {{ font-family: Bahnschrift; font-size: 50pt; font-weight: 700; }}
.foot .take em {{ font-style: normal; color: #F3A9B6; font-size: 30pt; letter-spacing: 0.08em; margin-right: 0.3in;
  vertical-align: 0.22em; }}
.foot .meta {{ font-size: 23pt; color: #C9D2DF; text-align: right; }}
"""


def build_html(n: dict) -> str:
    a = n["a"]
    logo = base64.b64encode((HERE / "khoury_logo.png").read_bytes()).decode()
    x = [0.9, 13.9, 26.9]  # column lefts, inches
    people = [("Ishan Biswas", "Generation harness (vLLM + XGrammar) and all runs"),
              ("Pranav Gupta", "Last Letter data, answer extraction and scoring"),
              ("Vivek Gopalakrishnan Iyer", "GSM8K and Sports data, Prompt Implementation, Statistical Analysis")]
    names = "".join(f'<div class="abs person" style="left:{x[i]}in"><b>{p}</b><span>{r}</span></div>'
                    for i, (p, r) in enumerate(people))
    chip = lambda text, col: f'<span class="chip" style="background:{col}">{text}</span>'  # noqa: E731

    col1 = f"""
<h2><small>01</small>Why this matters</h2>
<p class="lead">Apps force LLM output into JSON, and studies disagree on whether that hurts reasoning. But a
JSON format changes <b>three things at once</b>:</p>
<div class="card" style="margin-top:0.2in">
 <div class="factor"><div class="badge" style="background:{RED}">A</div><div><b>The constraint</b>
  <p>Free text vs prompted JSON vs grammar-enforced JSON</p></div></div>
 <div class="factor"><div class="badge" style="background:{BLUE}">B</div><div><b>The field order</b>
  <p><code>{{"reasoning", "answer"}}</code> vs
  <code>{{"answer", "reasoning"}}</code></p></div></div>
 <div class="factor"><div class="badge" style="background:{NAVY}">C</div><div><b>The key names</b>
  <p>“reasoning” may cue the model: <code>{{"field_a", "field_b"}}</code></p></div></div>
</div>
<div class="rq" style="margin-top:0.24in"><p class="label">Research question</p>
<p>How much of the JSON “tax” is paid by the constraint, by the field order, and by the key names?</p></div>
<p class="label">Pre-registered hypotheses → what we found</p>
<div class="hyp"><div class="id">H1</div><div class="claim"><b>Order:</b> reasoning first beats answer first, and
 answer first lands near the no-reasoning floor.</div>
 <div class="verdict">{chip("SUPPORTED", BLUE)}{n["order_gsm"]}-point drop on GSM8K; 0% on Last Letter.</div></div>
<div class="hyp"><div class="id">H2</div><div class="claim"><b>Constraint:</b> with reasoning first, enforced JSON is
 within ±2 points of free text for most models (TOST, pooled over tasks).</div>
 <div class="verdict">{chip("1 OF 4", RED)}Only Gemma, and only because its task gains and losses cancel.</div></div>
<div class="hyp"><div class="id">H3</div><div class="claim"><b>Names:</b> neutral keys weaken the order effect.</div>
 <div class="verdict">{chip("SMALL", GREY)}They shrink it by {n["h3_inter"]} points, against a {n["h3_order"]}-point
 order effect (95% CI excludes 0 for {n["h3_excl"]} of 4).</div></div>
<div class="hyp"><div class="id">H4</div><div class="claim"><b>Tasks:</b> order effects are smaller on the
 low-reasoning Sports task.</div>
 <div class="verdict">{chip("SO FAR, YES", GREY)}{n["order_sports"]} points on Sports vs {n["order_gsm"]} on GSM8K;
 formal test pending.</div></div>
"""

    col2 = f"""
<h2><small>02</small>How we tested</h2>
<h3 style="margin-top:0">3 formats × 2 field orders = 6 core conditions</h3>
<table class="design">
 <tr><th>Format</th><th>Reasoning → answer</th><th>Answer → reasoning</th></tr>
 <tr><td>Free text</td><td class="ra"><code>free_ra</code></td><td class="ar"><code>free_ar</code></td></tr>
 <tr><td>JSON, asked for in the prompt</td><td class="ra"><code>prompted_ra</code></td><td class="ar"><code>prompted_ar</code></td></tr>
 <tr><td>JSON, enforced by a grammar</td><td class="ra"><code>enforced_ra</code></td><td class="ar"><code>enforced_ar</code></td></tr>
</table>
<p class="small" style="margin-top:0.14in"><b>Controls:</b> answer-only (the no-reasoning floor) · two-pass (reason,
then format) · neutral keys (field_a / field_b)</p>
<div class="card mt" style="margin-top:0.24in">
 <p class="row"><b>4 MODELS</b>Qwen3-4B · Gemma-3-4B · Phi-4-mini · Llama-3.1-8B (4-bit)</p>
 <p class="row"><b>3 TASKS</b>GSM8K 1,319 · Last Letter 500 · BBH Sports 248 items</p>
</div>
<p class="label">One frozen pipeline</p>
<div class="flow">
 <div class="step"><b>Data</b><span>2,067 items, frozen</span></div><div class="arrow">›</div>
 <div class="step"><b>Prompts</b><span>one template set, frozen</span></div><div class="arrow">›</div>
 <div class="step"><b>Generate</b><span>vLLM + XGrammar, greedy, 12 GB laptop GPU</span></div>
 <div class="arrow">›</div>
 <div class="step"><b>Score</b><span>strict parse, one shared extractor</span></div>
</div>
<p class="label">Every output gets exactly one label</p>
<div class="buckets"><span style="background:{NAVY}">TRUNCATED</span><span style="background:{RED}">FORMAT FAIL</span>
<span style="background:#B7791F">WRONG</span><span style="background:{BLUE}">CORRECT</span></div>
<p class="small">Checked in that order, so a broken JSON object never counts as a reasoning error. Stats: TOST
(±2 points), McNemar + Holm, bootstrap CIs.</p>
<p class="label">What works today</p>
<div class="tiles">
 <div class="tile"><div class="num">{N_SCORED}</div><span>scored outputs; every run finished</span></div>
 <div class="tile"><div class="num">{N_JOBS}</div><span>generation jobs complete</span></div>
 <div class="tile"><div class="num">{N_KEY_ORDER}</div><span>finished grammar outputs are valid JSON, keys in order</span></div>
 <div class="tile"><div class="num">{EXTRACTOR}</div><span>scorer agrees with blind hand labels (frozen first)</span></div>
</div>
"""

    col3 = f"""
<h2><small>03</small>What we found</h2>
<p class="finding">1 · Answering first drops GSM8K accuracy to the no-reasoning floor</p>
<p class="small">Grammar-enforced JSON, 1,319 items per model: <span class="nw">{n["ra_range"]}%</span> with reasoning
first, <span class="nw">{n["ar_range"]}%</span> with the answer first.</p>
{bar_chart(a)}
<div class="callout">
 <div class="code">{{<span class="hl">"answer": "rde",</span>
"reasoning": "… the last letters
are: r, n, t, e, t. … the
correct answer is 'rntet'."}}</div>
 <p class="small"><b style="color:{INK}">Last Letter: answer-first JSON scores 0% for all four models.</b> Qwen commits
 to "rde", then reasons its way to "rntet" after the answer is already written.</p>
</div>
<p class="finding" style="margin-top:0.3in">2 · With reasoning first, JSON is close to free text on GSM8K, except
for Llama, but costly on Last Letter</p>
<p class="small" style="margin-bottom:0.08in">Enforced JSON minus free text, reasoning first (points)</p>
{heat_table(a)}
<div class="robust"><b>Robust:</b> on 300 GSM8K items with a 2,048-token budget and 3 sampled seeds, the answer-first
penalty stays at {n["rob_order"]} points and Llama's JSON cost at {n["rob_llama"]}.</div>
<p class="note">Free-text answer-first is scored on the last “Answer:”. Qwen often revises: scored on its first answer
it gets {n["q_first"]}% on GSM8K, not {n["q_final"]}%.</p>
"""

    nxt = """
<div class="abs next">
 <div class="head"><p class="label">Next steps</p><h3>Until the final report</h3></div>
 <div class="item"><b>Llama at 16-bit (vs 4-bit) on Colab</b><span>Ishan · by Dec 8</span></div>
 <div class="item"><b>Error audit: 150 failures coded by cause</b><span>All three · Dec 8–10</span></div>
 <div class="item"><b>Final stats and figures (H4 test)</b><span>Vivek · Dec 8–10</span></div>
 <div class="item"><b>NeurIPS-format paper</b><span>All three · Dec 14</span></div>
 <div class="risk"><b>Risk:</b> Colab GPU time. If it runs out, 16-bit Llama becomes a stated limitation.</div>
</div>"""

    body = f"""
<div class="abs band"></div><div class="abs rule"></div>
<div class="abs" style="left:0.9in;top:0.5in;width:28in">
 <span class="tag">TEAM 15 · CS6180 GENERATIVE AI · FALL 2026</span>
 <h1>Brace Yourself</h1>
 <p class="sub">Is the JSON “tax” on LLM reasoning paid by the format, or by the field order?</p>
</div>
<div class="abs logo"><img src="data:image/png;base64,{logo}" alt="Khoury College of Computer Sciences,
Northeastern University"></div>
<p class="abs super">Supervised by Prof. Ryan Rad</p>
<div class="abs names"></div>{names}
<div class="abs col" style="left:{x[0]}in">{col1}</div>
<div class="abs col" style="left:{x[1]}in">{col2}</div>
<div class="abs col" style="left:{x[2]}in">{col3}</div>
{nxt}
<div class="abs foot"><div class="take"><em>TAKEAWAY</em>If you need JSON, put the reasoning first.</div>
<div class="meta">CS6180 · Team 15 · December 2026</div></div>
"""
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Brace Yourself: M2 poster</title>'
            f"<style>{CSS}</style></head><body>{body}</body></html>")


# ---------------------------------------------------------------- render
def main() -> None:
    n = load_numbers()
    with tempfile.TemporaryDirectory() as tmp:
        html, pdf = Path(tmp) / "poster.html", Path(tmp) / "poster.pdf"
        html.write_text(build_html(n), encoding="utf-8")
        subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer", "--print-to-pdf-no-header",
                        f"--user-data-dir={Path(tmp) / 'profile'}", "--virtual-time-budget=5000",
                        f"--print-to-pdf={pdf}", html.as_uri()], check=True, capture_output=True, timeout=180)
        if not pdf.exists():
            raise RuntimeError("Chrome wrote no PDF")
        # Chrome fails silently on a locked target (e.g. the PDF open in a viewer), so copy instead.
        shutil.copyfile(pdf, OUT_PDF)
        if os.environ.get("POSTER_HTML"):  # keep the HTML for debugging
            shutil.copy(html, os.environ["POSTER_HTML"])
    print("wrote", OUT_PDF)
    pdftoppm = shutil.which("pdftoppm")
    if pdftoppm:
        stem = OUT_JPG.with_suffix("")
        for quality in (90, 85, 80, 75):
            subprocess.run([pdftoppm, "-r", "250", "-jpeg", "-jpegopt", f"quality={quality}", "-singlefile",
                            str(OUT_PDF), str(stem)], check=True)
            mb = OUT_JPG.stat().st_size / 1e6
            if mb < 15:
                break
        print(f"wrote {OUT_JPG} ({mb:.1f} MB, quality {quality})")
    else:
        print("pdftoppm not found: skipped the JPG")


if __name__ == "__main__":
    main()
