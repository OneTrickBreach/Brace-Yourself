"""Figures and LaTeX tables for the M3 paper, built only from committed results tables.

    python reports/m3_paper/make_assets.py

Reads results/tables/ (written by scripts/analyze.py, scripts/robustness.py,
scripts/h4_bootstrap.py, scripts/error_audit.py and scripts/paper_extras.py) and writes
reports/m3_paper/figures/*.pdf and reports/m3_paper/tables/*.tex. No number in a table or
figure is typed by hand.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
T = ROOT / "results" / "tables" / "main+topup"
R = ROOT / "results" / "tables" / "robustness"
FIG = HERE / "figures"
TAB = HERE / "tables"

MODELS = ["qwen3-4b", "gemma3-4b", "phi4-mini", "llama31-8b"]
MODEL_NAME = {"qwen3-4b": "Qwen3-4B", "gemma3-4b": "Gemma-3-4B",
              "phi4-mini": "Phi-4-mini", "llama31-8b": "Llama-3.1-8B"}
TASKS = ["gsm8k", "last_letter", "sports_understanding"]
TASK_NAME = {"gsm8k": "GSM8K", "last_letter": "Last Letter", "sports_understanding": "Sports"}
CORE = ["free_ra", "free_ar", "prompted_ra", "prompted_ar", "enforced_ra", "enforced_ar"]

# Validated categorical slots (dataviz reference palette, light mode, fixed order).
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": INK2, "axes.linewidth": 0.6, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def pct(x: float, nd: int = 1) -> str:
    return f"{100 * x:.{nd}f}"


def signed(x: float, nd: int = 1) -> str:
    v = round(100 * x, nd)
    v = 0.0 if v == 0 else v  # no "-0.0"
    return f"{v:+.{nd}f}".replace("-", "$-$")


def clean_axes(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=2.5)


# --------------------------------------------------------------------------- figures

def fig_order(acc: pd.DataFrame) -> None:
    """H1 + H4: enforced R->A vs A->R vs the answer-only floor, per model and task."""
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.7), sharey=True)
    for ax, task in zip(axes, TASKS, strict=True):
        a = acc[acc.task == task].set_index(["model", "condition"])["accuracy"] * 100
        for y, m in enumerate(MODELS):
            ra, ar, floor = a[(m, "enforced_ra")], a[(m, "enforced_ar")], a[(m, "answer_only")]
            ax.plot([ar, ra], [y, y], color="#b3b3b3", lw=1.2, zorder=1)
            ax.plot(floor, y, marker="|", ms=9, mew=1.6, color=INK, zorder=2)
            ax.plot(ra, y, "o", ms=5.5, color=BLUE, mec="white", mew=0.8, zorder=3)
            ax.plot(ar, y, "s", ms=5, color=ORANGE, mec="white", mew=0.8, zorder=3)
            ax.text(max(ra, ar) + 3, y, f"$-${ra - ar:.1f}" if ra >= ar else f"+{ar - ra:.1f}",
                    va="center", ha="left", fontsize=6.8, color=INK2)
        ax.set_title(TASK_NAME[task])
        ax.set_xlim(-3, 112)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel("Accuracy (%)")
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        clean_axes(ax)
    axes[0].set_yticks(range(len(MODELS)), [MODEL_NAME[m] for m in MODELS])
    axes[0].set_ylim(len(MODELS) - 0.4, -0.6)
    handles = [
        Line2D([], [], marker="o", ls="", color=BLUE, mec="white", ms=5.5,
               label="Enforced JSON, reasoning first"),
        Line2D([], [], marker="s", ls="", color=ORANGE, mec="white", ms=5,
               label="Enforced JSON, answer first"),
        Line2D([], [], marker="|", ls="", color=INK, ms=9, mew=1.6, label="Answer-only floor"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.15), handletextpad=0.3, columnspacing=1.2)
    fig.savefig(FIG / "fig_order.pdf")
    plt.close(fig)


def fig_constraint(eff: pd.DataFrame, tost: pd.DataFrame) -> None:
    """H2: enforced R->A minus free R->A per task (95% CI) and pooled (90% TOST CI)."""
    e = eff[eff.effect == "constraint_enforced"].set_index(["model", "task"])
    t = tost.set_index("model")
    style = {"gsm8k": ("o", BLUE), "last_letter": ("s", ORANGE),
             "sports_understanding": ("^", AQUA)}
    fig, ax = plt.subplots(figsize=(5.5, 2.15))
    ax.axvspan(-2, 2, color="#ededed", zorder=0)
    ax.axvline(0, color=INK2, lw=0.6, zorder=1)
    yticks, ylabels = [], []
    y = 0.0
    for m in MODELS:
        top = y
        for task in TASKS:
            r = e.loc[(m, task)]
            mk, col = style[task]
            ax.plot([100 * r.ci_low, 100 * r.ci_high], [y, y], color=col, lw=1.4, zorder=2,
                    solid_capstyle="round")
            ax.plot(100 * r["diff"], y, mk, color=col, ms=4.8, mec="white", mew=0.7, zorder=3)
            y += 1
        p = t.loc[m]
        ax.plot([100 * p.ci_low, 100 * p.ci_high], [y, y], color=INK, lw=1.6, zorder=2,
                solid_capstyle="round")
        ax.plot(100 * p["diff"], y, "D", color=INK, ms=4.5, mec="white", mew=0.7, zorder=3)
        yticks.append((top + y) / 2)
        ylabels.append(MODEL_NAME[m])
        if m != MODELS[-1]:
            ax.axhline(y + 0.75, color=GRID, lw=0.6)
        y += 1.5
    ax.set_yticks(yticks, ylabels)
    ax.set_ylim(y - 1.0, -0.8)
    ax.set_xlim(-66, 14)
    ax.set_xlabel("Enforced JSON minus free text, both reasoning first (accuracy points)")
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    clean_axes(ax)
    handles = [Line2D([], [], marker=style[k][0], color=style[k][1], mec="white", ms=5,
                      lw=1.4, label=f"{TASK_NAME[k]} (95% CI)") for k in TASKS]
    handles += [Line2D([], [], marker="D", color=INK, mec="white", ms=4.5, lw=1.6,
                       label="Pooled, TOST (90% CI)"),
                Patch(color="#ededed", label=r"$\pm$2-point equivalence margin")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.12), handletextpad=0.4, columnspacing=1.0)
    fig.savefig(FIG / "fig_constraint.pdf")
    plt.close(fig)


def fig_outcomes(acc: pd.DataFrame) -> None:
    """Where the outputs go on GSM8K: correct / wrong / format failure / truncated."""
    a = acc[acc.task == "gsm8k"].set_index(["model", "condition"])
    labels = ["RA", "AR"] * 3
    colors = {"correct": BLUE, "wrong": ORANGE, "format_fail": AQUA, "truncated": YELLOW}
    fig, axes = plt.subplots(1, 4, figsize=(5.5, 1.8), sharey=True)
    for ax, m in zip(axes, MODELS, strict=True):
        for i, c in enumerate(CORE):
            r = a.loc[(m, c)]
            parts = {"correct": r.accuracy, "format_fail": r.format_fail_rate,
                     "truncated": r.truncation_rate}
            parts["wrong"] = max(0.0, 1 - sum(parts.values()))
            bottom = 0.0
            for k in ("correct", "wrong", "format_fail", "truncated"):
                h = 100 * parts[k]
                if h > 0:
                    ax.bar(i, h, bottom=bottom, width=0.74, color=colors[k],
                           edgecolor="white", linewidth=0.7)
                bottom += h
        ax.set_title(MODEL_NAME[m])
        ax.set_xticks(range(len(CORE)), labels, fontsize=6.2)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xlim(-0.6, len(CORE) - 0.4)
        clean_axes(ax)
        ax.tick_params(axis="x", length=0, pad=1.5)
        for x, group in ((0.5, "Free"), (2.5, "Prm."), (4.5, "Enf.")):
            ax.annotate(group, xy=(x, 0), xycoords=("data", "axes fraction"),
                        xytext=(0, -11), textcoords="offset points", ha="center",
                        va="top", fontsize=6.5, color=INK)
    axes[0].set_ylabel("Share of outputs (%)")
    handles = [Patch(color=colors[k], label=lab) for k, lab in
               [("correct", "Correct"), ("wrong", "Wrong answer"),
                ("format_fail", "Format failure"), ("truncated", "Hit the 1,024-token cap")]]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.09), handlelength=1.0, columnspacing=1.2)
    fig.savefig(FIG / "fig_outcomes.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------- tables

def write(name: str, body: str) -> None:
    (TAB / f"{name}.tex").write_text(
        "% generated by reports/m3_paper/make_assets.py -- do not edit\n" + body,
        encoding="utf-8", newline="\n")


def tab_accuracy(acc: pd.DataFrame, first: pd.DataFrame) -> None:
    cols = CORE + ["answer_only", "two_pass"]
    a = acc.set_index(["model", "task", "condition"])
    revised = first[(first.condition == "free_ar") & (first.multi_marker_rate > 0.3)]
    revised = set(zip(revised.model, revised.task, strict=True))
    lines = []
    for task in TASKS:
        n = int(a.loc[(MODELS[0], task, "free_ra"), "n"])
        n_fmt = f"{n:,}".replace(",", "{,}")
        lines.append(rf"\multicolumn{{9}}{{l}}{{\textit{{{TASK_NAME[task]}}} ($n={n_fmt}$)}} \\")
        for m in MODELS:
            cells = []
            row = {c: a.loc[(m, task, c)] for c in cols}
            best = max(row[c].accuracy for c in CORE)
            for c in cols:
                r = row[c]
                s = pct(r.accuracy)
                if c in CORE and r.accuracy == best:
                    s = rf"\textbf{{{s}}}"
                if r.format_fail_rate >= 0.5:
                    s += r"$^{\dagger}$"
                if c == "free_ar" and (m, task) in revised:
                    s += r"$^{\ast}$"
                cells.append(s)
            lines.append(rf"\quad {MODEL_NAME[m]} & " + " & ".join(cells) + r" \\")
        if task != TASKS[-1]:
            lines.append(r"\midrule")
    body = (
        r"\begin{tabular}{@{}l rr rr rr r r@{}}" "\n" r"\toprule" "\n"
        r" & \multicolumn{2}{c}{Free text} & \multicolumn{2}{c}{Prompted JSON}"
        r" & \multicolumn{2}{c}{Enforced JSON} & Answer & Two \\" "\n"
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}" "\n"
        r"Model & R$\to$A & A$\to$R & R$\to$A & A$\to$R & R$\to$A & A$\to$R & only & pass \\"
        "\n" r"\midrule" "\n" + "\n".join(lines) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n")
    write("tab_accuracy", body)


def tab_h3(h3: pd.DataFrame, pooled: pd.DataFrame) -> None:
    h = h3.set_index(["model", "task"])
    p = pooled.set_index("model")
    lines = []
    for m in MODELS:
        for i, task in enumerate(["gsm8k", "last_letter"]):
            r = h.loc[(m, task)]
            name = MODEL_NAME[m] if i == 0 else ""
            lines.append(
                f"{name} & {TASK_NAME[task]} & {int(r.n)} & {pct(r.enforced_ra)} & "
                f"{pct(r.enforced_ar)} & {pct(r.enforced_ra_neutral)} & "
                f"{pct(r.enforced_ar_neutral)} & {signed(r.interaction)} "
                f"[{signed(r.ci_low)}, {signed(r.ci_high)}] \\\\")
        q = p.loc[m]
        lines.append(f" & \\textit{{Both}} & {int(q.n)} & & & & & {signed(q.interaction)} "
                     f"[{signed(q.ci_low)}, {signed(q.ci_high)}] \\\\")
        if m != MODELS[-1]:
            lines.append(r"\addlinespace[2pt]")
    body = (
        r"\begin{tabular}{@{}ll r rr rr l@{}}" "\n" r"\toprule" "\n"
        r" & & & \multicolumn{2}{c}{Semantic keys} & \multicolumn{2}{c}{Neutral keys} & \\" "\n"
        r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}" "\n"
        r"Model & Task & $n$ & R$\to$A & A$\to$R & R$\to$A & A$\to$R & Interaction [95\% CI] \\"
        "\n" r"\midrule" "\n" + "\n".join(lines) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n")
    write("tab_h3", body)


def tab_h4(h4: pd.DataFrame, eff: pd.DataFrame) -> None:
    h = h4.set_index(["model", "comparison"])
    e = eff.set_index(["model", "task", "effect"])
    lines = []
    for m in MODELS:
        cells = [signed(-e.loc[(m, "sports_understanding", "order_enforced"), "diff"])]
        for comp in ("gsm8k minus sports", "last_letter minus sports"):
            r = h.loc[(m, comp)]
            p = r.pvalue_holm
            ps = "$<$0.001" if p < 0.001 else f"{p:.2f}"
            cells.append(f"{r.difference_pp:+.1f} [{r.ci_low_pp:+.1f}, {r.ci_high_pp:+.1f}]"
                         .replace("-", "$-$") + f" & {ps}")
        cells.append(signed(e.loc[(m, "sports_understanding", "headroom"), "diff"]))
        lines.append(f"{MODEL_NAME[m]} & " + " & ".join(cells) + r" \\")
    body = (
        r"\begin{tabular}{@{}l r lr lr r@{}}" "\n" r"\toprule" "\n"
        r" & Sports & \multicolumn{2}{c}{GSM8K $-$ Sports} "
        r"& \multicolumn{2}{c}{Last Letter $-$ Sports} & Sports \\" "\n"
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}" "\n"
        r"Model & penalty & Diff. [95\% CI] & $p_{\text{Holm}}$ & Diff. [95\% CI] "
        r"& $p_{\text{Holm}}$ & headroom \\" "\n" r"\midrule" "\n"
        + "\n".join(lines) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n")
    write("tab_h4", body)


def tab_audit(audit: pd.DataFrame) -> None:
    label = {
        ("json_cost", "enforced_ra"): r"JSON cost (enf.\ R$\to$A wrong, free right)",
        ("order", "enforced_ar"): r"Order (enf.\ A$\to$R wrong, R$\to$A right)",
        ("prompted", "prompted_ar"): r"Prompted JSON, A$\to$R",
        ("prompted", "prompted_ra"): r"Prompted JSON, R$\to$A",
        ("free_text", "free_ra"): r"Free text, R$\to$A (baseline)",
    }
    cols = ["reasoning_error", "premature_commitment", "parse_failure", "escaping",
            "scorer_error", "other"]
    lines = []
    for _, r in audit.iterrows():
        cells = [str(int(r[c])) if int(r[c]) else "--" for c in cols]
        lines.append(f"{label[(r.stratum, r.condition)]} & {int(r.n)} & " + " & ".join(cells)
                     + f" & {int(r.reaches_gold_yes)}/{int(r.n)} \\\\")
    tot = audit[["n", *cols, "reaches_gold_yes"]].sum()
    lines.append(r"\midrule")
    lines.append(f"All & {int(tot.n)} & " + " & ".join(str(int(tot[c])) for c in cols)
                 + f" & {int(tot.reaches_gold_yes)}/{int(tot.n)} \\\\")
    body = (
        r"\begin{tabular}{@{}l r rrrrrr r@{}}" "\n" r"\toprule" "\n"
        r"Stratum (all failures) & $n$ & Reason. & Prem. & Parse & Esc. & Scorer & Other & Gold \\"
        "\n" r"\midrule" "\n" + "\n".join(lines) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n")
    write("tab_audit", body)


def tab_robust(eff: pd.DataFrame) -> None:
    checks = [("main (greedy, 1,024 tokens)", "Main"), ("2,048 tokens", "2,048 tok."),
              ("T=0.7 seed 1", "$T{=}0.7$, s1"), ("T=0.7 seed 2", "s2"), ("T=0.7 seed 3", "s3"),
              ("Llama bf16", "Llama bf16")]
    e = eff.set_index(["check", "model"])
    lines = []
    for metric, name in [("order_enforced", r"Order effect, enforced (A$\to$R $-$ R$\to$A)"),
                         ("constraint_ra", r"JSON cost (enforced $-$ free, R$\to$A)")]:
        lines.append(rf"\multicolumn{{7}}{{l}}{{\textit{{{name}}}}} \\")
        for m in MODELS:
            cells = []
            for chk, _ in checks:
                if (chk, m) in e.index:
                    cells.append(f"{e.loc[(chk, m), metric]:+.1f}".replace("-", "$-$"))
                else:
                    cells.append("")
            lines.append(rf"\quad {MODEL_NAME[m]} & " + " & ".join(cells) + r" \\")
        if metric == "order_enforced":
            lines.append(r"\midrule")
    body = (
        r"\begin{tabular}{@{}l rrrrrr@{}}" "\n" r"\toprule" "\n"
        r" & " + " & ".join(c[1] for c in checks) + r" \\" "\n" r"\midrule" "\n"
        + "\n".join(lines) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n")
    write("tab_robust", body)


def tab_sensitivity(len_acc: pd.DataFrame, first: pd.DataFrame) -> None:
    la = len_acc.set_index(["model", "task", "condition"])
    f = first.set_index(["model", "task", "condition"])
    lines = []
    for task in TASKS:
        for i, m in enumerate(MODELS):
            name = TASK_NAME[task] if i == 0 else ""
            cells = []
            for c in ("prompted_ra", "prompted_ar"):
                r = la.loc[(m, task, c)]
                cells += [pct(r.strict), pct(r.lenient)]
            r = f.loc[(m, task, "free_ar")]
            cells += [pct(r.accuracy_final), pct(r.accuracy_first), pct(r.multi_marker_rate)]
            lines.append(f"{name} & {MODEL_NAME[m]} & " + " & ".join(cells) + r" \\")
        if task != TASKS[-1]:
            lines.append(r"\midrule")
    body = (
        r"\begin{tabular}{@{}ll rr rr rrr@{}}" "\n" r"\toprule" "\n"
        r" & & \multicolumn{2}{c}{Prompted R$\to$A} & \multicolumn{2}{c}{Prompted A$\to$R} "
        r"& \multicolumn{3}{c}{Free A$\to$R} \\" "\n"
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-9}" "\n"
        r"Task & Model & Strict & Lenient & Strict & Lenient & Last ans. & First ans. "
        r"& 2+ answers \\" "\n" r"\midrule" "\n"
        + "\n".join(lines) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n")
    write("tab_sensitivity", body)


MIXED_TERMS = [
    (r"C\(constraint.*\)\[T\.prompted\]$", "Prompted JSON"),
    (r"C\(constraint.*\)\[T\.enforced\]$", "Enforced JSON"),
    (r"C\(order.*\)\[T\.ar\]$", r"Answer first (A$\to$R)"),
    (r"\[T\.prompted\]:C\(order.*\)\[T\.ar\]$", r"Prompted $\times$ A$\to$R"),
    (r"\[T\.enforced\]:C\(order.*\)\[T\.ar\]$", r"Enforced $\times$ A$\to$R"),
]


def parse_mixed(path: Path) -> dict[str, tuple[float, float]]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^(\S.*?)\s+M\s+(-?\d+\.\d+)\s+(\d+\.\d+)\s*$", line)
        if m:
            out[m.group(1).strip()] = (float(m.group(2)), float(m.group(3)))
    return out


def tab_mixed() -> None:
    fits = {t: parse_mixed(T / f"mixed_effects_{t}.txt") for t in TASKS}
    lines, means = [], {}
    for pattern, name in MIXED_TERMS:
        cells = []
        for t in TASKS:
            hits = [v for k, v in fits[t].items() if re.search(pattern, k)
                    and (":" in k) == (":" in pattern)]
            if len(hits) != 1:
                raise ValueError(f"{t}: {pattern} matched {len(hits)} terms")
            mean, sd = hits[0]
            means[(name, t)] = mean
            cells.append(f"{mean:+.2f} ({sd:.2f})".replace("-", "$-$"))
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    # within enforced JSON, the answer-first effect is the main effect plus the interaction
    order, inter = MIXED_TERMS[2][1], MIXED_TERMS[4][1]
    sums = [f"{means[(order, t)] + means[(inter, t)]:+.2f}".replace("-", "$-$") for t in TASKS]
    lines.append(r"\midrule")
    lines.append(r"\textit{A$\to$R within enforced JSON (sum of rows 3 and 5)} & "
                 + " & ".join(sums) + r" \\")
    body = (
        r"\begin{tabular}{@{}l rrr@{}}" "\n" r"\toprule" "\n"
        r"Term (log-odds vs.\ free text, R$\to$A) & GSM8K & Last Letter & Sports \\" "\n"
        r"\midrule" "\n" + "\n".join(lines) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n")
    write("tab_mixed", body)


def main() -> None:
    FIG.mkdir(exist_ok=True)
    TAB.mkdir(exist_ok=True)
    acc = pd.read_csv(T / "accuracy_summary.csv")
    eff = pd.read_csv(T / "paired_effects.csv")
    first = pd.read_csv(T / "free_text_first_answer.csv")

    fig_order(acc)
    fig_constraint(eff, pd.read_csv(T / "h2_tost.csv"))
    fig_outcomes(acc)

    tab_accuracy(acc, first)
    tab_h3(pd.read_csv(T / "h3_by_task.csv"), pd.read_csv(T / "h3_order_interaction.csv"))
    tab_h4(pd.read_csv(T / "h4_bootstrap.csv"), eff)
    tab_audit(pd.read_csv(T / "error_audit.csv"))
    tab_robust(pd.read_csv(R / "effects.csv"))
    tab_sensitivity(pd.read_csv(T / "lenient_accuracy.csv"), first)
    tab_mixed()
    print(f"figures -> {FIG}\ntables  -> {TAB}")


if __name__ == "__main__":
    main()
