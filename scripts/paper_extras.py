"""Extra tables for the M3 paper, from the scored main + top-up files.

    python scripts/paper_extras.py

Writes to results/tables/main+topup/:
  paired_effects.csv          per model x task: the paired accuracy differences the paper
                              reports (constraint, order, floor gap, two-pass), with item
                              bootstrap 95% CIs (10,000 resamples, seed 6180)
  h3_by_task.csv              H3 split by task, on the neutral-key items only (matched)
  lenient_accuracy.csv        strict vs lenient accuracy for every condition
  answer_first_truncated.csv  truncated answer-first JSON outputs whose committed answer
                              (written before the cap) is correct
  two_pass_sports_labels.csv  two-pass Sports outputs whose pass-2 answer is not yes/no
  prompted_fences.csv         prompted-JSON outputs that start with a Markdown code fence
  prompted_vs_enforced.csv    the grammar's own effect: enforced vs prompted JSON (strict and
                              with prompted scored leniently), and the share of byte-identical
                              outputs, per model x task x order
and to results/tables/robustness/:
  llama_bf16_vs_4bit.csv      Llama's JSON cost (enforced R->A - free R->A) at 4-bit and bf16
                              on the same 300 GSM8K items, the paired difference, and McNemar
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import load_scored  # noqa: E402
from brace.scoring.extract import normalize  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "tables" / "main+topup"
ROBUST = ROOT / "results" / "tables" / "robustness"
SEED = 6180
N_BOOT = 10_000
TASKS = ["gsm8k", "last_letter", "sports_understanding"]

# name -> (condition a, condition b): the effect is accuracy(a) - accuracy(b)
EFFECTS = {
    "constraint_enforced": ("enforced_ra", "free_ra"),
    "constraint_prompted": ("prompted_ra", "free_ra"),
    "order_enforced": ("enforced_ar", "enforced_ra"),
    "order_free": ("free_ar", "free_ra"),
    "floor_gap": ("enforced_ar", "answer_only"),
    "headroom": ("enforced_ra", "answer_only"),
    "two_pass_vs_free": ("two_pass", "free_ra"),
    "two_pass_vs_enforced": ("two_pass", "enforced_ra"),
    "grammar_ra": ("enforced_ra", "prompted_ra"),
}


def wide(df: pd.DataFrame, value: str = "correct") -> pd.DataFrame:
    """(model, task, item_id) x condition table of 0/1 values."""
    return df.pivot_table(index=["model", "task", "item_id"], columns="condition",
                          values=value, aggfunc="first").astype(float)


def boot_ci(x: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    means = x[idx].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def paired_effects(w: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for (model, task), g in w.groupby(level=["model", "task"]):
        for name, (a, b) in EFFECTS.items():
            pair = g[[a, b]].dropna()
            d = (pair[a] - pair[b]).to_numpy()
            low, high = boot_ci(d, rng)
            rows.append({"model": model, "task": task, "effect": name,
                         "condition_a": a, "condition_b": b, "n": len(d),
                         "acc_a": pair[a].mean(), "acc_b": pair[b].mean(),
                         "diff": d.mean(), "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)


def h3_by_task(w: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    cols = ["enforced_ra", "enforced_ar", "enforced_ra_neutral", "enforced_ar_neutral"]
    rows = []
    for (model, task), g in w.groupby(level=["model", "task"]):
        if "enforced_ra_neutral" not in g or g["enforced_ra_neutral"].notna().sum() == 0:
            continue
        m = g[cols].dropna()
        std = (m["enforced_ar"] - m["enforced_ra"]).to_numpy()
        neu = (m["enforced_ar_neutral"] - m["enforced_ra_neutral"]).to_numpy()
        low, high = boot_ci(neu - std, rng)
        rows.append({"model": model, "task": task, "n": len(m),
                     **{c: m[c].mean() for c in cols},
                     "standard_order_effect": std.mean(), "neutral_order_effect": neu.mean(),
                     "interaction": (neu - std).mean(), "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)


def main() -> None:
    df = pd.concat([load_scored(ROOT / "results" / "scored" / e) for e in ("main", "topup")],
                   ignore_index=True)
    if df.duplicated(["model", "task", "condition", "item_id"]).any():
        raise ValueError("duplicate model/task/condition/item records")
    w = wide(df)
    OUT.mkdir(parents=True, exist_ok=True)

    paired_effects(w).to_csv(OUT / "paired_effects.csv", index=False, lineterminator="\n")
    h3_by_task(w).to_csv(OUT / "h3_by_task.csv", index=False, lineterminator="\n")

    lenient = (df.groupby(["model", "task", "condition"])
                 .agg(n=("correct", "size"), strict=("correct", "mean"),
                      lenient=("lenient_correct", "mean"))
                 .reset_index())
    lenient.to_csv(OUT / "lenient_accuracy.csv", index=False, lineterminator="\n")

    ar = df[df["condition"].isin(["enforced_ar", "prompted_ar"]) & (df["bucket"] == "truncated")]
    trunc = (ar.groupby(["model", "task", "condition"])
               .agg(n_truncated=("item_id", "size"),
                    committed_correct=("lenient_correct", "sum"))
               .reset_index())
    trunc.to_csv(OUT / "answer_first_truncated.csv", index=False, lineterminator="\n")

    tp = df[(df["condition"] == "two_pass") & (df["task"] == "sports_understanding")].copy()
    tp["label_ok"] = tp["extracted_answer"].map(
        lambda a: isinstance(a, str) and normalize(a, "label") in ("yes", "no"))
    labels = (tp.groupby("model")
                .agg(n=("item_id", "size"), not_yes_no=("label_ok", lambda x: int((~x).sum())),
                     accuracy=("correct", "mean"))
                .reset_index())
    labels.to_csv(OUT / "two_pass_sports_labels.csv", index=False, lineterminator="\n")

    pj = df[df["condition"].isin(["prompted_ra", "prompted_ar"])].copy()
    pj["fenced"] = pj["output"].str.lstrip().str.startswith("```")
    fences = (pj.groupby(["model", "task", "condition"])
                .agg(n=("item_id", "size"), fenced=("fenced", "sum"),
                     format_fail=("bucket", lambda b: int((b == "format_fail").sum())))
                .reset_index())
    fences.to_csv(OUT / "prompted_fences.csv", index=False, lineterminator="\n")

    prompted_vs_enforced(df).to_csv(OUT / "prompted_vs_enforced.csv", index=False,
                                    lineterminator="\n")
    bf16 = llama_bf16_vs_4bit(df)
    bf16.to_csv(ROBUST / "llama_bf16_vs_4bit.csv", index=False, lineterminator="\n")

    for name in ("paired_effects", "h3_by_task", "lenient_accuracy", "answer_first_truncated",
                 "two_pass_sports_labels", "prompted_fences", "prompted_vs_enforced"):
        print(f"wrote {OUT / name}.csv")
    print(f"wrote {ROBUST / 'llama_bf16_vs_4bit.csv'}")


def prompted_vs_enforced(df: pd.DataFrame) -> pd.DataFrame:
    """Same prompt, with and without the grammar: accuracy and identical outputs."""
    rng = np.random.default_rng(SEED)
    rows = []
    for order in ("ra", "ar"):
        p, e = f"prompted_{order}", f"enforced_{order}"
        sub = df[df["condition"].isin([p, e])]
        out = sub.pivot_table(index=["model", "task", "item_id"], columns="condition",
                              values="output", aggfunc="first")
        acc = wide(sub)
        len_p = wide(sub[sub["condition"] == p], "lenient_correct")[p]
        for (model, task), g in acc.groupby(level=["model", "task"]):
            o = out.loc[(model, task)]
            same = (o[p].str.strip() == o[e].str.strip()).mean()
            d_strict = (g[e] - g[p]).to_numpy()
            d_len = (g[e] - len_p.loc[g.index]).to_numpy()
            lo_s, hi_s = boot_ci(d_strict, rng)
            lo_l, hi_l = boot_ci(d_len, rng)
            rows.append({"model": model, "task": task, "order": order, "n": len(g),
                         "enforced": g[e].mean(), "prompted_strict": g[p].mean(),
                         "prompted_lenient": len_p.loc[g.index].mean(),
                         "grammar_vs_strict": d_strict.mean(), "strict_ci_low": lo_s,
                         "strict_ci_high": hi_s, "grammar_vs_lenient": d_len.mean(),
                         "lenient_ci_low": lo_l, "lenient_ci_high": hi_l,
                         "identical_outputs": same})
    return pd.DataFrame(rows)


def llama_bf16_vs_4bit(df: pd.DataFrame) -> pd.DataFrame:
    """JSON cost at 4-bit (main) and bf16 (robust_llama_fp16) on the same 300 items."""
    bf = load_scored(ROOT / "results" / "scored" / "robust_llama_fp16")
    wb = wide(bf).droplevel(["model", "task"])
    w4 = wide(df[(df["model"] == "llama31-8b") & (df["task"] == "gsm8k")])
    w4 = w4.droplevel(["model", "task"]).loc[wb.index]
    cost4 = (w4["enforced_ra"] - w4["free_ra"]).to_numpy()
    costb = (wb["enforced_ra"] - wb["free_ra"]).to_numpy()
    rng = np.random.default_rng(SEED)
    rows = []
    for name, w, d in (("cost_4bit", w4, cost4), ("cost_bf16", wb, costb),
                       ("bf16_minus_4bit", None, costb - cost4)):
        low, high = boot_ci(d, rng)
        row = {"quantity": name, "n": len(d), "diff": d.mean(), "ci_low": low, "ci_high": high,
               "free_ra": np.nan, "enforced_ra": np.nan, "free_only": np.nan,
               "enforced_only": np.nan, "mcnemar_p": np.nan}
        if w is not None:  # exact McNemar on the discordant items
            b = int(((w["free_ra"] == 1) & (w["enforced_ra"] == 0)).sum())
            c = int(((w["free_ra"] == 0) & (w["enforced_ra"] == 1)).sum())
            row.update(free_ra=w["free_ra"].mean(), enforced_ra=w["enforced_ra"].mean(),
                       free_only=b, enforced_only=c,
                       mcnemar_p=binomtest(min(b, c), b + c, 0.5).pvalue)
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
