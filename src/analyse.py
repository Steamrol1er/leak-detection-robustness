"""Turn raw_results.csv into the paper's tables and figures.

Outputs (in the results folder):
  summary_by_condition.csv   mean and SD over seeds of every metric, per arm and condition
  robustness.csv             R(d) and dS(d) per arm (seed-level, then averaged)
  modality_advantage.csv     A(d) = both - strongest single modality (chosen on validation F1)
  ssl_effect.csv             contrastive minus supervised, for the score and for the loss dS(d)
  fig_*.png                  quick-look plots
  summary.md                 short text summary to paste from
"""
import argparse
import os

import numpy as np
import pandas as pd

KEYS = ["seed", "modality", "label_fraction", "method"]


def load(path, metric):
    df = pd.read_csv(path)
    df["condition"] = df["degradation"] + ":" + df["level"].astype(str)
    clean = df[df.degradation == "clean"][KEYS + [metric]].rename(columns={metric: "S0"})
    df = df.merge(clean, on=KEYS)
    df["R"] = 100 * df[metric] / df["S0"].replace(0, np.nan)
    df["dS"] = df["S0"] - df[metric]
    return df


def mean_sd(df, by, cols):
    g = df.groupby(by)[cols]
    m, s = g.mean(), g.std()
    out = m.copy()
    for c in cols:
        out[c + "_sd"] = s[c]
    return out.reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"))
    ap.add_argument("--metric", default="f1", help="score used for R, dS and A (f1, auprc, event_recall)")
    args = ap.parse_args()
    raw = os.path.join(args.results, "raw_results.csv")
    m = args.metric
    df = load(raw, m)
    cond_order = list(dict.fromkeys(df["condition"]))
    by = ["modality", "label_fraction", "method", "condition"]
    metrics = ["f1", "auprc", "precision", "recall", "event_recall", "median_delay_h", "false_alarms_per_day"]
    summ = mean_sd(df, by, metrics)
    summ.to_csv(os.path.join(args.results, "summary_by_condition.csv"), index=False)
    rob = mean_sd(df, by, ["R", "dS"])
    rob.to_csv(os.path.join(args.results, "robustness.csv"), index=False)

    # A(d): strongest single modality picked per (seed, fraction, method) on clean validation F1
    single = df[df.modality != "both"]
    best = (single[single.degradation == "clean"]
            .sort_values("val_f1_clean", ascending=False)
            .groupby(["seed", "label_fraction", "method"]).head(1)[["seed", "label_fraction", "method", "modality"]]
            .rename(columns={"modality": "best_single"}))
    s = single.merge(best, left_on=["seed", "label_fraction", "method", "modality"],
                     right_on=["seed", "label_fraction", "method", "best_single"])
    both = df[df.modality == "both"]
    A = both.merge(s[["seed", "label_fraction", "method", "condition", m, "best_single"]],
                   on=["seed", "label_fraction", "method", "condition"], suffixes=("_both", "_single"))
    A["A"] = A[m + "_both"] - A[m + "_single"]
    A_s = mean_sd(A, ["label_fraction", "method", "condition"], ["A", m + "_both", m + "_single"])
    A_s["best_single_counts"] = A_s.apply(
        lambda r: A[(A.label_fraction == r.label_fraction) & (A.method == r.method) & (A.condition == r.condition)]
        ["best_single"].value_counts().to_dict(), axis=1)
    A_s.to_csv(os.path.join(args.results, "modality_advantage.csv"), index=False)

    # self-supervised effect: does contrastive pretraining lose less (smaller dS)?
    piv = df.pivot_table(index=["seed", "modality", "label_fraction", "condition"], columns="method",
                         values=[m, "dS"]).dropna()
    if ("dS", "contrastive") in piv.columns and ("dS", "supervised") in piv.columns:
        eff = pd.DataFrame({
            "score_gain": piv[(m, "contrastive")] - piv[(m, "supervised")],
            "loss_reduction": piv[("dS", "supervised")] - piv[("dS", "contrastive")],
        }).reset_index()
        eff_s = mean_sd(eff, ["modality", "label_fraction", "condition"], ["score_gain", "loss_reduction"])
        eff_s.to_csv(os.path.join(args.results, "ssl_effect.csv"), index=False)
    else:
        eff_s = None

    _plots(summ, cond_order, m, args.results)
    _summary(summ, A_s, eff_s, m, args.results, df)
    print("wrote tables and figures to", args.results)


def _plots(summ, order, m, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping figures")
        return
    for frac in sorted(summ.label_fraction.unique()):
        sub = summ[summ.label_fraction == frac]
        fig, ax = plt.subplots(figsize=(11, 4))
        x = np.arange(len(order))
        arms = sub.groupby(["modality", "method"])
        w = 0.8 / max(1, arms.ngroups)
        for i, ((mod, meth), g) in enumerate(arms):
            g = g.set_index("condition").reindex(order)
            ax.bar(x + i * w, g[m], w, yerr=g[m + "_sd"], label=f"{mod} / {meth}", capsize=2)
        ax.set_xticks(x + 0.4 - w / 2)
        ax.set_xticklabels(order, rotation=60, ha="right", fontsize=8)
        ax.set_ylabel(m.upper())
        ax.set_title(f"Test {m.upper()} by degradation, {frac:.0%} of training scenarios labelled")
        ax.legend(fontsize=7, ncol=3)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"fig_{m}_labels{int(frac * 100)}.png"), dpi=130)
        plt.close(fig)


def _summary(summ, A_s, eff_s, m, out, df):
    lines = [f"# Results summary (metric: {m})", "",
             f"Seeds: {sorted(int(x) for x in df.seed.unique())}. Mean (SD) over seeds.", ""]
    clean = summ[summ.condition == "clean:0"]
    lines += ["## Clean test performance", "", "| modality | labels | method | F1 | AUPRC | event recall | delay (h) | false alarms/day |",
              "|---|---|---|---|---|---|---|---|"]
    for _, r in clean.iterrows():
        lines.append(f"| {r.modality} | {r.label_fraction:.0%} | {r.method} | {r.f1:.3f} ({r.f1_sd:.3f}) | "
                     f"{r.auprc:.3f} | {r.event_recall:.2f} | {r.median_delay_h:.1f} | {r.false_alarms_per_day:.3f} |")
    if eff_s is not None:
        lines += ["", "## Contrastive minus supervised", "",
                  "Positive loss_reduction means the contrastive model lost less performance under that degradation.", "",
                  "| modality | labels | condition | score gain | loss reduction |", "|---|---|---|---|---|"]
        for _, r in eff_s.iterrows():
            lines.append(f"| {r.modality} | {r.label_fraction:.0%} | {r.condition} | {r.score_gain:+.3f} ({r.score_gain_sd:.3f}) | "
                         f"{r.loss_reduction:+.3f} ({r.loss_reduction_sd:.3f}) |")
    lines += ["", "## Modality advantage A(d)", "", "| labels | method | condition | A(d) | best single (count) |",
              "|---|---|---|---|---|"]
    for _, r in A_s.iterrows():
        lines.append(f"| {r.label_fraction:.0%} | {r.method} | {r.condition} | {r.A:+.3f} ({r.A_sd:.3f}) | {r.best_single_counts} |")
    open(os.path.join(out, "summary.md"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
