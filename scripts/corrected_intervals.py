"""Every five-split interval quoted in the paper, recomputed with the variance correction for overlapping test sets.

The five splits are independent random 60/20/20 draws from the same 300 scenarios, so their test sets overlap
(any two share about 13 of 60 scenarios) and the per-split results are not independent. The corrected resampled
t-test of Nadeau and Bengio (2003, Machine Learning 52, 239-281) replaces the variance of the mean, s^2 / J, with
(1/J + n_test/n_train) s^2; with J = 5, n_test = 60 and n_train = 180 every half-width grows by sqrt(1 + 5/3).
Each block also reports the uncorrected interval, which must reproduce the number currently in the paper.
Run: python scripts/corrected_intervals.py  ->  results_r5/corrected_intervals.json
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import analyse_round5 as A  # noqa: E402

J, N_TEST, N_TRAIN = 5, 60, 180
NB = float(np.sqrt(1 + J * N_TEST / N_TRAIN))


def ci(x, level=0.95, corr=1.0):
    x = np.asarray(x, float)
    assert len(x) == J, len(x)
    h = stats.t.ppf((1 + level) / 2, J - 1) * x.std(ddof=1) / np.sqrt(J) * corr
    return [round(float(x.mean()), 4), round(float(x.mean() - h), 4), round(float(x.mean() + h), 4)]


def both(x, level=0.95):
    return dict(naive=ci(x, level), corrected=ci(x, level, NB))


RUNS = {"standard": "results_r5/standard", "robust": "results_r5/robust"}
BASE_CONDS = {"clean", "gaussian_noise", "random_missing", "block_gaps", "drift", "modality_loss"}  # the original 16


def load(run):  # the paper's figure code reads the main runs the same way
    files = sorted(glob.glob(os.path.join(ROOT, run, "split_*", "raw_results.csv")))
    df = pd.concat([pd.read_csv(f) for f in files])
    df = df[df.degradation.isin(BASE_CONDS)]
    assert len(files) == 5 and len(df) == 960 and df.seed.nunique() == 5, (run, len(files), len(df))
    return df


def ssl_effect(df):
    """Per seed: loss reduction = dS(supervised) - dS(contrastive), positive = contrastive lost less."""
    df = df.copy()
    df["c"] = np.where(df.degradation == "clean", "clean", df.degradation + ":" + df.level.astype(str))
    clean = df[df.c == "clean"].set_index(["seed", "modality", "label_fraction", "method"]).f1
    df["dS"] = df.set_index(["seed", "modality", "label_fraction", "method"]).index.map(clean) - df.f1
    p = df[df.c != "clean"].pivot_table(index=["seed", "modality", "label_fraction", "c"], columns="method", values="dS")
    e = (p.supervised - p.contrastive).rename("lr").reset_index()
    return e[~((e.modality != "both") & e.c.str.startswith("modality_loss"))]  # no inputs, or all of them: not a comparison


def pair(a, b, col, by):  # as in analyse_round5.main: per-split mean of paired differences over the original conditions
    p = a.merge(b, on=by + ["split"], suffixes=("_a", "_b"))
    p = p[[not A.degenerate(c, m) for c, m in zip(p.cond, p.modality)]]
    p = p[p.cond.str.split(":").str[0].isin(["gaussian_noise", "random_missing", "block_gaps", "drift", "modality_loss"])]
    return p.assign(diff=p[col + "_a"] - p[col + "_b"]).groupby("split")["diff"].mean()


def split_diff(df, key, a, b, col, where):
    x = df.query(where)
    return (x[x[key] == a].set_index("split")[col] - x[x[key] == b].set_index("split")[col]).dropna()


def main():
    out = {"factor": round(NB, 4)}
    d = A.raw()
    by = ["modality", "label_fraction", "method", "cond"]
    st, ro = d[d.arm == "standard"], d[d.arm == "robust"]
    out["robust_minus_standard"] = {m: both(pair(ro, st, m, by)) for m in ("f1", "auprc")}
    for arm in ("standard", "robust", "ssl_fixed_standard", "ssl_fixed_robust"):
        df = d[d.arm == arm]
        for frac in (0.05, 1.0):
            sub = df[df.label_fraction == frac]
            a, b = sub[sub.method == "contrastive"], sub[sub.method == "supervised"]
            for m in ("f1", "auprc"):
                out[f"ssl_damaged_gain|{arm}|{frac}|{m}"] = both(pair(a, b, m, ["modality", "label_fraction", "cond"]))

    # loss-reduction effect: equivalence interval (90%) and the per-comparison "reliable" counts (two standard errors)
    for key, run in RUNS.items():
        e = ssl_effect(load(run))
        out[f"ssl_loss_equivalence|{key}"] = both(e.groupby("seed").lr.mean(), 0.90)
        s = e.groupby(["modality", "label_fraction", "c"]).lr.agg(["mean", "std", "count"])
        se = s["std"] / np.sqrt(s["count"])
        out[f"ssl_reliable|{key}"] = {name: dict(cells=int(len(s)), better=int((s["mean"] > 2 * f * se).sum()),
                                                 worse=int((s["mean"] < -2 * f * se).sum()))
                                      for name, f in (("naive", 1.0), ("corrected", NB))}

    # round 6: fault screen gains (robust regime); round 9: second drift check; round 7: small-leak training
    r6 = pd.read_csv(os.path.join(ROOT, "results_r6", "metrics.csv"))
    for c in ("flatline:1", "flatline:3"):
        out[f"screen_gain|{c}"] = both(split_diff(r6, "variant", "screened", "raw", "f1", f"regime == 'robust' and cond == '{c}'"))
    r9 = pd.read_csv(os.path.join(ROOT, "results_r9", "metrics.csv"))
    for c in ("drift:2.0", "drift_node:2.0", "drift_inlet:2.0", "clean:0"):
        out[f"second_check_gain|{c}"] = both(split_diff(r9, "variant", "both_v2", "both_v1", "f1", f"cond == '{c}'"))
    r7 = pd.read_csv(os.path.join(ROOT, "results_r7", "metrics.csv"))
    out["small_training_gain|event_recall"] = both(split_diff(r7, "arm", "small", "burst_control", "event_recall",
                                                              "cond == 'small/clean:0'"))
    json.dump(out, open(os.path.join(ROOT, "results_r5", "corrected_intervals.json"), "w"), indent=1)
    w = max(map(len, out))
    for k, v in out.items():
        print(f"{k:<{w}}  {v}")


if __name__ == "__main__":
    main()
