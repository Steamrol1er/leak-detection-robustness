"""Summarise results_r5: means over the five splits, paired differences, recalibration, alarm budget, leak-size strata.

Run after scripts/run_round5.py and scripts/rule_baseline.py r5  ->  results_r5/summary.json
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import yaml
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from data import load_scenarios  # noqa: E402
from metrics import event_metrics, window_metrics  # noqa: E402

R5 = os.path.join(ROOT, "results_r5")
METRICS = ["f1", "auprc", "event_recall", "median_delay_h", "false_alarms_per_day"]
BANDS = [("under 30 l/s", 0, 30), ("30 to 150 l/s", 30, 150), ("over 150 l/s", 150, 1e9)]
CFG = yaml.safe_load(open(os.path.join(ROOT, "configs", "r5_standard.yaml")))


def raw():
    rows = []
    for f in glob.glob(os.path.join(R5, "*", "split_*", "raw_results.csv")):
        d = pd.read_csv(f)
        d["arm"] = f.split(os.sep)[-3]
        d["split"] = int(f.split(os.sep)[-2].split("_")[1])
        rows.append(d)
    d = pd.concat(rows)
    d["cond"] = d.degradation + ":" + d.level.astype(str)
    return d


def ci(x, level=0.95):
    x = np.asarray(x, float)
    h = stats.t.ppf((1 + level) / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return dict(mean=round(float(x.mean()), 4), lo=round(float(x.mean() - h), 4), hi=round(float(x.mean() + h), 4), n=len(x))


def degenerate(c, modality):
    return modality != "both" and c.startswith("modality_loss")


def peak_leak_flow(s):
    """Orifice equation with WNTR's defaults (Cd 0.75, exponent 0.5) at the leak node's final pressure, in l/s."""
    z = np.load(s_path(s))
    p = float(z["pressure"][-1, s.meta["nodes"].index(s.meta["leak"]["node"])])
    return 1000 * 0.75 * s.meta["leak"]["area_m2"] * np.sqrt(2 * 9.81 * max(p, 0))


def s_path(s):
    return os.path.join(ROOT, CFG["generation"]["out_dir"], f"scenario_{s.index:04d}.npz")


def derived():
    """From saved window scores: F1 at the damage-tuned threshold, alarm-budget recall, and event results by leak size."""
    scen = {s.index: s for s in load_scenarios(CFG, os.path.join(ROOT, CFG["generation"]["out_dir"]))}
    flow = {i: peak_leak_flow(s) for i, s in scen.items() if s.has_leak}
    stride, k, w = CFG["data"]["eval_stride"], CFG["evaluation"]["alarm_consecutive"], CFG["data"]["window_steps"]
    step_h = CFG["generation"]["step_minutes"] / 60
    T = next(iter(scen.values())).labels.shape[0]
    ends = np.arange(w - 1, T, stride)
    rows, bands = [], []
    for f in sorted(glob.glob(os.path.join(R5, "*", "split_*", "scores", "*.npz"))):
        arm, split = f.split(os.sep)[-4], int(f.split(os.sep)[-3].split("_")[1])
        seed, modality, frac, method = os.path.basename(f)[:-4].split("_", 3)
        z = np.load(f)
        test = [scen[int(i)] for i in z["test_index"]]
        y = np.concatenate([s.labels[ends] for s in test])
        conds = [c for c in z.files if ":" in c]
        for c in conds:
            arr = z[c].astype(np.float32) / 65535
            per = [(arr[i], ends, s.onset, stride) for i, s in enumerate(test)]
            row = dict(arm=arm, split=split, modality=modality, frac=float(frac), method=method, cond=c)
            row["f1_damaged_thr"] = window_metrics(arr.ravel(), y, float(z["thr_damaged"]))["f1"]
            b = event_metrics(per, float(z["thr_budget_damaged"]), k, step_h)
            row["budget_recall"], row["budget_fa"], row["budget_delay"] = b["event_recall"], b["false_alarms_per_day"], b["median_delay_h"]
            rows.append(row)
            if modality == "both" and float(frac) == 1.0 and method == "supervised":
                for name, lo, hi in BANDS:
                    sel = [p for p, s in zip(per, test) if s.has_leak and lo <= flow[s.index] < hi]
                    if sel:
                        m = event_metrics(sel, float(z["thr_budget_damaged"]), k, step_h)
                        bands.append(dict(arm=arm, split=split, cond=c, band=name, n=len(sel), recall=m["event_recall"], delay=m["median_delay_h"]))
    return pd.DataFrame(rows), pd.DataFrame(bands), flow




def main():
    d = raw()
    out = {"models": int(d.groupby(["arm", "split", "modality", "label_fraction", "method"]).ngroups)}
    g = d.groupby(["arm", "modality", "label_fraction", "method", "cond"])
    out["cells"] = {"|".join(map(str, k)): {m: [round(float(v[m].mean()), 3), round(float(v[m].std(ddof=1)), 3)] for m in METRICS}
                    for k, v in g if len(v) == 5}
    assert all(len(v) == 5 for _, v in g), "an arm is missing a split"

    # paired across splits: robust minus standard, and contrastive minus supervised, excluding degenerate cells
    def pair(a, b, col, by):
        p = a.merge(b, on=by + ["split"], suffixes=("_a", "_b"))
        p = p[[not degenerate(c, m) for c, m in zip(p.cond, p.modality)]]
        p = p[p.cond.str.split(":").str[0].isin(["gaussian_noise", "random_missing", "block_gaps", "drift", "modality_loss"])]
        return p.assign(diff=p[col + "_a"] - p[col + "_b"]).groupby("split")["diff"].mean()

    by = ["modality", "label_fraction", "method", "cond"]
    st, ro = d[d.arm == "standard"], d[d.arm == "robust"]
    out["robust_minus_standard"] = {m: ci(pair(ro, st, m, by)) for m in ("f1", "auprc")}
    out["ssl_minus_sup"] = {}
    for name, df in (("standard", st), ("robust", ro)):
        for frac in (0.05, 1.0):
            sub = df[df.label_fraction == frac]
            a, b = sub[sub.method == "contrastive"], sub[sub.method == "supervised"]
            bym = ["modality", "label_fraction", "cond"]
            for m in ("f1", "auprc"):
                p = pair(a, b, m, bym)
                out["ssl_minus_sup"][f"{name}|{frac}|{m}"] = {**ci(p), **{"ci90": ci(p, 0.90)}}

    dv, bands, flow = derived()
    dv.to_csv(os.path.join(R5, "derived.csv"), index=False)
    bands.to_csv(os.path.join(R5, "leak_bands.csv"), index=False)
    gd = dv.groupby(["arm", "modality", "frac", "method", "cond"])
    out["derived"] = {"|".join(map(str, k)): {c: round(float(v[c].mean()), 3) for c in ("f1_damaged_thr", "budget_recall", "budget_fa", "budget_delay")}
                      for k, v in gd}
    gb = bands.groupby(["arm", "cond", "band"])
    out["bands"] = {"|".join(k): dict(recall=round(float(v.recall.mean()), 3), delay=round(float(v.delay.mean()), 1), leaks=int(v.n.sum())) for k, v in gb}
    fl = np.array(list(flow.values()))
    out["leak_flow_ls"] = dict(min=round(float(fl.min()), 1), median=round(float(np.median(fl)), 1), max=round(float(fl.max()), 1))

    rule = pd.concat([pd.read_csv(f).assign(split=i) for i, f in enumerate(sorted(glob.glob(os.path.join(R5, "rule", "split_*.csv"))))])
    rule["cond"] = rule.degradation + ":" + rule.level.astype(str)
    out["rule"] = {f"{r}|{c}": {m: round(float(v[m].mean()), 3) for m in METRICS} for (r, c), v in rule.groupby(["rule", "cond"])}
    json.dump(out, open(os.path.join(R5, "summary.json"), "w"), indent=1)
    print("models", out["models"], "cells", len(out["cells"]))


if __name__ == "__main__":
    main()
