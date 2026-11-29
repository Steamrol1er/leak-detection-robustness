"""Round 10 against round 5: fused supervised detector (100% labels), robust training with and without drift and
frozen sensors in training, paired by split, with intervals corrected for overlapping test sets.
Run after scripts/run_round10.py  ->  results_r10/summary.json
"""
import glob
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from corrected_intervals import both  # noqa: E402

SEL = "modality == 'both' and label_fraction == 1.0 and method == 'supervised'"


def load(path):
    files = sorted(glob.glob(os.path.join(ROOT, path, "split_*", "raw_results.csv")))
    assert len(files) == 5, (path, len(files))
    d = pd.concat([pd.read_csv(f).assign(split=int(f.split(os.sep)[-2].split("_")[1])) for f in files]).query(SEL)
    d["cond"] = d.degradation + ":" + d.level.astype(str)
    return d.set_index(["split", "cond"])


def main():
    new, old = load(os.path.join("results_r10", "robust_drift_frozen")), load(os.path.join("results_r5", "robust"))
    rule = pd.concat([pd.read_csv(f).assign(split=i) for i, f in
                      enumerate(sorted(glob.glob(os.path.join(ROOT, "results_r5", "rule", "split_*.csv"))))])
    rule["cond"] = rule.degradation + ":" + rule.level.astype(str)
    night = rule[rule.rule == "night_flow"].groupby("cond").f1.mean()
    out = {}
    for c in sorted(set(new.index.get_level_values("cond"))):
        a, b = new.xs(c, level="cond"), old.xs(c, level="cond")
        diff = (a.f1 - b.f1).dropna()
        out[c] = dict(robust=round(float(b.f1.mean()), 3), drift_frozen=round(float(a.f1.mean()), 3),
                      drift_frozen_sd=round(float(a.f1.std(ddof=1)), 3), gain=both(diff),
                      night_rule=round(float(night.get(c, float("nan"))), 3),
                      auprc=[round(float(b.auprc.mean()), 3), round(float(a.auprc.mean()), 3)],
                      false_alarms=[round(float(b.false_alarms_per_day.mean()), 3),
                                    round(float(a.false_alarms_per_day.mean()), 3)])
    json.dump(out, open(os.path.join(ROOT, "results_r10", "summary.json"), "w"), indent=1)
    for c, v in out.items():
        g = v["gain"]["corrected"]
        print(f"{c:<22} robust {v['robust']:.3f}  +drift/frozen {v['drift_frozen']:.3f}  gain {g[0]:+.3f} "
              f"[{g[1]:+.3f}, {g[2]:+.3f}]  rule {v['night_rule']:.3f}  FA/day {v['false_alarms']}")


if __name__ == "__main__":
    main()
