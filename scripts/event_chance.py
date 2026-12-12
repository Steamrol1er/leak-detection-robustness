"""Event recall that false alarms alone would give, for every model of the main runs (no training).

Event recall counts any alarm that starts after the onset. Chance recall is the same count in the leak-free test scenarios
of the same split and condition, with every real onset laid over each of them. Two thresholds: the main one (best F1 on
clean validation data) and the alarm budget (at most 0.05 false alarms per leak-free day on validation data).
Run: python scripts/event_chance.py  ->  results_r5/event_chance.csv
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
import analyse_round5 as A  # noqa: E402
from metrics import alarms, event_metrics  # noqa: E402

cfg = A.CFG
scen = {s.index: s for s in A.load_scenarios(cfg, os.path.join(ROOT, cfg["generation"]["out_dir"]))}
stride, k, w = cfg["data"]["eval_stride"], cfg["evaluation"]["alarm_consecutive"], cfg["data"]["window_steps"]
step_h = cfg["generation"]["step_minutes"] / 60
ends = np.arange(w - 1, next(iter(scen.values())).labels.shape[0], stride)
raw = A.raw().set_index(["arm", "split", "modality", "label_fraction", "method", "cond"]).event_recall
rows = []
for arm in ("standard", "robust"):
    for f in sorted(glob.glob(os.path.join(ROOT, "results_r5", arm, "split_*", "scores", "*.npz"))):
        split = int(f.split(os.sep)[-3].split("_")[1])
        _, modality, frac, method = os.path.basename(f)[:-4].split("_", 3)
        z = np.load(f)
        test = [scen[int(i)] for i in z["test_index"]]
        leak, free = [i for i, s in enumerate(test) if s.has_leak], [i for i, s in enumerate(test) if not s.has_leak]
        on = np.array([test[i].onset for i in leak])
        for c in [c for c in z.files if ":" in c and "+" not in c]:
            p = z[c].astype(np.float32) / 65535
            for name, thr in (("main", float(z["thr_clean"])), ("budget", float(z["thr_budget_damaged"]))):
                m = event_metrics([(p[i], ends, s.onset if s.has_leak else None, stride) for i, s in enumerate(test)], thr, k, step_h)
                got = []
                for i in free:
                    a = alarms(p[i], thr, k)
                    rise = ends[a & ~np.r_[False, a[:-1]]]  # same rule as event_metrics
                    got.append([(rise >= o).any() for o in on])
                rows.append(dict(arm=arm, split=split, modality=modality, frac=float(frac), method=method, cond=c, threshold=name,
                                 recall=m["event_recall"], chance=float(np.mean(got)), false_alarms=m["false_alarms_per_day"],
                                 delay=m["median_delay_h"], saved=raw.get((arm, split, modality, float(frac), method, c), np.nan)))
d = pd.DataFrame(rows)
main = d[d.threshold == "main"]
gap = (main.recall - main.saved).abs()
assert gap.notna().all() and gap.mean() < 0.002 and gap.max() < 0.07, (gap.isna().sum(), gap.mean(), gap.max())  # 16-bit scores
print("recall against the saved results: mean gap", round(gap.mean(), 5), "largest", round(gap.max(), 3))
d.to_csv(os.path.join(ROOT, "results_r5", "event_chance.csv"), index=False)
