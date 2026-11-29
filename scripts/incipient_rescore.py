"""Re-score the saved round-5 window scores with the growth phase of incipient leaks set aside.

Incipient leaks grow from almost nothing to full size between onset and peak (median about 5 days) but are labelled
as leaks from onset, so early windows count as misses for every method. This script reports, from the saved scores
and the unchanged clean-validation thresholds (no retraining):
  * window F1 and AUPRC with the windows between onset and peak of incipient leaks left out of scoring;
  * event recall and median delay separately for abrupt and incipient leaks.
Run: python scripts/incipient_rescore.py  ->  results_r5/incipient_rescore.csv and .json
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import analyse_round5 as A  # noqa: E402
from metrics import event_metrics, window_metrics  # noqa: E402  (analyse_round5 puts src on the path)

ARMS = ("standard", "robust")
CONDS = ("clean:0", "gaussian_noise:0.5", "random_missing:0.5", "block_gaps:0.5", "modality_loss:flow")


def main():
    cfg = A.CFG
    scen = {s.index: s for s in A.load_scenarios(cfg, os.path.join(ROOT, cfg["generation"]["out_dir"]))}
    stride, k, w = cfg["data"]["eval_stride"], cfg["evaluation"]["alarm_consecutive"], cfg["data"]["window_steps"]
    step_h = cfg["generation"]["step_minutes"] / 60
    T = next(iter(scen.values())).labels.shape[0]
    ends = np.arange(w - 1, T, stride)
    raw = A.raw().set_index(["arm", "split", "modality", "label_fraction", "method", "cond"])
    rows = []
    for arm in ARMS:
        for f in sorted(glob.glob(os.path.join(ROOT, "results_r5", arm, "split_*", "scores", "*.npz"))):
            split = int(f.split(os.sep)[-3].split("_")[1])
            seed, modality, frac, method = os.path.basename(f)[:-4].split("_", 3)
            z = np.load(f)
            test = [scen[int(i)] for i in z["test_index"]]
            thr = float(z["thr_clean"])
            y = np.stack([s.labels[ends] for s in test])
            growth = np.zeros_like(y, dtype=bool)  # windows ending between onset and peak of an incipient leak
            for i, s in enumerate(test):
                if s.has_leak and s.meta["leak"]["type"] == "incipient":
                    growth[i] = (ends >= s.meta["leak"]["onset_step"]) & (ends < s.meta["leak"]["peak_step"])
            for c in CONDS:
                p = z[c].astype(np.float32) / 65535
                full = window_metrics(p.ravel(), y.ravel(), thr)
                keep = ~growth.ravel()
                trim = window_metrics(p.ravel()[keep], y.ravel()[keep], thr)
                row = dict(arm=arm, split=split, modality=modality, frac=float(frac), method=method, cond=c,
                           f1=full["f1"], f1_reported=float(raw.loc[(arm, split, modality, float(frac), method, c), "f1"]),
                           f1_no_growth=trim["f1"], auprc=full["auprc"], auprc_no_growth=trim["auprc"])
                for kind in ("abrupt", "incipient"):
                    per = [(p[i], ends, s.onset, stride) for i, s in enumerate(test)
                           if s.has_leak and s.meta["leak"]["type"] == kind]
                    m = event_metrics(per, thr, k, step_h)
                    row[f"recall_{kind}"], row[f"delay_{kind}"], row[f"n_{kind}"] = m["event_recall"], m["median_delay_h"], len(per)
                rows.append(row)
    d = pd.DataFrame(rows)
    # the saved scores are stored as 16-bit integers; they must reproduce the reported F1
    assert (d.f1 - d.f1_reported).abs().max() < 0.01, (d.f1 - d.f1_reported).abs().max()
    d.to_csv(os.path.join(ROOT, "results_r5", "incipient_rescore.csv"), index=False)
    cols = ["f1", "f1_no_growth", "auprc", "auprc_no_growth", "recall_abrupt", "recall_incipient", "delay_abrupt",
            "delay_incipient"]
    g = d.groupby(["arm", "modality", "frac", "method", "cond"])[cols].mean().round(3)
    out = {"|".join(map(str, key)): v.to_dict() for key, v in g.iterrows()}
    n = d.groupby(["arm", "split", "modality", "frac", "method"]).first()[["n_abrupt", "n_incipient"]].sum() / (len(ARMS) * 12)
    out["leaks_per_test_set_total"] = {k_: float(v) for k_, v in n.items()}
    out["mean_f1_change_all_models"] = {c: round(float((v.f1_no_growth - v.f1).mean()), 3) for c, v in d.groupby("cond")}
    json.dump(out, open(os.path.join(ROOT, "results_r5", "incipient_rescore.json"), "w"), indent=1)
    for key in ("standard|both|1.0|supervised|clean:0", "robust|both|1.0|supervised|clean:0",
                "robust|both|1.0|supervised|random_missing:0.5", "robust|both|1.0|supervised|modality_loss:flow"):
        print(key, out[key])
    print("mean F1 change, all models:", out["mean_f1_change_all_models"])
    print("leaks over the five test sets (abrupt/incipient):", out["leaks_per_test_set_total"])


if __name__ == "__main__":
    main()
