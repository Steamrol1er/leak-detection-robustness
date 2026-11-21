"""Round 8: switch to the pressure-only model when flow cannot be trusted.

No training. For each r5 split, the robust fused detector behind the fault screen (results_r6) hands over to the robust
pressure-only detector (results_r5 saved scores) from the first window in which the screen has flagged a flow meter or
every flow reading in the 24-h window is missing. Scores are divided by each model's own clean-validation threshold,
so one threshold (0.5 after halving) serves both.
Run: python scripts/round8_switch.py  ->  results_r8/summary.json
"""
import json
import os
import sys

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
import degradations as D  # noqa: E402
from data import Normaliser, channel_groups, load_scenarios, split_scenarios  # noqa: E402
from metrics import event_metrics, window_metrics  # noqa: E402

OUT = os.path.join(ROOT, "results_r8")


def switch_mask(m, flags, flow, ends, window):
    """(n_windows,) bool: True where the pressure-only model takes over (causal: uses flags raised up to each window end)."""
    t_flag = min([t for t, c, _ in flags if c in flow], default=np.inf)
    idx = ends[:, None] - np.arange(window - 1, -1, -1)[None, :]
    no_flow = (m[idx][:, :, flow] == 0).all(axis=(1, 2))
    return (ends >= t_flag) | no_flow


def main():
    import pandas as pd
    from scipy import stats
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "r5_robust.yaml")))
    scen = load_scenarios(cfg, os.path.join(ROOT, cfg["generation"]["out_dir"]))
    groups = channel_groups(cfg); flow = groups["flow"]
    k_alarm, stride, step_h = cfg["evaluation"]["alarm_consecutive"], cfg["data"]["eval_stride"], cfg["generation"]["step_minutes"] / 60
    window = cfg["data"]["window_steps"]
    ref = int(cfg["data"]["baseline_days"] * 24 * 60 / cfg["generation"]["step_minutes"])
    rows = []
    for k in range(5):
        cfg["data"]["split_seed"] = 100 + k
        parts = split_scenarios(scen, cfg)
        norm = Normaliser(parts["train"], ref)
        f6 = np.load(os.path.join(ROOT, "results_r6", f"robust_split_{k}.npz"))
        fl = json.load(open(os.path.join(ROOT, "results_r6", f"robust_split_{k}.json")))
        pz = np.load(os.path.join(ROOT, "results_r5", "robust", f"split_{k}", "scores", f"{k}_pressure_1.0_supervised.npz"))
        assert list(pz["test_index"]) == [s.index for s in parts["test"]] == [e["scenario"] for e in fl["clean:0"]]
        ends, onsets = f6["ends"], f6["test_onset"]
        tf, tp = float(f6["thr_clean"]), float(pz["thr_clean"])
        for name, level in D.conditions(cfg):
            key = f"{name}:{level}"
            pf, pp, y = f6[f"{key}|scr"].astype(float), pz[key].astype(float) / 65535, f6[f"{key}|y"]
            sw = np.stack([switch_mask(D.apply(norm.scenario(s), name, level, s.index, groups, cfg)[1], e["flags"], flow, ends, window)
                           for s, e in zip(parts["test"], fl[key])])
            if key == "clean:0":
                assert not sw.any()
            if key == "modality_loss:flow":
                assert sw.all()
            for v, (sc, th) in dict(fused_screened=(pf, tf), pressure_only=(pp, tp),
                                    switch=(np.clip(0.5 * np.where(sw, pp / tp, pf / tf), 0, 1), 0.5)).items():
                per = [(sc[i], ends, (o if o >= 0 else None), stride) for i, o in enumerate(onsets)]
                rows.append(dict(split=k, cond=key, variant=v, switched=float(sw.mean()),
                                 **window_metrics(sc.ravel(), y.ravel(), th), **event_metrics(per, th, k_alarm, step_h)))
    df = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, "metrics.csv"), index=False)
    cols = ["f1", "auprc", "event_recall", "false_alarms_per_day", "median_delay_h", "switched"]
    out = {"mean": {f"{c}|{v}": {m: round(float(g[m].mean()), 3) for m in cols} for (c, v), g in df.groupby(["cond", "variant"])}}

    def diff(a, b, c):
        x = df[df.cond == c]
        d = x[x.variant == a].set_index("split").f1 - x[x.variant == b].set_index("split").f1
        h = stats.t.ppf(0.975, 4) * d.std(ddof=1) / np.sqrt(5)
        return [round(float(d.mean()), 3), round(float(d.mean() - h), 3), round(float(d.mean() + h), 3)]

    out["switch_minus_fused"] = {c: diff("switch", "fused_screened", c) for c in sorted(df.cond.unique())}
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    for c in ("clean:0", "drift_inlet:2.0", "drift:2.0", "modality_loss:flow", "flatline:1", "flatline:3", "common_outage:0.5",
              "block_gaps:0.5", "random_missing:0.5", "gaussian_noise:1.0"):
        print(c, {v: out["mean"][f"{c}|{v}"]["f1"] for v in ("fused_screened", "pressure_only", "switch")},
              "switched %.2f" % out["mean"][f"{c}|switch"]["switched"], "diff", out["switch_minus_fused"][c])


if __name__ == "__main__":
    main()
