"""Round 11: the second drift check (round 9's screen v2) combined with drift-and-frozen training (round 10).

Retrains the round-10 fused supervised detector (configs/r10_robust_drift_frozen.yaml, same seeds and thread count),
keeps the models, scores every test condition unscreened and behind both screens, and compares split by split, with
intervals corrected for overlapping test sets, against round 9's robust detector behind the same screen.
Run: python scripts/round11.py train [workers]  ->  results_r11/models/both_split_<k>.pt
     python scripts/round11.py score [workers]  ->  results_r11/split_<k>.npz (+ .json flags)
     python scripts/round11.py analyse          ->  results_r11/metrics.csv, summary.json
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
import round9 as R9  # noqa: E402

OUT = os.path.join(ROOT, "results_r11")
CFG = os.path.join(ROOT, "configs", "r10_robust_drift_frozen.yaml")


def setup(k):
    from data import Normaliser, channel_groups, load_scenarios, split_scenarios
    cfg = yaml.safe_load(open(CFG))
    cfg["data"]["split_seed"] = 100 + k
    parts = split_scenarios(load_scenarios(cfg, os.path.join(ROOT, cfg["generation"]["out_dir"])), cfg)
    ref = int(cfg["data"]["baseline_days"] * 24 * 60 / cfg["generation"]["step_minutes"])
    return cfg, parts, Normaliser(parts["train"], ref), channel_groups(cfg), ref


# round 9's train and score steps, pointed at this config and folder (they look these names up at call time)
R9.setup, R9.OUT, R9.MODELS, R9.ARMS = setup, OUT, os.path.join(OUT, "models"), ("both",)


def fan_out(cmd, done, workers):
    env = {**os.environ, "TORCH_THREADS": "2", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "PYTHONIOENCODING": "utf-8"}
    os.makedirs(R9.MODELS, exist_ok=True)

    def one(k):
        if os.path.exists(done(k)):
            return 0
        with open(os.path.join(OUT, f"{cmd}_split_{k}.log"), "a") as log:
            code = subprocess.call([sys.executable, os.path.abspath(__file__), cmd + "_job", str(k)], cwd=ROOT, env=env,
                                   stdout=log, stderr=subprocess.STDOUT)
        print(f"{cmd} split {k}: exit {code}", flush=True)
        return code

    with ThreadPoolExecutor(workers) as pool:
        codes = list(pool.map(one, range(5)))
    print("ALL DONE" if not any(codes) else f"FAILED: {sum(c != 0 for c in codes)} jobs", flush=True)


def analyse():
    import pandas as pd
    from corrected_intervals import both
    from metrics import event_metrics, window_metrics
    import degradations as D

    rows, repro = [], []
    for k in range(5):
        cfg, parts, norm, groups, ref = setup(k)
        k_alarm, stride, step_h = cfg["evaluation"]["alarm_consecutive"], cfg["data"]["eval_stride"], cfg["generation"]["step_minutes"] / 60
        z = np.load(os.path.join(OUT, f"split_{k}.npz"))
        assert list(z["test_index"]) == [s.index for s in parts["test"]]
        ends, onsets, thr = z["ends"], z["test_onset"], float(z["thr_both"])
        for name, level in D.conditions(cfg):
            key = f"{name}:{level}"
            y = z[f"{key}|y"]
            for v in ("raw", "v1", "v2"):
                sc = z[f"{key}|both|{v}"].astype(float)
                per = [(sc[i], ends, (o if o >= 0 else None), stride) for i, o in enumerate(onsets)]
                rows.append(dict(split=k, cond=key, variant=f"both_{v}", **window_metrics(sc.ravel(), y.ravel(), thr),
                                 **event_metrics(per, thr, k_alarm, step_h)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "metrics.csv"), index=False)
    # the retrained models must reproduce round 10's unscreened scores
    r10 = pd.concat([pd.read_csv(os.path.join(ROOT, "results_r10", "robust_drift_frozen", f"split_{k}", "raw_results.csv"))
                     .assign(split=k) for k in range(5)])
    r10["cond"] = r10.degradation + ":" + r10.level.astype(str)
    m = df[df.variant == "both_raw"].merge(r10[["split", "cond", "f1"]], on=["split", "cond"], suffixes=("", "_r10"))
    repro = float((m.f1 - m.f1_r10).abs().max())
    r9 = pd.read_csv(os.path.join(ROOT, "results_r9", "metrics.csv"))
    out = dict(repro_max_f1_diff=repro, conds={})
    for c in sorted(set(df.cond) & set(r9.cond)):
        new = df[df.cond == c].pivot(index="split", columns="variant", values="f1")
        old = r9[r9.cond == c].pivot(index="split", columns="variant", values="f1")
        out["conds"][c] = dict(
            mean={v: round(float(new[v].mean()), 4) for v in new} | {"robust_v2": round(float(old.both_v2.mean()), 4),
                                                                      "robust_raw": round(float(old.both_raw.mean()), 4)},
            combined_minus_screen_only=both(new.both_v2 - old.both_v2),
            screen_gain_on_trained=both(new.both_v2 - new.both_raw))
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print("max |F1 - round 10| over all conditions, unscreened:", round(repro, 6))
    for c, v in out["conds"].items():
        g = v["combined_minus_screen_only"]["corrected"]
        print(f"{c:<22} robust+screen {v['mean']['robust_v2']:.3f}  trained+screen {v['mean']['both_v2']:.3f}  "
              f"diff {g[0]:+.3f} [{g[1]:+.3f}, {g[2]:+.3f}]  trained raw {v['mean']['both_raw']:.3f}")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    cmd = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    if cmd == "train_job":
        R9.train_job("both", int(sys.argv[2]))
    elif cmd == "score_job":
        R9.score_job(int(sys.argv[2]))
    elif cmd == "train":
        fan_out("train", lambda k: os.path.join(R9.MODELS, f"both_split_{k}.pt"), workers)
    elif cmd == "score":
        R9._selfcheck()
        fan_out("score", lambda k: os.path.join(OUT, f"split_{k}.npz"), workers)
    elif cmd == "analyse":
        analyse()
