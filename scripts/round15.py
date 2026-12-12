"""Round 15: two checks on the main contrast (damage in training versus contrastive pretraining), fused models, five splits.

1. Damage-aware pretraining. In the main runs the pretraining views never held missing readings, gaps or strong noise,
   so pretraining was compared with damage exposure without having had any. Here each view independently carries the
   robust-training corruption and loses a modality in 30% of windows; fine-tuning then uses clean or damaged labels.
2. Longer training with 5% labels. Nine scenarios give 12 updates per epoch, so early stopping ended those fits after a
   few dozen updates. Here the 5% set is repeated 20 times per epoch, which matches the updates per epoch at 100% labels.

Arms (pretraining | labelled stage): none, clean views, damaged views | clean, damaged. Same splits, seeds, schedule,
threshold rule and seeded test damage as round 5. The clean-view 5% arm is also rerun unchanged and must reproduce round 5.
Run: python scripts/round15.py run [workers]   ->  results_r15/split_<k>_<job>.csv (a finished arm is skipped)
     python scripts/round15.py analyse         ->  results_r15/summary.json
"""
import copy
import ctypes
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
OUT = os.path.join(ROOT, "results_r15")
REPEAT = 20  # 180 / 9 labelled scenarios
# job -> (pretraining views, [(arm name, labelled stage, label share, repeats)])
JOBS = {
    "damaged_views": ("damaged", [("ssl_damaged_views|standard", "standard", 1.0, 1), ("ssl_damaged_views|standard", "standard", 0.05, 1),
                                  ("ssl_damaged_views|robust", "robust", 1.0, 1), ("ssl_damaged_views|robust", "robust", 0.05, 1),
                                  ("ssl_damaged_views|standard", "standard", 0.05, REPEAT),
                                  ("ssl_damaged_views|robust", "robust", 0.05, REPEAT)]),
    "clean_views": ("clean", [("ssl_clean_views|standard", "standard", 0.05, 1),  # must reproduce round 5
                              ("ssl_clean_views|standard", "standard", 0.05, REPEAT)]),
    "none": (None, [("supervised|standard", "standard", 0.05, REPEAT), ("supervised|robust", "robust", 0.05, REPEAT)]),
}


def worker(job, k):
    import torch
    import run_experiment as R
    from data import Normaliser, build_set, channel_groups, labelled_subset, load_scenarios, split_scenarios
    from metrics import window_metrics
    from train import choose_threshold, predict_proba, pretrain_contrastive, train_detector
    torch.set_num_threads(2)
    cfgs = {}
    for regime in ("standard", "robust"):
        c = yaml.safe_load(open(os.path.join(ROOT, "configs", f"r5_{regime}.yaml")))
        c["data"]["split_seed"] = 100 + k
        c["evaluation"]["fill_variants"] = []
        cfgs[regime] = c
    cfg = cfgs["standard"]
    parts = split_scenarios(load_scenarios(cfg, os.path.join(ROOT, cfg["generation"]["out_dir"])), cfg)
    norm = Normaliser(parts["train"], int(cfg["data"]["baseline_days"] * 24 * 60 / cfg["generation"]["step_minutes"]))
    groups = channel_groups(cfg)
    keep = R.keep_for("both", groups)
    x_va, y_va = build_set(parts["val"], norm, cfg, cfg["data"]["eval_stride"], keep)

    path = os.path.join(OUT, f"split_{k}_{job}.csv")
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=["arm", "label_fraction", "repeat"])
    have = {(a, float(f), int(r)) for a, f, r in zip(done["arm"], done["label_fraction"], done["repeat"])}
    views, arms = JOBS[job]
    arms = [a for a in arms if (a[0], a[2], a[3]) not in have]
    if not arms:
        return
    pre = None
    if views:
        enc_path = os.path.join(OUT, "encoders", f"{job}_split_{k}.pt")
        c = copy.deepcopy(cfgs["robust" if views == "damaged" else "standard"])
        if views == "damaged":
            c["contrastive"].update(corrupt_views=True, per_view_dropout=True)
        if os.path.exists(enc_path):
            from models import build_encoder
            pre = build_encoder(c, 2 * len(keep)); pre.load_state_dict(torch.load(enc_path, weights_only=True))
        else:
            t0 = time.time()
            x_un, _ = build_set(parts["train"], norm, c, c["data"]["train_stride"], keep)
            pre = pretrain_contrastive(x_un, c, k, groups)
            torch.save(pre.state_dict(), enc_path)
            print(f"pretrained in {time.time() - t0:.0f}s", flush=True)
    for arm, regime, frac, rep in arms:
        t0 = time.time()
        c = cfgs[regime]
        x, y = build_set(labelled_subset(parts["train"], frac, k), norm, c, c["data"]["train_stride"], keep)
        x, y = np.tile(x, (rep, 1, 1)), np.tile(y, rep)
        model = train_detector(x, y, x_va, y_va, c, k, copy.deepcopy(pre), groups)
        p = predict_proba(model, x_va)
        thr = choose_threshold(p, y_va)
        rows = pd.DataFrame(R.evaluate(model, parts["test"], norm, groups, keep, thr, c))
        rows = rows.assign(split=k, arm=arm, label_fraction=frac, repeat=rep, threshold=thr, val_f1_clean=window_metrics(p, y_va, thr)["f1"])
        rows.to_csv(path, mode="a", header=not os.path.exists(path), index=False)
        print(f"{arm} {frac} x{rep}: clean F1 {rows.f1[0]:.4f}, {time.time() - t0:.0f}s", flush=True)


def run(workers):
    if os.name == "nt":  # stay awake, low priority, upper half of the logical processors; child processes inherit the last two
        k32 = ctypes.windll.kernel32
        k32.SetThreadExecutionState(0x80000000 | 0x00000001)
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        h = ctypes.c_void_p(k32.GetCurrentProcess())
        assert k32.SetPriorityClass(h, 0x40) and k32.SetProcessAffinityMask(h, ctypes.c_size_t(0xFF00))
    os.makedirs(os.path.join(OUT, "encoders"), exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "PYTHONIOENCODING": "utf-8"}

    def one(a):
        with open(os.path.join(OUT, f"split_{a[1]}_{a[0]}.log"), "a") as log:
            code = subprocess.call([sys.executable, os.path.abspath(__file__), "worker", a[0], str(a[1])], cwd=ROOT, env=env,
                                   stdout=log, stderr=subprocess.STDOUT)
        print(a, "exit", code, flush=True)
        return code
    with ThreadPoolExecutor(workers) as pool:
        codes = list(pool.map(one, [(j, k) for j in JOBS for k in range(5)]))
    print("ALL DONE" if not any(codes) else f"FAILED: {sum(c != 0 for c in codes)}", flush=True)


def analyse():
    import analyse_round5 as A
    from corrected_intervals import NB, ci
    new = pd.concat(pd.read_csv(os.path.join(OUT, f"split_{k}_{j}.csv")) for j in JOBS for k in range(5))
    new["cond"] = new.degradation + ":" + new.level.astype(str)
    old = A.raw()
    old = old[(old.modality == "both") & old.arm.isin(["standard", "robust"])].assign(repeat=1)
    old["arm"] = old.method.map({"supervised": "supervised|", "contrastive": "ssl_clean_views|"}) + old.arm
    cols = ["arm", "label_fraction", "repeat", "split", "degradation", "level", "f1", "auprc"]
    chk = new[(new.arm == "ssl_clean_views|standard") & (new["repeat"] == 1)]
    key = ["split", "degradation", "level"]
    r5 = old[(old.arm == "ssl_clean_views|standard") & (old.label_fraction == 0.05)]
    norm_level = lambda d: d.assign(level=d.level.astype(str).str.replace(r"\.0$", "", regex=True)).set_index(key).f1
    gap = (norm_level(chk) - norm_level(r5)).dropna().abs()
    assert len(gap) == 23 * 5, len(gap)
    d = pd.concat([old[cols], new[(new.arm != "ssl_clean_views|standard") | (new["repeat"] > 1)][cols]])
    base = ["gaussian_noise", "random_missing", "block_gaps", "drift", "modality_loss"]
    dam = d[d.degradation.isin(base)].groupby(["arm", "label_fraction", "repeat", "split"])[["f1", "auprc"]].mean()
    cl = d[d.degradation == "clean"].groupby(["arm", "label_fraction", "repeat", "split"])[["f1", "auprc"]].mean()
    out = {"largest_gap_to_round5": float(gap.max()), "means": {}, "contrasts": {}}
    for key_, g in dam.groupby(level=[0, 1, 2]):
        assert len(g) == 5, key_
        out["means"]["|".join(map(str, key_))] = dict(damaged_f1=round(g.f1.mean(), 4), damaged_auprc=round(g.auprc.mean(), 4),
                                                      clean_f1=round(cl.loc[key_].f1.mean(), 4))
    pairs = {"damage in labels vs clean-view pretraining": ("supervised|robust", "ssl_clean_views|standard"),
             "damage in labels vs damaged-view pretraining": ("supervised|robust", "ssl_damaged_views|standard"),
             "damaged views vs clean views, clean labels": ("ssl_damaged_views|standard", "ssl_clean_views|standard"),
             "damaged views vs no pretraining, clean labels": ("ssl_damaged_views|standard", "supervised|standard"),
             "damaged views vs no pretraining, damaged labels": ("ssl_damaged_views|robust", "supervised|robust"),
             "damage in labels vs none, no pretraining": ("supervised|robust", "supervised|standard")}
    for name, (a, b) in pairs.items():
        for frac, rep in ((1.0, 1), (0.05, 1), (0.05, REPEAT)):
            for m in ("f1", "auprc"):
                for what, t in (("damaged", dam), ("clean", cl)):
                    diff = t.loc[(a, frac, rep)][m] - t.loc[(b, frac, rep)][m]
                    out["contrasts"][f"{name}|{frac}|x{rep}|{what}|{m}"] = ci(diff, corr=NB)
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(sys.argv[2], int(sys.argv[3]))
    elif sys.argv[1] == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    else:
        analyse()
