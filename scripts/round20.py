"""Round 20: does contrastive pretraining help once it has far more unlabelled data than the labelled stage?

In every earlier run pretraining saw the same 180 training scenarios as the 100% arms. Here 600 more scenarios from the same
generator (new seed) join them without labels, so pretraining sees 780. Views are clean or damaged (as in round 15); the
labelled stage uses 5% or 100% of the labels, clean or damaged windows, and the 5% arms also train with 20 times the steps.
Splits, seeds, schedule, thresholds and test damage are those of rounds 5 and 15, whose arms are the comparison.
Pretraining keeps its 40 epochs, so more data also means more pretraining steps.

Fixed before running. Main outcome: F1 over the 15 original conditions, 5% labels, damaged labelled windows, 20 times the steps,
damaged-view pretraining on 780 scenarios minus no pretraining (round 15). Everything else is secondary.

Run: python scripts/round20.py run [workers] [first|second]   ->  results_r20/split_<k>_<views>.csv (a finished arm is skipped)
     python scripts/round20.py analyse                        ->  results_r20/summary.json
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
OUT = os.path.join(ROOT, "results_r20")
EXTRA, N_EXTRA = "data/scenarios_unlabelled", 600
VIEWS = ("damaged", "clean")
ARMS = [("robust", 0.05, 20), ("standard", 0.05, 20), ("robust", 0.05, 1), ("standard", 0.05, 1), ("robust", 1.0, 1), ("standard", 1.0, 1)]


def config(regime, k):
    c = yaml.safe_load(open(os.path.join(ROOT, "configs", f"r5_{regime}.yaml")))
    c["data"]["split_seed"] = 100 + k
    c["evaluation"]["fill_variants"] = []
    return c


def worker(views, k):
    import torch
    import run_experiment as R
    from data import Normaliser, build_set, channel_groups, labelled_subset, load_scenarios, split_scenarios
    from train import choose_threshold, predict_proba, pretrain_contrastive, train_detector
    torch.set_num_threads(2)
    cfgs = {r: config(r, k) for r in ("standard", "robust")}
    cfg = cfgs["standard"]
    parts = split_scenarios(load_scenarios(cfg, os.path.join(ROOT, cfg["generation"]["out_dir"])), cfg)
    norm, groups = Normaliser(parts["train"], int(cfg["data"]["baseline_days"] * 48)), channel_groups(cfg)
    keep = R.keep_for("both", groups)
    x_va, y_va = build_set(parts["val"], norm, cfg, cfg["data"]["eval_stride"], keep)
    enc_path = os.path.join(OUT, "encoders", f"{views}_split_{k}.pt")
    if os.path.exists(enc_path):
        pre = torch.load(enc_path, weights_only=False)
    else:
        t0, c = time.time(), copy.deepcopy(cfgs["robust" if views == "damaged" else "standard"])
        if views == "damaged":
            c["contrastive"].update(corrupt_views=True, per_view_dropout=True)
        extra = load_scenarios(cfg, os.path.join(ROOT, EXTRA))
        assert len(extra) == N_EXTRA
        pre = pretrain_contrastive(build_set(parts["train"] + extra, norm, c, c["data"]["train_stride"], keep)[0], c, k, groups)
        torch.save(pre, enc_path)
        print(f"pretrained in {time.time() - t0:.0f}s", flush=True)
    path = os.path.join(OUT, f"split_{k}_{views}.csv")
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=["regime", "label_fraction", "repeat"])
    have = {(r, float(f), int(n)) for r, f, n in zip(done["regime"], done["label_fraction"], done["repeat"])}
    for regime, frac, rep in ARMS:
        if (regime, frac, rep) in have:
            continue
        t0, c = time.time(), cfgs[regime]
        x, y = build_set(labelled_subset(parts["train"], frac, k), norm, c, c["data"]["train_stride"], keep)
        model = train_detector(np.tile(x, (rep, 1, 1)), np.tile(y, rep), x_va, y_va, c, k, copy.deepcopy(pre), groups)
        rows = R.evaluate(model, parts["test"], norm, groups, keep, choose_threshold(predict_proba(model, x_va), y_va), c)
        pd.DataFrame(rows).assign(split=k, views=views, regime=regime, label_fraction=frac, repeat=rep).to_csv(
            path, mode="a", header=not os.path.exists(path), index=False)
        print(f"{regime} {frac} x{rep}: clean F1 {rows[0]['f1']:.4f}, {time.time() - t0:.0f}s", flush=True)


def run(workers, half):
    if os.name == "nt":  # stay awake, low priority, half of the logical processors; child processes inherit the last two
        k32 = ctypes.windll.kernel32
        k32.SetThreadExecutionState(0x80000000 | 0x00000001)
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        h = ctypes.c_void_p(k32.GetCurrentProcess())
        assert k32.SetPriorityClass(h, 0x40) and k32.SetProcessAffinityMask(h, ctypes.c_size_t(dict(first=0xFF, second=0xFF00)[half]))
    os.makedirs(os.path.join(OUT, "encoders"), exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "PYTHONIOENCODING": "utf-8"}
    if not os.path.exists(os.path.join(ROOT, EXTRA, f"scenario_{N_EXTRA - 1:04d}.npz")):
        c = config("standard", 0)
        c["seed"] = 20260  # the main scenarios use 2026
        c["generation"].update(out_dir=EXTRA, n_scenarios=N_EXTRA, workers=8)
        path = os.path.join(OUT, "gen.yaml")
        yaml.safe_dump(c, open(path, "w"))
        with open(os.path.join(OUT, "gen.log"), "a") as log:
            subprocess.check_call([sys.executable, os.path.join(ROOT, "src", "generate_scenarios.py"), "--config", path], cwd=ROOT,
                                  env={**env, "OMP_NUM_THREADS": "1"}, stdout=log, stderr=subprocess.STDOUT)
        print("extra scenarios ready", flush=True)

    def one(a):
        with open(os.path.join(OUT, f"split_{a[1]}_{a[0]}.log"), "a") as log:
            code = subprocess.call([sys.executable, os.path.abspath(__file__), "worker", a[0], str(a[1])], cwd=ROOT, env=env,
                                   stdout=log, stderr=subprocess.STDOUT)
        print(a, "exit", code, flush=True)
        return code
    with ThreadPoolExecutor(workers) as pool:
        codes = list(pool.map(one, [(v, k) for v in VIEWS for k in range(5)]))
    if any(codes):
        sys.exit(f"FAILED: {sum(c != 0 for c in codes)}")
    print("ALL DONE", flush=True)
    analyse()


def analyse():
    import analyse_round5 as A
    from corrected_intervals import NB, ci
    base = ["gaussian_noise", "random_missing", "block_gaps", "drift", "modality_loss"]
    cols = ["pre", "regime", "label_fraction", "repeat", "split", "degradation", "f1"]
    new = pd.concat([pd.read_csv(os.path.join(OUT, f"split_{k}_{v}.csv")) for v in VIEWS for k in range(5)])
    new["pre"] = "780 " + new["views"]
    r15 = pd.concat([pd.read_csv(os.path.join(ROOT, "results_r15", f"split_{k}_{j}.csv"))
                     for k in range(5) for j in ("damaged_views", "clean_views", "none")])
    r15["pre"], r15["regime"] = r15["arm"].str.split("|").str[0].map(
        {"supervised": "none", "ssl_damaged_views": "180 damaged", "ssl_clean_views": "180 clean"}), r15["arm"].str.split("|").str[1]
    r5 = A.raw()
    r5 = r5[(r5.modality == "both") & r5.arm.isin(["standard", "robust"]) & (r5.method == "supervised")].assign(pre="none", repeat=1)
    r5["regime"] = r5["arm"]
    d = pd.concat([x[cols] for x in (new, r15, r5)], ignore_index=True)
    out = {"means": {}, "contrasts": {}}
    for what, e in (("damaged", d[d.degradation.isin(base)]), ("clean", d[d.degradation == "clean"])):
        g = e.groupby(cols[:5]).f1.agg(["mean", "size"])
        assert (g["size"] == (15 if what == "damaged" else 1)).all(), g[g["size"] > 15].head()
        for (r, f, n), m in g["mean"].groupby(["regime", "label_fraction", "repeat"]):
            u = m.unstack("split").droplevel(["regime", "label_fraction", "repeat"])
            key = f"{what}|{r}|{f:g}|x{n}"
            out["means"][key] = u.mean(axis=1).round(4).to_dict()
            for a, b in (("780 damaged", "none"), ("780 clean", "none"), ("780 damaged", "180 damaged"), ("780 damaged", "780 clean")):
                if a in u.index and b in u.index:
                    out["contrasts"][f"{key}|{a} minus {b}"] = ci(u.loc[a] - u.loc[b], corr=NB)
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print("written", os.path.join(OUT, "summary.json"))


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(sys.argv[2], int(sys.argv[3]))
    elif sys.argv[1] == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 4, sys.argv[3] if len(sys.argv) > 3 else "first")
    else:
        analyse()
