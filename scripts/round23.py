"""Round 23: does self-supervised pretraining help when labels are scarce? Ten independent scenario sets, 5% of the labels.

With 5% labels the five overlapping splits left the question open: contrastive pretraining changed F1 under damage by +0.09
(95% CI -0.05 to +0.22) for the fused model under standard training, and the only reliable gain (pretraining on damaged windows,
+0.17, 0.01 to 0.32) vanished with longer training. Here the same arms run on the ten sets of round 22 (regular demand), which share no
scenario, so an ordinary t interval over ten sets is valid. These sets were already used for the 100% arms, never for a 5% arm.
Models, views, schedules, thresholds (fully labelled validation data) and test damage are those of rounds 5 and 15.

Arms: no pretraining, clean views and damaged views, each fine-tuned on clean labelled windows; and no pretraining with damaged labelled
windows (robust training). Each trains with the short schedule and with 20 times the steps per epoch ("long").

Fixed before running. Primary outcomes, F1 over the 15 original conditions, Holm adjusted as one family of six:
  clean views - none, damaged views - none, robust training - none; each with the short and with the long schedule.
Secondary, unadjusted: robust training - damaged views and robust training - clean views, by schedule; clean F1.
All ten sets are reported whatever they show.

Run: python scripts/round23.py run [workers]   ->  results_r23/set_<r>.csv (finished arms are skipped)
     python scripts/round23.py analyse         ->  results_r23/summary.json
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
import round22 as R22  # noqa: E402

OUT = os.path.join(ROOT, "results_r23")
ARMS = [("none", "standard"), ("none", "robust"), ("clean", "standard"), ("damaged", "standard")]  # (pretraining views, labelled stage)
REPEATS = {1: "short", 20: "long"}  # 20 = 180 / 9 labelled scenarios


def worker(r):
    import torch
    import run_experiment as R
    from data import Normaliser, build_set, channel_groups, labelled_subset, load_scenarios, split_scenarios
    from train import choose_threshold, predict_proba, pretrain_contrastive, train_detector
    torch.set_num_threads(2)
    cfgs = {k: R22.config(f"r5_{k}", 0, r) for k in ("standard", "robust")}
    cfg = cfgs["standard"]
    scens = load_scenarios(cfg, os.path.join(ROOT, cfg["generation"]["out_dir"]))
    assert len(scens) == 300
    parts = split_scenarios(scens, cfg)
    for s in scens:  # same damage draws as in round 22
        s.index += 1000 * r
    norm, groups = Normaliser(parts["train"], int(cfg["data"]["baseline_days"] * R22.DAY)), channel_groups(cfg)
    keep = R.keep_for("both", groups)
    x_va, y_va = build_set(parts["val"], norm, cfg, cfg["data"]["eval_stride"], keep)
    lab = labelled_subset(parts["train"], 0.05, r)
    print(f"{len(lab)} labelled scenarios, {sum(s.has_leak for s in lab)} with a leak", flush=True)

    path = os.path.join(OUT, f"set_{r}.csv")
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=["views", "regime", "repeat"])
    have = {(v, g, int(n)) for v, g, n in zip(done["views"], done["regime"], done["repeat"])}
    pre = {"none": None}
    for views, regime in ARMS:
        for rep in REPEATS:
            if (views, regime, rep) in have:
                continue
            t0 = time.time()
            if views not in pre:
                c = copy.deepcopy(cfgs["robust" if views == "damaged" else "standard"])
                if views == "damaged":
                    c["contrastive"].update(corrupt_views=True, per_view_dropout=True)
                pre[views] = pretrain_contrastive(build_set(parts["train"], norm, c, c["data"]["train_stride"], keep)[0], c, r, groups)
            c = cfgs[regime]
            x, y = build_set(lab, norm, c, c["data"]["train_stride"], keep)
            model = train_detector(np.tile(x, (rep, 1, 1)), np.tile(y, rep), x_va, y_va, c, r, copy.deepcopy(pre[views]), groups)
            thr = choose_threshold(predict_proba(model, x_va), y_va)
            rows = pd.DataFrame(R.evaluate(model, parts["test"], norm, groups, keep, thr, c))
            rows.assign(set=r, views=views, regime=regime, repeat=rep).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
            print(f"{views} {regime} x{rep}: clean F1 {rows.f1[0]:.3f}, {time.time() - t0:.0f}s", flush=True)
    print("done", flush=True)


def run(workers):
    if os.name == "nt":  # stay awake, low priority
        k32 = ctypes.windll.kernel32
        k32.SetThreadExecutionState(0x80000000 | 0x00000001)
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        assert k32.SetPriorityClass(ctypes.c_void_p(k32.GetCurrentProcess()), 0x40)
    os.makedirs(OUT, exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "PYTHONIOENCODING": "utf-8"}

    def one(r):
        with open(os.path.join(OUT, f"set_{r}.log"), "a") as log:
            code = subprocess.call([sys.executable, os.path.abspath(__file__), "worker", str(r)], cwd=ROOT, env=env, stdout=log,
                                   stderr=subprocess.STDOUT)
        print(r, "exit", code, flush=True)
        return code

    with ThreadPoolExecutor(workers) as pool:
        codes = list(pool.map(one, R22.SETS))
    if any(codes):
        sys.exit(f"FAILED: {sum(c != 0 for c in codes)}")
    analyse()


def analyse():
    d = pd.concat([pd.read_csv(os.path.join(OUT, f"set_{r}.csv")) for r in R22.SETS], ignore_index=True)
    d["arm"] = d.views.where(d.regime == "standard", "robust")
    kinds = ["gaussian_noise", "random_missing", "block_gaps", "drift", "modality_loss"]
    out = {}
    for name, x, n in (("damaged_15", d[d.degradation.isin(kinds)], 15), ("clean", d[d.degradation == "clean"], 1)):
        g = x.groupby(["repeat", "arm", "set"]).f1
        assert g.size().eq(n).all() and len(g) == 2 * 4 * len(R22.SETS)
        m, o = g.mean(), out.setdefault(name, {})
        for rep, label in REPEATS.items():
            u = m.loc[rep].unstack("set")
            o[label] = {"mean_f1": u.mean(axis=1).round(4).to_dict(), **{f"{a} minus {b}": R22.ci(u.loc[a] - u.loc[b]) for a, b in (
                ("clean", "none"), ("damaged", "none"), ("robust", "none"), ("robust", "clean"), ("robust", "damaged"))}}
    fam = [(s, f"{a} minus none") for s in REPEATS.values() for a in ("clean", "damaged", "robust")]
    out["holm_damaged_15"] = dict(zip((f"{s}: {p}" for s, p in fam), R22.holm([out["damaged_15"][s][p][3] for s, p in fam])))
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(int(sys.argv[2]))
    elif sys.argv[1] == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
    else:
        analyse()
