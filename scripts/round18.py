"""Round 18: the linear probes of round 5 again, with an encoder that is really frozen.

In round 5 the probes' encoder weights were fixed, but its batch-norm statistics kept adapting to the labelled windows.
train.train_detector(freeze=True) now keeps the encoder in evaluation mode. The random encoder takes its batch-norm
statistics from one pass over the same pretraining views, with a learning rate of zero, so both encoders have seen the
same unlabelled data and only one has learned from it. Configs, splits, seeds and test damage are those of round 5.
Run: python scripts/round18.py run [workers]   ->  results_r18/<regime>_split_<k>.csv (a finished job is skipped)
     python scripts/round18.py analyse         ->  results_r18/summary.json
"""
import copy
import ctypes
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
OUT = os.path.join(ROOT, "results_r18")
REGIMES, FRACS = ("standard", "robust"), (0.05, 1.0)


def worker(regime, k):
    import torch
    import run_experiment as R
    from data import Normaliser, build_set, channel_groups, labelled_subset, load_scenarios, split_scenarios
    from train import choose_threshold, predict_proba, pretrain_contrastive, train_detector
    torch.set_num_threads(2)
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", f"r5_ssl_fixed_{regime}.yaml")))
    cfg["data"]["split_seed"] = 100 + k
    cfg["evaluation"]["fill_variants"] = []
    parts = split_scenarios(load_scenarios(cfg, os.path.join(ROOT, cfg["generation"]["out_dir"])), cfg)
    norm = Normaliser(parts["train"], int(cfg["data"]["baseline_days"] * 48))
    groups = channel_groups(cfg)
    keep = R.keep_for("both", groups)
    x_un, _ = build_set(parts["train"], norm, cfg, cfg["data"]["train_stride"], keep)
    x_va, y_va = build_set(parts["val"], norm, cfg, cfg["data"]["eval_stride"], keep)
    still = copy.deepcopy(cfg)
    still["training"].update(lr=0.0, weight_decay=0.0)
    still["contrastive"]["epochs"] = 1
    rows = []
    for name, c in (("contrastive_frozen", cfg), ("random_frozen", still)):
        enc = pretrain_contrastive(x_un, c, k, groups)
        for frac in FRACS:
            x, y = build_set(labelled_subset(parts["train"], frac, k), norm, cfg, cfg["data"]["train_stride"], keep)
            model = train_detector(x, y, x_va, y_va, cfg, k, copy.deepcopy(enc), groups, freeze=True)
            assert all(torch.equal(a, b) for a, b in zip(enc.state_dict().values(), model.encoder.state_dict().values())), "encoder moved"
            thr = choose_threshold(predict_proba(model, x_va), y_va)
            got = R.evaluate(model, parts["test"], norm, groups, keep, thr, cfg)
            rows += [dict(split=k, regime=regime, method=name, label_fraction=frac, **g) for g in got]
            print(f"{name} {frac}: clean F1 {got[0]['f1']:.4f}", flush=True)
    path = os.path.join(OUT, f"{regime}_split_{k}.csv")
    pd.DataFrame(rows).to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)


def run(workers):
    if os.name == "nt":  # stay awake, low priority, upper half of the logical processors; child processes inherit the last two
        k32 = ctypes.windll.kernel32
        k32.SetThreadExecutionState(0x80000000 | 0x00000001)
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        h = ctypes.c_void_p(k32.GetCurrentProcess())
        assert k32.SetPriorityClass(h, 0x40) and k32.SetProcessAffinityMask(h, ctypes.c_size_t(0xFF00))
    os.makedirs(OUT, exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "PYTHONIOENCODING": "utf-8"}

    def one(a):
        if os.path.exists(os.path.join(OUT, f"{a[0]}_split_{a[1]}.csv")):
            return 0
        with open(os.path.join(OUT, f"{a[0]}_split_{a[1]}.log"), "a") as log:
            code = subprocess.call([sys.executable, os.path.abspath(__file__), "worker", a[0], str(a[1])], cwd=ROOT, env=env,
                                   stdout=log, stderr=subprocess.STDOUT)
        print(a, "exit", code, flush=True)
        return code
    with ThreadPoolExecutor(workers) as pool:
        codes = list(pool.map(one, [(r, k) for r in REGIMES for k in range(5)]))
    if any(codes):
        sys.exit(f"FAILED: {sum(c != 0 for c in codes)}")
    print("ALL DONE", flush=True)
    analyse()


def analyse():
    """Contrastive minus random probe, next to the same contrast in round 5 (batch-norm statistics free)."""
    from corrected_intervals import NB, ci
    new = pd.concat([pd.read_csv(os.path.join(OUT, f"{r}_split_{k}.csv")) for r in REGIMES for k in range(5)], ignore_index=True)
    old = pd.concat([pd.read_csv(os.path.join(ROOT, "results_r5", f"ssl_fixed_{r}", f"split_{k}", "raw_results.csv")).assign(split=k, regime=r)
                     for r in REGIMES for k in range(5)], ignore_index=True)
    base = ["gaussian_noise", "random_missing", "block_gaps", "drift", "modality_loss"]
    out = {}
    for tag, d in (("frozen", new), ("round 5", old)):
        for what, e in (("clean", d[d.degradation == "clean"]), ("damaged", d[d.degradation.isin(base)])):
            g = e.groupby(["regime", "label_fraction", "method", "split"]).f1.agg(["mean", "size"])
            assert (g["size"] == (1 if what == "clean" else 15)).all()
            for r in REGIMES:
                for f in FRACS:
                    m = g["mean"].loc[(r, f)]
                    out[f"{tag}|{what}|{r}|{f}"] = {**m.groupby("method").mean().round(4).to_dict(),
                                                   "contrastive minus random": ci(m["contrastive_frozen"] - m["random_frozen"], corr=NB)}
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(sys.argv[2], int(sys.argv[3]))
    elif sys.argv[1] == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    else:
        analyse()
