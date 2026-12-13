"""Round 21: the main comparison on a second network, EPANET's Net3 example (97 nodes, two sources, two pumps, three tanks).

data/base/Net3_base.inp is the copy shipped with WNTR, with base demands multiplied by the mean of their original patterns and the
lake pump's schedule (on 01:00 to 15:00) repeated every day. Demand patterns, pipe uncertainty, scenario length, splits, windows,
model, training, thresholds and damage are those of the main runs. What differs, all set before any detector was trained:
  sensors   5 pressure loggers spread over the network (farthest-point choice on the map) and the 5 boundary meters (both sources,
            three tanks)
  leaks     holes of 1 to 5 cm at junctions with customers, roughly 5 to 230 m3/h or 0.2 to 9% of mean demand (Hanoi: 2 to 20 cm)
  rules     both night rules read net inflow, the sum of the five boundary meters, and need all five

Fixed before running. Main outcomes, fused models, F1 over the 15 original conditions: robust minus standard (supervised, all labels);
contrastive minus supervised (standard training, all labels); robust minus the weekday rule. Everything else is secondary.

Second run, added after the first. With those leaks (median 2.3% of mean inflow, against 15.5% in the Hanoi scenarios) the detectors
hardly beat an alarm on every window even on clean data, so robustness could not be judged. "large" multiplies the hole sizes by 2.6, the
square root of 15.5 / 2.3, to give leaks of the same relative size as in the main runs. The factor comes from the leak flows, not from any
score; nothing else changes, the main outcomes are the same, and both runs are reported.

Run: python scripts/round21.py run [workers] [first|second] [large]   ->  results_r21[_large]/split_<k>.csv (a finished arm is skipped)
     python scripts/round21.py analyse [large]                        ->  results_r21[_large]/summary.json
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
LARGE = "large" in sys.argv
OUT = os.path.join(ROOT, "results_r21" + "_large" * LARGE)
FRACS, RULES = (1.0, 0.05), ("night_flow", "weekday_night")


def config(regime, k=0):
    c = yaml.safe_load(open(os.path.join(ROOT, "configs", f"r5_{regime}.yaml")))
    c["generation"].update(base_inp="data/base/Net3_base.inp", out_dir="data/scenarios_net3" + "_large" * LARGE,
                           leak_diameter_m=[0.026, 0.13] if LARGE else [0.01, 0.05],
                           demand_junctions_only=True, workers=8)
    c["sensors"] = dict(pressure_nodes=["166", "219", "131", "101", "253"], flow_links=["60", "10", "40", "50", "20"])
    c["data"]["split_seed"] = 100 + k
    c["evaluation"]["fill_variants"] = []
    return c


class NetInflow:
    """Puts net inflow (sum of the boundary meters, in units of its training SD) in the first flow channel, for the rules."""

    def __init__(self, norm, groups, train):
        self.norm, self.F, self.sd = norm, groups["flow"], 1.0
        self.sd = float(np.concatenate([self.scenario(s)[:, self.F[0]] for s in train]).std())

    def __call__(self, x, m=None):
        x = x.copy()
        x[:, self.F[0]] = (x[:, self.F] * self.norm.std[self.F]).sum(1) / self.sd
        if m is None:
            return x
        m = m.copy()
        m[:, self.F[0]] = m[:, self.F].min(1)
        return x, m

    def scenario(self, s):
        return self(self.norm.scenario(s))


def worker(k):
    import torch
    import degradations as D
    import rule_baseline as RB
    import run_experiment as R
    from data import Normaliser, build_set, channel_groups, labelled_subset, load_scenarios, split_scenarios
    from metrics import event_metrics, window_metrics
    from train import choose_threshold, predict_proba, pretrain_contrastive, train_detector
    torch.set_num_threads(2)
    cfg = config("standard", k)
    parts = split_scenarios(load_scenarios(cfg, os.path.join(ROOT, cfg["generation"]["out_dir"])), cfg)
    norm, groups = Normaliser(parts["train"], int(cfg["data"]["baseline_days"] * 48)), channel_groups(cfg)
    keep, stride, ka = R.keep_for("both", groups), cfg["data"]["eval_stride"], cfg["evaluation"]["alarm_consecutive"]
    path = os.path.join(OUT, f"split_{k}.csv")
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=["method", "regime", "label_fraction"])
    have = {(m, r, float(f)) for m, r, f in zip(done["method"], done["regime"], done["label_fraction"])}

    def save(rows, method, regime, frac):
        pd.DataFrame(rows).assign(split=k, method=method, regime=regime, label_fraction=frac).to_csv(
            path, mode="a", header=not os.path.exists(path), index=False)
        print(f"{method} {regime} {frac}: clean F1 {rows[0]['f1']:.4f}", flush=True)

    net = NetInflow(norm, groups, parts["train"])
    for r in RULES:
        if (r, "rule", 1.0) in have:
            continue
        fn, thr = RB.fit_rule(cfg, net, groups, r, parts["val"])
        rows = []
        for name, level in D.conditions(cfg):
            got = [fn(s, *net(*D.apply(norm.scenario(s), name, level, s.index, groups, cfg))) + (s.onset,) for s in parts["test"]]
            rows.append(dict(degradation=name, level=level,
                             **window_metrics(np.concatenate([g[0] for g in got]), np.concatenate([g[1] for g in got]), thr),
                             **event_metrics([(p, e, on, stride) for p, _, e, on in got], thr, ka, 0.5)))
        save(rows, r, "rule", 1.0)
    x_va, y_va = build_set(parts["val"], norm, cfg, stride, keep)
    x_un, _ = build_set(parts["train"], norm, cfg, cfg["data"]["train_stride"], keep)
    for regime in ("standard", "robust"):
        c, pre = config(regime, k), None
        for method in ("supervised", "contrastive"):
            todo = [f for f in FRACS if (method, regime, f) not in have]
            if todo and method == "contrastive":
                t0 = time.time()
                pre = pretrain_contrastive(x_un, c, k, groups)
                print(f"pretrained in {time.time() - t0:.0f}s", flush=True)
            for frac in todo:
                x, y = build_set(labelled_subset(parts["train"], frac, k), norm, c, c["data"]["train_stride"], keep)
                model = train_detector(x, y, x_va, y_va, c, k, copy.deepcopy(pre), groups)
                save(R.evaluate(model, parts["test"], norm, groups, keep, choose_threshold(predict_proba(model, x_va), y_va), c),
                     method, regime, frac)


def run(workers, half):
    if os.name == "nt":  # stay awake, low priority, half of the logical processors; child processes inherit the last two
        k32 = ctypes.windll.kernel32
        k32.SetThreadExecutionState(0x80000000 | 0x00000001)
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        h = ctypes.c_void_p(k32.GetCurrentProcess())
        assert k32.SetPriorityClass(h, 0x40) and k32.SetProcessAffinityMask(h, ctypes.c_size_t(dict(first=0xFF, second=0xFF00)[half]))
    os.makedirs(OUT, exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "PYTHONIOENCODING": "utf-8"}
    path = os.path.join(OUT, "gen.yaml")
    yaml.safe_dump(config("standard"), open(path, "w"))
    with open(os.path.join(OUT, "gen.log"), "a") as log:
        subprocess.check_call([sys.executable, os.path.join(ROOT, "src", "generate_scenarios.py"), "--config", path], cwd=ROOT,
                              env={**env, "OMP_NUM_THREADS": "1"}, stdout=log, stderr=subprocess.STDOUT)
    print("scenarios ready", flush=True)

    def one(k):
        with open(os.path.join(OUT, f"split_{k}.log"), "a") as log:
            code = subprocess.call([sys.executable, os.path.abspath(__file__), "worker", str(k), *["large"] * LARGE], cwd=ROOT, env=env, stdout=log,
                                   stderr=subprocess.STDOUT)
        print("split", k, "exit", code, flush=True)
        return code
    with ThreadPoolExecutor(workers) as pool:
        codes = list(pool.map(one, range(5)))
    if any(codes):
        sys.exit(f"FAILED: {sum(c != 0 for c in codes)}")
    print("ALL DONE", flush=True)
    analyse()


def analyse():
    from corrected_intervals import NB, ci
    d = pd.concat([pd.read_csv(os.path.join(OUT, f"split_{k}.csv")) for k in range(5)], ignore_index=True)
    d["arm"] = [m if r == "rule" else f"{m}|{r}|{f:g}" for m, r, f in zip(d["method"], d["regime"], d["label_fraction"])]
    kinds = ["gaussian_noise", "random_missing", "block_gaps", "drift", "modality_loss"]
    sets = {"clean": ["clean"], "damaged_15": kinds, **{k: [k] for k in kinds}, "flatline": ["flatline"], "common_outage": ["common_outage"]}
    s, b = "supervised|{}|1", "supervised|{}|0.05"
    pairs = [(s.format("robust"), s.format("standard")), ("contrastive|standard|1", s.format("standard")),
             (s.format("robust"), "weekday_night"), (s.format("robust"), "night_flow"), (s.format("robust"), "contrastive|standard|1"),
             ("contrastive|robust|1", s.format("robust")), (b.format("robust"), b.format("standard")),
             ("contrastive|standard|0.05", b.format("standard")), ("contrastive|robust|0.05", b.format("robust"))]
    out = {}
    for name, conds in sets.items():
        e = d[d.degradation.isin(conds)]
        assert (e.groupby(["arm", "split"]).size().nunique() == 1) and (name != "damaged_15" or len(e) == 10 * 5 * 15), (name, len(e))
        m = e.groupby(["arm", "split"]).f1.mean().unstack()
        out[name] = {"mean_f1": m.mean(axis=1).round(4).to_dict(), **{f"{x} minus {y}": ci(m.loc[x] - m.loc[y], corr=NB) for x, y in pairs}}
    c = d[d.degradation == "clean"].groupby("arm")[["event_recall", "median_delay_h", "false_alarms_per_day"]].mean().round(4)
    out["clean_events"] = c.T.to_dict()
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print("written", os.path.join(OUT, "summary.json"))


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(int(sys.argv[2]))
    elif sys.argv[1] == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 4, sys.argv[3] if len(sys.argv) > 3 else "second")
    else:
        analyse()
