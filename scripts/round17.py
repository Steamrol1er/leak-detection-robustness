"""Round 17: does the weekday night rule still keep up with the detector when demand varies from day to day?

In the main scenarios inlet demand repeats almost exactly from week to week, which suits a rule that compares each night
with the same weekday. Here all 300 scenarios are simulated again with one random demand factor per day, shared by the
whole network (SD 3%, 5% or 10%; generation.daily_demand_cv). Leaks, pipes, junction patterns, splits, seeds and test damage
stay the same, so every level is paired with the main run (0%). The fused supervised detectors (all labels, standard and
robust) are trained again on each level and both night rules set their thresholds on it again.

Fixed before running. Main outcome: robust detector minus weekday rule, F1, at each level, (a) on clean data, (b) over the
15 original conditions and (c) over those without loss of every flow meter. All levels are reported.
The levels are a bracket chosen by hand, not measured on a real network.

Run: python scripts/round17.py run [workers]   ->  data/scenarios_daycv_<pct>, results_r17/cv_<pct>_split_<k>.csv (resumable)
     python scripts/round17.py analyse         ->  results_r17/summary.json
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
OUT = os.path.join(ROOT, "results_r17")
PCTS = (3, 5, 10)
RULES = ("night_flow", "weekday_night")


def config(regime, pct, k=0):
    c = yaml.safe_load(open(os.path.join(ROOT, "configs", f"r5_{regime}.yaml")))
    c["data"]["split_seed"] = 100 + k
    c["evaluation"]["fill_variants"] = []
    if pct:
        c["generation"].update(daily_demand_cv=pct / 100, out_dir=f"data/scenarios_daycv_{pct}", workers=8)
    return c


def worker(pct, k):
    import torch
    import degradations as D
    import rule_baseline as RB
    import run_experiment as R
    from data import Normaliser, build_set, channel_groups, labelled_subset, load_scenarios, split_scenarios
    from metrics import event_metrics, window_metrics
    from train import choose_threshold, predict_proba, train_detector
    torch.set_num_threads(2)
    cfg = config("standard", pct, k)
    parts = split_scenarios(load_scenarios(cfg, os.path.join(ROOT, cfg["generation"]["out_dir"])), cfg)
    norm = Normaliser(parts["train"], int(cfg["data"]["baseline_days"] * 48))
    groups = channel_groups(cfg)
    keep = R.keep_for("both", groups)
    stride, ka = cfg["data"]["eval_stride"], cfg["evaluation"]["alarm_consecutive"]
    rows = []
    for r in RULES:
        fn, thr = RB.fit_rule(cfg, norm, groups, r, parts["val"])
        for name, level in D.conditions(cfg):
            got = [fn(s, *D.apply(norm.scenario(s), name, level, s.index, groups, cfg)) + (s.onset,) for s in parts["test"]]
            rows.append(dict(method=r, degradation=name, level=level,
                             **window_metrics(np.concatenate([g[0] for g in got]), np.concatenate([g[1] for g in got]), thr),
                             **event_metrics([(p, e, onset, stride) for p, _, e, onset in got], thr, ka, 0.5)))
    # labelled_subset also fixes the scenario order, which the saved round 5 scores depend on
    x_tr, y_tr = build_set(labelled_subset(parts["train"], 1.0, k), norm, cfg, cfg["data"]["train_stride"], keep)
    x_va, y_va = build_set(parts["val"], norm, cfg, stride, keep)
    for regime in ("standard", "robust"):
        t0, c = time.time(), config(regime, pct, k)
        model = train_detector(x_tr, y_tr, x_va, y_va, c, k, None, groups)
        thr = choose_threshold(predict_proba(model, x_va), y_va)
        got = R.evaluate(model, parts["test"], norm, groups, keep, thr, c)
        rows += [dict(method=regime, **g) for g in got]
        torch.save(dict(model=model, thr=thr, keep=keep), os.path.join(OUT, "models", f"cv_{pct}_split_{k}_{regime}.pt"))
        print(f"{regime}: clean F1 {got[0]['f1']:.4f}, {time.time() - t0:.0f}s", flush=True)
    path = os.path.join(OUT, f"cv_{pct}_split_{k}.csv")
    pd.DataFrame(rows).assign(split=k, pct=pct).to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)


def baseline():
    """The 0% level: detectors from round 5 and rules from round 16."""
    import analyse_round5 as A
    d = A.raw().reset_index(drop=True)
    d = d[(d.modality == "both") & (d.method == "supervised") & (d.label_fraction == 1) & d.arm.isin(["standard", "robust"])]
    d = d[~d.degradation.str.contains("+", regex=False)].assign(method=d.arm)  # no fill variants
    t = pd.read_csv(os.path.join(ROOT, "results_r16", "tests.csv")).rename(columns={"rule": "method"})
    return pd.concat([d, t])[["method", "split", "cond", "f1", "event_recall", "false_alarms_per_day"]]


def tidy(d):
    d = d.assign(cond=d.cond.str.replace(r"\.0$", "", regex=True))
    return d.set_index(["method", "split", "cond"]).sort_index()


def check():
    """Split 0 at 0%, run through this script, must reproduce the saved detector and rule scores."""
    new = pd.read_csv(os.path.join(OUT, "cv_0_split_0.csv"))
    new = tidy(new.assign(cond=new.degradation + ":" + new.level.astype(str))).f1
    gap = (new - tidy(baseline()).f1.reindex(new.index)).abs()
    assert len(gap) == 4 * 23 and gap.notna().all(), gap[gap.isna()]
    print(f"largest gap to the saved 0% scores: {gap.max():.6f}", flush=True)
    assert gap.max() < 0.005, gap.nlargest(5)


def run(workers):
    if os.name == "nt":  # stay awake, low priority, upper half of the logical processors; child processes inherit the last two
        k32 = ctypes.windll.kernel32
        k32.SetThreadExecutionState(0x80000000 | 0x00000001)
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        h = ctypes.c_void_p(k32.GetCurrentProcess())
        assert k32.SetPriorityClass(h, 0x40) and k32.SetProcessAffinityMask(h, ctypes.c_size_t(0xFF00))
    os.makedirs(os.path.join(OUT, "models"), exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "PYTHONIOENCODING": "utf-8"}

    def one(a):
        pct, k = a
        if os.path.exists(os.path.join(OUT, f"cv_{pct}_split_{k}.csv")):
            return 0
        with open(os.path.join(OUT, f"cv_{pct}_split_{k}.log"), "a") as log:
            code = subprocess.call([sys.executable, os.path.abspath(__file__), "worker", str(pct), str(k)], cwd=ROOT, env=env,
                                   stdout=log, stderr=subprocess.STDOUT)
        print(a, "exit", code, flush=True)
        return code

    if one((0, 0)):
        sys.exit("the 0% check run failed")
    check()
    for pct in PCTS:
        path = os.path.join(OUT, f"gen_{pct}.yaml")
        yaml.safe_dump(config("standard", pct), open(path, "w"))
        with open(os.path.join(OUT, f"gen_{pct}.log"), "a") as log:
            subprocess.check_call([sys.executable, os.path.join(ROOT, "src", "generate_scenarios.py"), "--config", path],
                                  cwd=ROOT, env={**env, "OMP_NUM_THREADS": "1"}, stdout=log, stderr=subprocess.STDOUT)
        print(f"scenarios at {pct}% ready", flush=True)
    with ThreadPoolExecutor(workers) as pool:
        codes = list(pool.map(one, [(p, k) for p in PCTS for k in range(5)]))
    if any(codes):
        sys.exit(f"FAILED: {sum(c != 0 for c in codes)}")
    print("ALL DONE", flush=True)
    analyse()


def analyse():
    from corrected_intervals import NB, ci
    levels = {0: tidy(baseline())}
    for pct in PCTS:
        d = pd.concat(pd.read_csv(os.path.join(OUT, f"cv_{pct}_split_{k}.csv")) for k in range(5)).reset_index(drop=True)
        levels[pct] = tidy(d.assign(cond=d.degradation + ":" + d.level.astype(str)))
    base = ("gaussian_noise:", "random_missing:", "block_gaps:", "drift:", "modality_loss:")
    out = {}
    for pct, d in levels.items():
        f1 = d.f1.unstack("cond")
        damaged = [c for c in f1 if c.startswith(base)]
        assert len(damaged) == 15, damaged
        sets = {"clean": ["clean:0"], "damaged_15": damaged, "damaged_14_no_flow_loss": [c for c in damaged if c != "modality_loss:flow"]}
        res = out[f"{pct}%"] = {}
        for name, conds in sets.items():
            m = f1[conds].mean(axis=1).unstack("split")
            assert m.loc[["robust", "standard", *RULES]].notna().all(axis=None)
            res[name] = {"mean_f1": m.mean(axis=1).round(4).to_dict(),
                         **{f"robust minus {r}": ci(m.loc["robust"] - m.loc[r], corr=NB) for r in ("weekday_night", "night_flow", "standard")}}
        res["clean_false_alarms_per_day"] = d.xs("clean:0", level="cond").false_alarms_per_day.groupby("method").mean().round(4).to_dict()
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


def demo():
    """Small check of the generator option: 0% rebuilds the saved scenario; variation keeps the leak and moves inlet flow."""
    import tempfile
    import generate_scenarios as G
    from data import load_scenarios
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        def build(i, cv):
            c = copy.deepcopy(config("standard", 0))
            c["generation"].update(daily_demand_cv=cv, out_dir=os.path.relpath(tmp, ROOT))
            G.build_scenario(i, c)
            z = np.load(os.path.join(tmp, f"scenario_{i:04d}.npz"))
            return {n: z[n] for n in z.files}, json.load(open(os.path.join(tmp, f"scenario_{i:04d}.json")))
        free = next(s for s in load_scenarios(config("standard", 0), os.path.join(ROOT, "data/scenarios")) if not s.has_leak).index
        leaky = next(s for s in load_scenarios(config("standard", 0), os.path.join(ROOT, "data/scenarios")) if s.has_leak).index
        for i in (free, leaky):
            saved = np.load(os.path.join(ROOT, "data/scenarios", f"scenario_{i:04d}.npz"))
            (a, ma), (b, mb) = build(i, 0), build(i, 0.05)
            assert np.allclose(a["flow"], saved["flow"], atol=0.5) and np.allclose(a["pressure"], saved["pressure"], atol=0.01)
            assert ma["leak"] == mb["leak"] and ma["uncertainty"] == mb["uncertainty"] and (a["labels"] == b["labels"]).all()
            start, inlet = ma["pattern_start_step"], ma["links"].index("1")
            ratio = b["flow"][:, inlet] / a["flow"][:, inlet]
            day = (start + np.arange(len(ratio))) // 48 - start // 48
            per_day = pd.Series(ratio).groupby(day).agg(["mean", "std"])
            print(f"scenario {i}: attempts {ma['attempt']}, {mb['attempt']}; day factors SD {per_day['mean'].std():.3f}, "
                  f"within a day {per_day['std'].max():.4f}; lowest pressure {a['pressure'].min():.1f} -> {b['pressure'].min():.1f} m")
            if i == free:
                assert per_day["std"].max() < 0.002 and 0.03 < per_day["mean"].std() < 0.07
                tod = pd.Series(a["flow"][:, inlet]).groupby((start + np.arange(len(ratio))) % 48).mean()
                print(f"quietest half-hour {tod.idxmin() / 2:.1f} h after the day boundary")


if __name__ == "__main__":
    job = sys.argv[1]
    if job == "worker":
        worker(int(sys.argv[2]), int(sys.argv[3]))
    elif job == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    else:
        {"analyse": analyse, "demo": demo}[job]()
