"""Round 7: does training on small leaks teach the detector to find them?

Robust fused supervised detector (100% labels) on the five r5 splits, trained on the usual split plus 150 extra
scenarios (120 to training, 30 to validation): either small leaks (5 to 20 mm holes, data/scenarios_small_train) or,
as a control for the extra data, burst-sized leaks (20 to 200 mm, data/scenarios_burst_extra). Tested on the held-out
small-leak set (data/scenarios_small) and on the main test set. Baseline: the round-6 robust models (results_r6).
Run: python scripts/round7.py run [workers]  ->  results_r7/<arm>_split_<k>.npz
     python scripts/round7.py analyse        ->  results_r7/summary.json
"""
import ctypes
import copy
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
import degradations as D  # noqa: E402
from metrics import event_metrics, window_metrics  # noqa: E402

OUT = os.path.join(ROOT, "results_r7")
POOLS = {"small": "data/scenarios_small_train", "burst_control": "data/scenarios_burst_extra"}
SPLITS = range(5)
CONDS = [("clean", 0), ("gaussian_noise", 0.5), ("gaussian_noise", 1.0), ("random_missing", 0.5), ("block_gaps", 0.5),
         ("modality_loss", "flow"), ("flatline", 3), ("drift", 2.0)]


def job(arm, k):
    import torch
    from data import Normaliser, build_set, channel_groups, load_scenarios, scenario_windows, split_scenarios
    from run_experiment import damaged_thresholds
    from train import choose_threshold, predict_proba, train_detector

    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", 2)))
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "r5_robust.yaml")))
    cfg["data"]["split_seed"] = 100 + k
    seed = k
    parts = split_scenarios(load_scenarios(cfg, os.path.join(ROOT, cfg["generation"]["out_dir"])), cfg)
    pcfg = copy.deepcopy(cfg); pcfg["data"]["split"] = [0.8, 0.2, 0.0]
    extra = split_scenarios(load_scenarios(cfg, os.path.join(ROOT, POOLS[arm])), pcfg)
    assert not extra["test"] and len(extra["train"]) == 120 and len(extra["val"]) == 30
    ref = int(cfg["data"]["baseline_days"] * 24 * 60 / cfg["generation"]["step_minutes"])
    norm = Normaliser(parts["train"], ref)  # same scaling as every earlier run
    groups = channel_groups(cfg)
    keep = groups["pressure"] + groups["flow"]
    stride = cfg["data"]["eval_stride"]
    train, val = parts["train"] + extra["train"], parts["val"] + extra["val"]

    x_va, y_va = build_set(val, norm, cfg, stride, keep)
    x_tr, y_tr = build_set(train, norm, cfg, cfg["data"]["train_stride"], keep)  # 100% labels
    model = train_detector(x_tr, y_tr, x_va, y_va, cfg, seed, None, groups, lambda *_: None)
    thr = choose_threshold(predict_proba(model, x_va), y_va)
    out = dict(thr_clean=thr, **damaged_thresholds(model, val, norm, groups, keep, cfg))

    def run_set(prefix, scens, conds):
        for name, level in conds:
            ps, ys = [], []
            for s in scens:
                x, m = D.apply(norm.scenario(s), name, level, s.index, groups, cfg)
                xw, y, ends = scenario_windows(s, norm, cfg, stride, keep, x_override=x, mask_override=m)
                ps.append(predict_proba(model, xw)); ys.append(y)
            out[f"{prefix}{name}:{level}|p"], out[f"{prefix}{name}:{level}|y"] = np.stack(ps), np.stack(ys)
        out["ends"] = ends

    small = load_scenarios(cfg, os.path.join(ROOT, "data", "scenarios_small"))
    run_set("", parts["test"], CONDS)
    run_set("small/", small, [("clean", 0), ("random_missing", 0.3)])
    out["test_onset"] = [s.onset if s.has_leak else -1 for s in parts["test"]]
    out["small_onset"] = [s.onset if s.has_leak else -1 for s in small]
    out["small_index"] = [s.index for s in small]
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, f"{arm}_split_{k}.npz"), **out)
    print(f"{arm} split {k}: done, thr {thr:.2f}", flush=True)


def run(workers):
    if os.name == "nt":  # stay awake; idle priority on 6 of the logical cores so the machine stays usable
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p  # 64-bit pseudo-handle; the default int return truncates it
        me = ctypes.c_void_p(k32.GetCurrentProcess())
        k32.SetThreadExecutionState(0x80000000 | 0x00000001)
        k32.SetPriorityClass(me, 0x40)  # IDLE_PRIORITY_CLASS, inherited by the jobs
        k32.SetProcessAffinityMask(me, ctypes.c_size_t(0xFC00))  # cores 10-15, inherited by the jobs
    env = {**os.environ, "TORCH_THREADS": "2", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "PYTHONIOENCODING": "utf-8"}
    os.makedirs(OUT, exist_ok=True)

    def one(a):
        arm, k = a
        if os.path.exists(os.path.join(OUT, f"{arm}_split_{k}.npz")):
            return 0
        with open(os.path.join(OUT, f"{arm}_split_{k}.log"), "a") as log:
            code = subprocess.call([sys.executable, os.path.abspath(__file__), "job", arm, str(k)], cwd=ROOT, env=env,
                                   stdout=log, stderr=subprocess.STDOUT)
        print(f"{arm} split {k}: exit {code}", flush=True)
        return code

    with ThreadPoolExecutor(workers) as pool:
        codes = list(pool.map(one, [(a, k) for a in POOLS for k in SPLITS]))
    print("ALL DONE" if not any(codes) else f"FAILED: {sum(c != 0 for c in codes)} jobs", flush=True)


def analyse():
    import pandas as pd
    from scipy import stats

    from round6 import small_leak_flow
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "r5_robust.yaml")))
    k_alarm, stride, step_h = cfg["evaluation"]["alarm_consecutive"], cfg["data"]["eval_stride"], cfg["generation"]["step_minutes"] / 60
    flow = small_leak_flow()

    def metrics(p, y, onsets, ends, thr):
        per = [(p[i], ends, (o if o >= 0 else None), stride) for i, o in enumerate(onsets)]
        return {**window_metrics(p.ravel(), y.ravel(), thr), **event_metrics(per, thr, k_alarm, step_h)}

    rows = []
    for k in SPLITS:
        r6 = np.load(os.path.join(ROOT, "results_r6", f"robust_split_{k}.npz"))
        arms = {"baseline": (r6, lambda key: r6[f"{key}|raw"], lambda key: r6[f"{key}|y"])}
        for a in POOLS:
            z = np.load(os.path.join(OUT, f"{a}_split_{k}.npz"))
            arms[a] = (z, (lambda z: lambda key: z[f"{key}|p"])(z), (lambda z: lambda key: z[f"{key}|y"])(z))
        for a, (z, P, Y) in arms.items():
            ends = z["ends"]
            for key in [f"{n}:{lv}" for n, lv in CONDS] + ["small/clean:0", "small/random_missing:0.3"]:
                onsets = np.asarray(z["small_onset"] if key.startswith("small/") else z["test_onset"])
                p, y = P(key).astype(float), Y(key)
                row = dict(arm=a, split=k, cond=key, **metrics(p, y, onsets, ends, float(z["thr_clean"])))
                b = metrics(p, y, onsets, ends, float(z["thr_budget_damaged"]))
                row.update(budget_recall=b["event_recall"], budget_fa=b["false_alarms_per_day"], budget_delay=b["median_delay_h"])
                if key.startswith("small/"):
                    for band, lo, hi in (("under 2 l/s", 0, 2), ("2 to 5 l/s", 2, 5), ("over 5 l/s", 5, 1e9)):
                        sel = [i for i, (o, j) in enumerate(zip(onsets, z["small_index"])) if o >= 0 and lo <= flow[int(j)] < hi]
                        row[f"recall {band}"] = metrics(p[sel], y[sel], onsets[sel], ends, float(z["thr_clean"]))["event_recall"]
                rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "metrics.csv"), index=False)
    cols = [c for c in df.columns if c not in ("arm", "split", "cond")]
    out = {"mean": {f"{a}|{c}": {m: (None if pd.isna(v[m].mean()) else round(float(v[m].mean()), 3)) for m in cols}
                    for (a, c), v in df.groupby(["arm", "cond"])}}

    def diff(a, b, cond, m):
        x = df[df.cond == cond]
        d = (x[x.arm == a].set_index("split")[m] - x[x.arm == b].set_index("split")[m]).dropna()
        h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
        return [round(float(d.mean()), 3), round(float(d.mean() - h), 3), round(float(d.mean() + h), 3)]

    out["diff"] = {f"{a}-{b}|{c}|{m}": diff(a, b, c, m)
                   for a, b in (("small", "baseline"), ("burst_control", "baseline"), ("small", "burst_control"))
                   for c in sorted(df.cond.unique()) for m in ("f1", "event_recall", "budget_recall", "false_alarms_per_day")}
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    for c in ("small/clean:0", "small/random_missing:0.3", "clean:0", "random_missing:0.5", "modality_loss:flow"):
        print(c, {a: (out["mean"][f"{a}|{c}"]["f1"], out["mean"][f"{a}|{c}"]["event_recall"], out["mean"][f"{a}|{c}"]["false_alarms_per_day"])
                  for a in ("baseline", "burst_control", "small")})
    for m in ("event_recall", "f1"):
        print(m, "small-baseline", out["diff"][f"small-baseline|small/clean:0|{m}"], "small-control", out["diff"][f"small-burst_control|small/clean:0|{m}"])


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "job":
        job(sys.argv[2], int(sys.argv[3]))
    elif cmd == "analyse":
        analyse()
    else:
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 3)
