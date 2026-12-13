"""Round 22: confirmation on ten new, independent sets of scenarios.

The main runs reuse 300 scenarios in five overlapping splits, and most comparisons were chosen after the first results. Here each of ten
sets has 300 newly simulated scenarios (own simulation seed, training seed, split and damage draws), so no scenario is shared between
sets or with any earlier run, and an ordinary t interval over the ten sets is valid. Network, leaks, sensors, windows, models, training,
thresholds and damage settings are those of the main runs. Nothing was tuned on the new sets.

Methods (fused detectors, all labels): standard, robust, contrastive (pretrained on clean windows, standard fine-tuning), robust_weekday
(robust detector on weekday residuals, as in round 19), robust_faults (robust training plus a bias or frozen sensor, the existing config
r10_robust_drift_frozen.yaml), boosted and boosted_damaged (round 19 trees), and the two night rules.

Fixed before running. Primary outcomes, F1 averaged over the 15 original conditions, regular demand, Holm adjusted as one family of five:
  1 robust - standard    2 robust - contrastive    3 contrastive - standard    4 robust - weekday_night    5 robust - boosted_damaged
For 3 the 90% interval is also compared with the paper's margin of +-0.02.
Secondary, unadjusted: the same five without loss of every flow meter; every comparison by kind of damage and on clean data;
robust_weekday against the weekday rule and the trees; whether robust_faults repairs the loss under small calibration faults (PHYS) and
what it costs elsewhere; leaks detected by size.
Second stage, only if the first finishes: the same ten sets with 10% day-to-day demand variation, without the contrastive arm and
robust_faults. Outcomes there: 1, 4 and 5, Holm adjusted as a family of three.
All ten sets are reported whatever they show.

Run: python scripts/round22.py run [workers]   ->  data/scenarios_new<pct>_<set>, results_r22/d<pct>_set_<r>.csv (finished jobs are skipped)
     python scripts/round22.py analyse         ->  results_r22/summary.json
"""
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
import round17 as R17  # noqa: E402
import round19 as R19  # noqa: E402

OUT = os.path.join(ROOT, "results_r22")
SETS, PCTS, DAY = range(1, 11), (0, 10), 48
PHYS = [("offset_pressure", 0.5), ("offset_pressure", 1.0), ("offset_flow", 2), ("offset_flow", 5), ("drift_pressure_m", 1.0),
        ("drift_flow_pct", 2), ("drift_flow_pct", 5), ("meter_noise", 1)]


def config(regime, pct, r):
    c = yaml.safe_load(open(os.path.join(ROOT, "configs", f"{regime}.yaml")))
    c["seed"] = 220000 + r
    c["data"]["split_seed"] = 220000 + r
    c["evaluation"]["fill_variants"] = []
    c["generation"].update(out_dir=f"data/scenarios_new{pct}_{r}", workers=12, **({"daily_demand_cv": pct / 100} if pct else {}))
    return c


def leak_flow(s):
    """Leak flow in m3/h at the last step, from the orifice equation used in the simulation."""
    with np.load(os.path.join(ROOT, s.folder, f"scenario_{s.meta['index']:04d}.npz")) as z:
        p = z["pressure"][-1, s.meta["nodes"].index(s.meta["leak"]["node"])]
    return 0.75 * s.meta["leak"]["area_m2"] * np.sqrt(2 * 9.81 * max(p, 0)) * 3600


def worker(pct, r):
    import torch
    from sklearn.ensemble import HistGradientBoostingClassifier
    import degradations as D
    import rule_baseline as RB
    import run_experiment as R
    from data import Normaliser, channel_groups, labelled_subset, load_scenarios, scenario_windows, split_scenarios
    from metrics import event_metrics, window_metrics
    from train import choose_threshold, corrupt, modality_dropout, predict_proba, pretrain_contrastive, train_detector
    torch.set_num_threads(2)
    cfg, rob = config("r5_standard", pct, r), config("r5_robust", pct, r)
    scens = load_scenarios(cfg, os.path.join(ROOT, cfg["generation"]["out_dir"]))
    assert len(scens) == 300
    parts = split_scenarios(scens, cfg)
    for s in scens:  # damage draws are seeded by the scenario index, so give every set its own
        s.folder, s.index = cfg["generation"]["out_dir"], s.index + 1000 * r
    norm, groups = Normaliser(parts["train"], int(cfg["data"]["baseline_days"] * DAY)), channel_groups(cfg)
    keep, stride, ka = R.keep_for("both", groups), cfg["data"]["eval_stride"], cfg["evaluation"]["alarm_consecutive"]
    train, ts = labelled_subset(parts["train"], 1.0, r), cfg["data"]["train_stride"]

    def windows(s, xm=None, residual=False, step=stride):
        x, m = xm if xm else (norm.scenario(s), np.ones((len(s.labels), len(keep)), np.float32))
        return scenario_windows(s, norm, cfg, step, keep, x_override=x - R19.week(s, norm) if residual else x, mask_override=m)

    def stack(group, residual, step):
        got = [windows(s, None, residual, step) for s in group]
        return np.concatenate([g[0] for g in got]), np.concatenate([g[1] for g in got])

    raw_tr, raw_va = stack(train, False, ts), stack(parts["val"], False, stride)
    res_tr, res_va = stack(train, True, ts), stack(parts["val"], True, stride)
    methods = {}  # name -> (score of one scenario's damaged signals, threshold)

    def net(name, c, tr, va, residual, pretrain=False):
        t0, path = time.time(), os.path.join(OUT, "models", f"d{pct}_set_{r}_{name}.pt")
        if os.path.exists(path):
            z = torch.load(path, weights_only=False)
            model, thr = z["model"], z["thr"]
        else:
            enc = pretrain_contrastive(tr[0], c, r, groups) if pretrain else None
            model = train_detector(*tr, *va, c, r, enc, groups)
            thr = choose_threshold(predict_proba(model, va[0]), va[1])
            torch.save(dict(model=model, thr=thr, keep=keep), path)
        methods[name] = (lambda s, xm: predict_proba(model, windows(s, xm, residual)[0]), thr)
        print(f"{name}: {time.time() - t0:.0f}s", flush=True)

    net("standard", cfg, raw_tr, raw_va, False)
    net("robust", rob, raw_tr, raw_va, False)
    net("robust_weekday", rob, res_tr, res_va, True)
    if not pct:
        net("robust_faults", config("r10_robust_drift_frozen", pct, r), raw_tr, raw_va, False)
        net("contrastive", cfg, raw_tr, raw_va, False, pretrain=True)

    gen, rng, X = torch.Generator().manual_seed(r + 7), np.random.default_rng(r), torch.from_numpy(res_tr[0])
    copies = [modality_dropout(corrupt(X, rob, gen), groups, rob["variants"]["modality_dropout_p"], rng).numpy() for _ in range(3)]
    fva = R19.features(res_va[0])
    for name, f, y in (("boosted", R19.features(res_tr[0]), res_tr[1]),
                       ("boosted_damaged", np.concatenate([R19.features(c) for c in copies]), np.tile(res_tr[1], 3))):
        est = HistGradientBoostingClassifier(class_weight="balanced", early_stopping=False, random_state=r).fit(f, y)
        methods[name] = (lambda s, xm, est=est: est.predict_proba(R19.features(windows(s, xm, True)[0]))[:, 1],
                         choose_threshold(est.predict_proba(fva)[:, 1], res_va[1]))
    for rule in R17.RULES:
        fn, thr = RB.fit_rule(cfg, norm, groups, rule, parts["val"])
        methods[rule] = (lambda s, xm, fn=fn: fn(s, *xm)[0], thr)

    rows, leaks = [], []
    info = [windows(s)[1:] for s in parts["test"]]
    y = np.concatenate([g[0] for g in info])
    for name, level in list(D.conditions(cfg)) + PHYS:
        dam = [R19.physical(s, norm, name, level, groups) if (name, level) in PHYS else
               D.apply(norm.scenario(s), name, level, s.index, groups, cfg) for s in parts["test"]]
        for m, (score, thr) in methods.items():
            cases = [(score(s, xm), g[1], s.onset, stride) for s, xm, g in zip(parts["test"], dam, info)]
            rows.append(dict(method=m, degradation=name, level=level, **window_metrics(np.concatenate([c[0] for c in cases]), y, thr),
                             **event_metrics(cases, thr, ka, 0.5)))
            if name == "clean":
                for s, c in zip(parts["test"], cases):
                    if s.has_leak:
                        e = event_metrics([c], thr, ka, 0.5)
                        leaks.append(dict(scenario=s.index, method=m, flow=leak_flow(s), type=s.meta["leak"]["type"],
                                          hit=e["event_recall"], delay_h=e["median_delay_h"]))
    pd.DataFrame(leaks).assign(set=r, pct=pct).to_csv(os.path.join(OUT, f"leaks_d{pct}_set_{r}.csv"), index=False)
    path = os.path.join(OUT, f"d{pct}_set_{r}.csv")
    pd.DataFrame(rows).assign(set=r, pct=pct).to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)
    print("done", flush=True)


def run(workers):
    if os.name == "nt":  # stay awake, low priority
        k32 = ctypes.windll.kernel32
        k32.SetThreadExecutionState(0x80000000 | 0x00000001)
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        assert k32.SetPriorityClass(ctypes.c_void_p(k32.GetCurrentProcess()), 0x40)
    os.makedirs(os.path.join(OUT, "models"), exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "PYTHONIOENCODING": "utf-8"}

    def one(a):
        if os.path.exists(os.path.join(OUT, f"d{a[0]}_set_{a[1]}.csv")):
            return 0
        with open(os.path.join(OUT, f"d{a[0]}_set_{a[1]}.log"), "a") as log:
            code = subprocess.call([sys.executable, os.path.abspath(__file__), "worker", str(a[0]), str(a[1])], cwd=ROOT, env=env,
                                   stdout=log, stderr=subprocess.STDOUT)
        print(a, "exit", code, flush=True)
        return code

    for pct in PCTS:
        for r in SETS:
            path = os.path.join(OUT, f"gen_{pct}_{r}.yaml")
            yaml.safe_dump(config("r5_standard", pct, r), open(path, "w"))
            with open(os.path.join(OUT, f"gen_{pct}.log"), "a") as log:
                subprocess.check_call([sys.executable, os.path.join(ROOT, "src", "generate_scenarios.py"), "--config", path], cwd=ROOT,
                                      env={**env, "OMP_NUM_THREADS": "1"}, stdout=log, stderr=subprocess.STDOUT)
        print(pct, "scenarios ready", flush=True)
        with ThreadPoolExecutor(workers) as pool:
            codes = list(pool.map(one, [(pct, r) for r in SETS]))
        if any(codes):
            sys.exit(f"FAILED: {sum(c != 0 for c in codes)}")
        print(pct, "DONE", flush=True)
        analyse()


def ci(x, level=0.95):
    """Mean, interval and two-sided p over independent sets (ordinary t)."""
    from scipy import stats
    x = np.asarray(x, float)
    se = x.std(ddof=1) / np.sqrt(len(x))
    h = stats.t.ppf((1 + level) / 2, len(x) - 1) * se
    return [round(float(v), 4) for v in (x.mean(), x.mean() - h, x.mean() + h)] + [float(2 * stats.t.sf(abs(x.mean()) / se, len(x) - 1))]


def holm(p):
    order, out, top = np.argsort(p), np.empty(len(p)), 0.0
    for i, j in enumerate(order):
        top = max(top, (len(p) - i) * p[j])
        out[j] = min(top, 1)
    return out.round(4).tolist()


def analyse():
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    kinds, out = ["gaussian_noise", "random_missing", "block_gaps", "drift", "modality_loss"], {}
    for pct in PCTS:
        files = [os.path.join(OUT, f"d{pct}_set_{r}.csv") for r in SETS]
        if not all(map(os.path.exists, files)):
            continue
        d = pd.concat(map(pd.read_csv, files), ignore_index=True)
        d["cond"] = d.degradation + ":" + d.level.astype(str).str.replace(r"\.0$", "", regex=True)
        u = d.pivot(index=["method", "set"], columns="cond", values="f1")
        assert u.notna().all(axis=None) and u.groupby("method").size().eq(len(SETS)).all()
        base = [c for c in u.columns if c.split(":")[0] in kinds]
        assert len(base) == 15, base
        sets = {"damaged_15": base, "no_flow_loss": [c for c in base if c != "modality_loss:flow"],
                "no_flow_loss_or_drift": [c for c in base if c != "modality_loss:flow" and not c.startswith("drift:")], "clean": ["clean:0"],
                **{k: [c for c in base if c.startswith(k + ":")] for k in kinds}, **{c: [c] for c in u.columns if c not in base}}
        have = set(u.index.unique("method"))
        pairs = [p for p in (("robust", "standard"), ("robust", "contrastive"), ("contrastive", "standard"), ("robust", "weekday_night"),
                             ("robust", "boosted_damaged"), ("robust", "boosted"), ("boosted_damaged", "boosted"), ("robust", "night_flow"),
                             ("robust_weekday", "robust"), ("robust_weekday", "weekday_night"), ("robust_weekday", "boosted_damaged"),
                             ("robust_faults", "robust"), ("robust_faults", "weekday_night"), ("boosted_damaged", "weekday_night"))
                 if set(p) <= have]
        o = out[f"{pct}%"] = {}
        for name, conds in sets.items():
            m = u[conds].mean(axis=1).unstack("set")
            o[name] = {"mean_f1": m.mean(axis=1).round(4).to_dict(), **{f"{a} minus {b}": ci(m.loc[a] - m.loc[b]) for a, b in pairs}}
        fam = [f"{a} minus {b}" for a, b in pairs[:5]] if not pct else [f"robust minus {b}" for b in ("standard", "weekday_night", "boosted_damaged")]
        o["holm_damaged_15"] = dict(zip(fam, holm([o["damaged_15"][f][3] for f in fam])))
        if not pct:
            m = u[base].mean(axis=1).unstack("set")
            o["contrastive_90ci"] = ci(m.loc["contrastive"] - m.loc["standard"], 0.90)[:3]
        o["clean_events"] = d[d.degradation == "clean"].groupby("method")[["event_recall", "median_delay_h", "false_alarms_per_day"]].mean().round(4).T.to_dict()
        k = pd.concat([pd.read_csv(os.path.join(OUT, f"leaks_d{pct}_set_{r}.csv")) for r in SETS])
        k["size"] = pd.cut(k.flow, [0, 50, 100, 200, 400, 800, np.inf], right=False)
        o["leaks_by_size"] = {m: {str(i): [int(g.hit.count()), round(float(g.hit.mean()), 3), round(float(g.delay_h.median()), 1)]
                                  for i, g in e.groupby("size", observed=True)} for m, e in k.groupby("method")}
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print("written", os.path.join(OUT, "summary.json"), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(int(sys.argv[2]), int(sys.argv[3]))
    elif sys.argv[1] == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
    else:
        analyse()
