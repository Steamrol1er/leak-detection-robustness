"""Round 19: stronger rivals, physical fault sizes, training on one kind of damage, and paired small-leak twins (five splits).

Methods, scored on identical seeded damage at 0% and at 3, 5 and 10% day-to-day demand (round 17 scenarios):
  standard, robust          the fused supervised detectors with all labels (0%: trained again here; else the round 17 models)
  robust_weekday            the robust detector reading each sensor minus the same weekday and time of the first week
  noise_only, gaps_only, dropout_only   0% only: robust training cut down to one kind of damage
  logistic, boosted         scikit-learn models on 32 summary features of the same weekday residuals; "_damaged" = trained on three
                            copies of the windows carrying the robust-training damage
  median8                   no training: median over the eight sensors of the 24 h mean weekday residual, in units of its leak-free SD
  night_flow, weekday_night the two night rules
Every method sets its threshold on clean validation data. Model settings are library defaults or those of the main runs; nothing was tuned.

Fixed before running. Main outcomes, F1 over the 15 original conditions: robust minus median8 and robust minus boosted_damaged at each
demand level; robust_weekday minus weekday_night at each level; for the one-damage detectors, the gain over standard on the kinds
of damage that each did not train on. Physical faults (PHYS) are reported by kind and size. The sizes are a bracket chosen by hand.
Small leaks: alarms after the onset with the leak against the same scenario simulated without it (0% only).

Run: python scripts/round19.py run [workers] [first|second]   ->  results_r19/cv_<pct>_split_<k>.csv (a finished job is skipped)
     python scripts/round19.py analyse                        ->  results_r19/summary.json
"""
import copy
import ctypes
import json
import os
import subprocess
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
import round17 as R17  # noqa: E402

OUT = os.path.join(ROOT, "results_r19")
PCTS = (0, 3, 5, 10)
DAY = 48
PHYS = ([("offset_pressure", m) for m in (0.25, 0.5, 1.0, 2.0)] + [("offset_flow", p) for p in (2, 5, 10)]
        + [("offset_inlet", p) for p in (2, 5, 10)] + [("drift_pressure_m", m) for m in (0.5, 1.0, 2.0)]
        + [("drift_flow_pct", p) for p in (2, 5, 10)] + [("meter_noise", j) for j in (0, 1, 2)])
METER_NOISE = ((0.1, 0.01), (0.25, 0.02), (0.5, 0.05))  # pressure SD in m, flow SD as a share of the reading
ONE_KIND = {"noise_only": (dict(missing_max=0.0, gap_max_steps=0), 0.0), "gaps_only": (dict(noise_max=0.0), 0.0),
            "dropout_only": (dict(p=0.0), None)}  # robust-training settings changed, modality dropout (None = keep)


def physical(s, norm, name, level, groups):
    """Faults in metres and per cent of the reading, on the raw signal, then normalised."""
    import degradations as D
    rng, raw = D._rng(s.index, name, level), s.signals().astype(float)
    T, d = len(raw), np.zeros_like(raw, dtype=float)
    P, F = groups["pressure"], groups["flow"]
    sign, late = (1 if rng.random() < 0.5 else -1), np.arange(T) >= int(rng.integers(T // 4, T // 2))  # same start as a frozen sensor
    if name == "meter_noise":
        sp, sf = METER_NOISE[level]
        d[:, P] = rng.normal(0, sp, (T, len(P)))
        d[:, F] = raw[:, F] * rng.normal(0, sf, (T, len(F)))
    elif name == "offset_pressure":
        d[:, rng.choice(P)] = sign * level * late
    elif name == "drift_pressure_m":
        d[:, rng.choice(P)] = sign * np.linspace(0, level, T)
    else:
        c = F[0] if name == "offset_inlet" else rng.choice(F)
        d[:, c] = raw[:, c] * sign * level / 100 * (np.linspace(0, 1, T) if name == "drift_flow_pct" else late)
    x = norm.scenario(s) + d / norm.std
    return x.astype(np.float32), np.ones_like(x, dtype=np.float32)


def week(s, norm):
    """The first week, repeated: no leak starts before day 7."""
    x = norm.scenario(s)
    return np.tile(x[:7 * DAY], (len(x) // (7 * DAY) + 1, 1))[:len(x)]


def features(X):
    """Windows of weekday residuals (values and mask) -> per sensor: 24 h mean, last 6 h mean, 24 h SD, share observed."""
    C = X.shape[1] // 2
    v, m = X[:, :C].astype(np.float64), X[:, C:].astype(np.float64)
    n, n6 = m.sum(2), m[..., -12:].sum(2)
    mean = np.where(n > 0, (v * m).sum(2) / np.maximum(n, 1), np.nan)
    last = np.where(n6 > 0, (v * m)[..., -12:].sum(2) / np.maximum(n6, 1), np.nan)
    sd = np.sqrt(np.where(n > 0, (((v - np.nan_to_num(mean)[..., None]) ** 2) * m).sum(2) / np.maximum(n, 1), np.nan))
    return np.concatenate([mean, last, sd, n / X.shape[2]], 1)


def median8(X, sign, sd=None):
    """Median over sensors of the 24 h mean residual, signed so that a leak is positive; NaN if every sensor is silent."""
    C = X.shape[1] // 2
    v, m = X[:, :C], X[:, C:]
    n = m.sum(2)
    z = np.where(n > 0, (v * m).sum(2) / np.maximum(n, 1), np.nan) * sign
    if sd is None:
        return z
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(z / sd, axis=1)


def worker(pct, k):
    import torch
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    import degradations as D
    import rule_baseline as RB
    import run_experiment as R
    from data import Normaliser, build_set, channel_groups, labelled_subset, load_scenarios, scenario_windows, split_scenarios
    from metrics import event_metrics, window_metrics
    from train import choose_threshold, corrupt, modality_dropout, predict_proba, train_detector
    torch.set_num_threads(2)
    cfg, rob = R17.config("standard", pct, k), R17.config("robust", pct, k)
    parts = split_scenarios(load_scenarios(cfg, os.path.join(ROOT, cfg["generation"]["out_dir"])), cfg)
    norm, groups = Normaliser(parts["train"], int(cfg["data"]["baseline_days"] * DAY)), channel_groups(cfg)
    keep, stride, ka = R.keep_for("both", groups), cfg["data"]["eval_stride"], cfg["evaluation"]["alarm_consecutive"]
    train = labelled_subset(parts["train"], 1.0, k)

    def windows(s, xm=None, residual=False, step=stride):
        x, m = xm if xm else (norm.scenario(s), np.ones((len(s.labels), len(keep)), np.float32))
        return scenario_windows(s, norm, cfg, step, keep, x_override=x - week(s, norm) if residual else x, mask_override=m)

    def stack(scens, residual, step):
        got = [windows(s, None, residual, step) for s in scens]
        return np.concatenate([g[0] for g in got]), np.concatenate([g[1] for g in got])

    ts = cfg["data"]["train_stride"]
    raw_tr, raw_va = stack(train, False, ts), stack(parts["val"], False, stride)
    res_tr, res_va = stack(train, True, ts), stack(parts["val"], True, stride)
    assert np.array_equal(raw_tr[0], build_set(train, norm, cfg, ts, keep)[0])

    methods = {}  # name -> (score of one scenario's damaged signals, threshold)

    def net(name, c, tr, va, residual):
        t0 = time.time()
        path = os.path.join(R17.OUT, "models", f"cv_{pct}_split_{k}_{name}.pt")
        own = os.path.join(OUT, "models", f"cv_{pct}_split_{k}_{name}.pt")
        old = next((p for p in (own, path) if os.path.exists(p) and (pct or p == own)), None)
        if old:
            z = torch.load(old, weights_only=False)
            model, thr = z["model"], z["thr"]
        else:
            model = train_detector(*tr, *va, c, k, None, groups)
            thr = choose_threshold(predict_proba(model, va[0]), va[1])
            torch.save(dict(model=model, thr=thr, keep=keep), own)
        methods[name] = (lambda s, xm: predict_proba(model, windows(s, xm, residual)[0]), thr)
        print(f"{name}: {time.time() - t0:.0f}s{' (loaded)' if old else ''}", flush=True)

    net("standard", cfg, raw_tr, raw_va, False)
    net("robust", rob, raw_tr, raw_va, False)
    net("robust_weekday", rob, res_tr, res_va, True)
    if not pct:
        for name, (change, p_drop) in ONE_KIND.items():
            c = copy.deepcopy(rob)
            c["training"]["corruption"].update(change)
            if p_drop is not None:
                c["variants"]["modality_dropout_p"] = p_drop
            net(name, c, raw_tr, raw_va, False)

    gen, rng = torch.Generator().manual_seed(k + 7), np.random.default_rng(k)
    X = torch.from_numpy(res_tr[0])
    copies = [modality_dropout(corrupt(X, rob, gen), groups, rob["variants"]["modality_dropout_p"], rng).numpy() for _ in range(3)]
    sets = {"": (features(res_tr[0]), res_tr[1]), "_damaged": (np.concatenate([features(c) for c in copies]), np.tile(res_tr[1], 3))}
    fva = features(res_va[0])
    for tag, (f, y) in sets.items():
        for name, est in (("logistic", make_pipeline(SimpleImputer(strategy="constant", fill_value=0.0), StandardScaler(),
                                                     LogisticRegression(class_weight="balanced", max_iter=2000))),
                          ("boosted", HistGradientBoostingClassifier(class_weight="balanced", early_stopping=False, random_state=k))):
            t0 = time.time()
            est.fit(f, y)
            methods[name + tag] = (lambda s, xm, est=est: est.predict_proba(features(windows(s, xm, True)[0]))[:, 1],
                                   choose_threshold(est.predict_proba(fva)[:, 1], res_va[1]))
            print(f"{name + tag}: {time.time() - t0:.0f}s", flush=True)

    sign = np.array([-1.0] * len(groups["pressure"]) + [1.0] * len(groups["flow"]))  # a leak lowers pressure and raises flow
    free = [windows(s, None, True) for s in train if not s.has_leak]
    sd = np.concatenate([median8(w, sign)[e >= 7 * DAY] for w, _, e in free]).std(0)
    pv = median8(res_va[0], sign, sd)
    lo, hi = np.percentile(pv, 0.5), np.percentile(pv, 99.5)
    squash = lambda p: np.clip((pd.Series(p).ffill().fillna(0.0).to_numpy() - lo) / (hi - lo), 0, 1)  # noqa: E731
    methods["median8"] = (lambda s, xm: squash(median8(windows(s, xm, True)[0], sign, sd)), choose_threshold(squash(pv), res_va[1]))
    for r in R17.RULES:
        fn, thr = RB.fit_rule(cfg, norm, groups, r, parts["val"])
        methods[r] = (lambda s, xm, fn=fn: fn(s, *xm)[0], thr)

    rows = []
    for name, level in list(D.conditions(cfg)) + PHYS:
        dam = [physical(s, norm, name, level, groups) if (name, level) in PHYS else
               D.apply(norm.scenario(s), name, level, s.index, groups, cfg) for s in parts["test"]]
        got = [windows(s)[1:] for s in parts["test"]]
        y = np.concatenate([g[0] for g in got])
        for m, (score, thr) in methods.items():
            ps = [score(s, xm) for s, xm in zip(parts["test"], dam)]
            rows.append(dict(method=m, degradation=name, level=level, **window_metrics(np.concatenate(ps), y, thr),
                             **event_metrics([(p, g[1], s.onset, stride) for p, g, s in zip(ps, got, parts["test"])], thr, ka, 0.5)))
    if not pct:  # small leaks and their twins without the leak
        cases = [load_scenarios(cfg, os.path.join(ROOT, d)) for d in ("data/scenarios_small", "data/scenarios_small_twins")]
        pairs = [(a, b) for a, b in zip(*cases) if a.has_leak]
        out = []
        for a, b in pairs:
            assert a.index == b.index and not b.has_leak
            gap = np.abs(a.signals()[:a.onset] - b.signals()[:a.onset]).max(0)
            assert gap[:len(groups["pressure"])].max() < 0.01 and gap[len(groups["pressure"]):].max() < 1, (a.index, gap)
            for m, (score, thr) in methods.items():
                hit = [event_metrics([(score(s, (norm.scenario(s), np.ones((len(s.labels), len(keep)), np.float32))),
                                       windows(s)[2], a.onset, stride)], thr, ka, 0.5)["event_recall"] for s in (a, b)]
                out.append(dict(split=k, scenario=a.index, method=m, leak=hit[0], twin=hit[1]))
        pd.DataFrame(out).to_csv(os.path.join(OUT, f"small_split_{k}.csv"), index=False)
    path = os.path.join(OUT, f"cv_{pct}_split_{k}.csv")
    pd.DataFrame(rows).assign(split=k, pct=pct).to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)


def twins():
    """The small-leak scenarios without their leaks: the leak has its own random stream, so all else is the same."""
    if os.path.exists(os.path.join(ROOT, "data", "scenarios_small_twins", "scenario_0059.npz")):
        return
    c = yaml.safe_load(open(os.path.join(ROOT, "configs", "small_leaks.yaml")))
    c["generation"].update(out_dir="data/scenarios_small_twins", leak_probability=0.0, workers=6)
    path = os.path.join(OUT, "small_twins.yaml")
    yaml.safe_dump(c, open(path, "w"))
    with open(os.path.join(OUT, "gen_twins.log"), "a") as log:
        subprocess.check_call([sys.executable, os.path.join(ROOT, "src", "generate_scenarios.py"), "--config", path], cwd=ROOT,
                              env={**os.environ, "OMP_NUM_THREADS": "1"}, stdout=log, stderr=subprocess.STDOUT)


def run(workers, half):
    if os.name == "nt":  # stay awake, low priority, half of the logical processors; child processes inherit the last two
        k32 = ctypes.windll.kernel32
        k32.SetThreadExecutionState(0x80000000 | 0x00000001)
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        h = ctypes.c_void_p(k32.GetCurrentProcess())
        assert k32.SetPriorityClass(h, 0x40) and k32.SetProcessAffinityMask(h, ctypes.c_size_t(dict(first=0xFF, second=0xFF00)[half]))
    os.makedirs(os.path.join(OUT, "models"), exist_ok=True)
    twins()
    env = {**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "PYTHONIOENCODING": "utf-8"}

    def one(a):
        if os.path.exists(os.path.join(OUT, f"cv_{a[0]}_split_{a[1]}.csv")):
            return 0
        with open(os.path.join(OUT, f"cv_{a[0]}_split_{a[1]}.log"), "a") as log:
            code = subprocess.call([sys.executable, os.path.abspath(__file__), "worker", str(a[0]), str(a[1])], cwd=ROOT, env=env,
                                   stdout=log, stderr=subprocess.STDOUT)
        print(a, "exit", code, flush=True)
        return code
    with ThreadPoolExecutor(workers) as pool:
        codes = list(pool.map(one, [(p, k) for p in PCTS for k in range(5)]))
    if any(codes):
        sys.exit(f"FAILED: {sum(c != 0 for c in codes)}")
    print("ALL DONE", flush=True)
    analyse()


def load():
    d = pd.concat([pd.read_csv(os.path.join(OUT, f"cv_{p}_split_{k}.csv")) for p in PCTS for k in range(5)], ignore_index=True)
    return d.assign(cond=d.degradation + ":" + d.level.astype(str).str.replace(r"\.0$", "", regex=True))


def analyse():
    from corrected_intervals import NB, ci
    d = load()
    # standard, robust and the rules must reproduce the main runs (0%) and round 17 (the rest)
    old = [R17.tidy(R17.baseline()).f1]
    for p in PCTS[1:]:
        e = pd.concat([pd.read_csv(os.path.join(R17.OUT, f"cv_{p}_split_{k}.csv")) for k in range(5)], ignore_index=True)
        old.append(R17.tidy(e.assign(cond=e.degradation + ":" + e.level.astype(str))).f1)
    out = {}
    for p, o in zip(PCTS, old):
        f = d[d.pct == p].set_index(["method", "split", "cond"]).f1
        gap = (f - o.reindex(f.index)).abs().dropna()
        assert len(gap) == 4 * 5 * 23, len(gap)
        base = [c for c in f.index.unique("cond") if c.startswith(("gaussian_noise:", "random_missing:", "block_gaps:", "drift:", "modality_loss:"))]
        assert len(base) == 15, base
        kinds = {k: [c for c in base if c.startswith(k)] for k in ("gaussian_noise:", "random_missing:", "block_gaps:", "drift:", "modality_loss:")}
        sets = {"clean": ["clean:0"], "damaged_15": base, **kinds, "drift_inlet": ["drift_inlet:2"], "flatline": ["flatline:1", "flatline:3"],
                **{f"{n}:{l}": [f"{n}:{l:g}"] for n, l in PHYS}}
        u = f.unstack("cond")
        res = out[f"{p}%"] = {"largest_gap_to_saved": float(gap.max())}
        for name, conds in sets.items():
            m = u[conds].mean(axis=1).unstack("split")
            assert m.notna().all(axis=None), name
            pairs = [("robust", x) for x in m.index if x != "robust"] + [("robust_weekday", "weekday_night"), ("robust_weekday", "median8")]
            pairs += [(x, "standard") for x in ONE_KIND if x in m.index]
            res[name] = {"mean_f1": m.mean(axis=1).round(4).to_dict(), **{f"{a} minus {b}": ci(m.loc[a] - m.loc[b], corr=NB) for a, b in pairs}}
    t = pd.concat([pd.read_csv(os.path.join(OUT, f"small_split_{k}.csv")) for k in range(5)])
    rng, out["small_leaks"] = np.random.default_rng(0), {}
    for m, g in t.groupby("method"):
        a, b = (g.pivot(index="split", columns="scenario", values=c).to_numpy() for c in ("leak", "twin"))
        z, (ns, nc) = a - b, a.shape
        draws = [z[rng.integers(ns, size=ns)][:, rng.integers(nc, size=nc)].mean() for _ in range(2000)]
        out["small_leaks"][m] = dict(leak=a.mean(), twin=b.mean(), diff=z.mean(), lo=np.percentile(draws, 2.5), hi=np.percentile(draws, 97.5))
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=float)
    print("written", os.path.join(OUT, "summary.json"))


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(int(sys.argv[2]), int(sys.argv[3]))
    elif sys.argv[1] == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 4, sys.argv[3] if len(sys.argv) > 3 else "second")
    else:
        analyse()
