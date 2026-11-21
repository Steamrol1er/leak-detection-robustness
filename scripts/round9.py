"""Round 9: a faster drift screen, and the switch rescored with screened pressure-only scores.

Retrains the robust fused and robust pressure-only supervised detectors (100% labels) of the five r5 splits with the
same seeds and thread count, and this time keeps the models, so any screen can be applied afterwards.
Run: python scripts/round9.py train [workers]  ->  results_r9/models/<arm>_split_<k>.pt
     python scripts/round9.py score [workers]  ->  results_r9/<arm>_split_<k>.npz (+ .json flags)
     python scripts/round9.py analyse          ->  results_r9/summary.json
"""
import ctypes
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

OUT = os.path.join(ROOT, "results_r9")
MODELS = os.path.join(OUT, "models")
ARMS = ("both", "pressure")
SPLITS = range(5)


KAPPA = 4.0       # weight on the "other sensors still agree" term; set by hand on splits 0 and 1 during development
FLOOR = 0.05      # smallest drift threshold, in training SDs (clean residuals sit near 0.01-0.03)
HOLD_MIN = 12     # a pair's 24-h mean needs at least 12 jointly observed readings before it is trusted
MIN_OTHERS = 3    # "the others still agree" means little with fewer than three of them reporting (guard added after
                  # the first five-split pass flagged flow meters when every pressure sensor was lost)


# ---------------------------------------------------------------- screen v2: is one sensor the odd one out?
def pair_matrix(xf, m, ref):
    """r[t, c, j] = |24-h causal mean| of c's residual from a linear fit on j over the reference days, using steps where
    both were really observed. Through gaps the last trusted value is held, so a pair that goes quiet cannot make a
    leak look like a one-sensor fault. ok[t, c, j]: the pair has been trusted at least once by t."""
    T, C = xf.shape
    S = 48  # the 24-h window of screen v1
    r = np.zeros((T, C, C)); ok = np.zeros((T, C, C), bool)
    lo = np.maximum(np.arange(1, T + 1) - S, 0)
    for c in range(C):
        for j in range(C):
            if j == c:
                continue
            w = ((m[:, c] > 0) & (m[:, j] > 0)).astype(float)
            sel = w[:ref] > 0
            if sel.sum() < 12:
                continue  # too little reference data to fit this pair
            co = np.linalg.lstsq(np.c_[np.ones(sel.sum()), xf[:ref, j][sel]], xf[:ref, c][sel], rcond=None)[0]
            e = xf[:, c] - co[0] - co[1] * xf[:, j]
            cs, cn = np.r_[0, np.cumsum(e * w)], np.r_[0, np.cumsum(w)]
            num, den = cs[1:] - cs[lo], cn[1:] - cn[lo]
            r[:, c, j] = np.where(den > 0, np.abs(num) / np.maximum(den, 1), 0)
            ok[:, c, j] = den >= HOLD_MIN
    idx = np.where(ok, np.arange(T)[:, None, None], 0)
    np.maximum.accumulate(idx, axis=0, out=idx)
    return np.take_along_axis(r, idx, 0), np.maximum.accumulate(ok, axis=0)


def isolation(r, ok, out=(), act=None):
    """D[t, c] = (how badly c disagrees with the sensor it agrees with best) - KAPPA x (the worst disagreement among
    the other sensors). A drifting sensor disagrees with everyone while the rest agree; a leak moves several at once.
    Sensors in `out` (already dropped) take no part; act[t, c] marks sensors reporting in the last 24 h, and c is not
    judged while fewer than MIN_OTHERS others are reporting."""
    T, C, _ = r.shape
    Dm = np.full((T, C), -np.inf)
    for c in range(C):
        if c in out:
            continue
        js = [j for j in range(C) if j != c and j not in out]
        oth = [i for i in range(C) if i != c and i not in out]
        if not js:
            continue
        a = np.where(ok[:, c, js], r[:, c, js], np.inf).min(1)
        a = np.where(np.isfinite(a), a, 0)
        b = (r[:, oth][:, :, oth] * ok[:, oth][:, :, oth]).reshape(T, -1).max(1)
        Dm[:, c] = a - KAPPA * b
        if act is not None:
            Dm[act[:, oth].sum(1) < MIN_OTHERS, c] = -np.inf
    return Dm


def reporting(m, window=48):
    """(T, C) bool: the sensor gave at least one reading in the last `window` steps."""
    cs = np.cumsum(np.vstack([np.zeros((1, m.shape[1])), m > 0]), 0)
    lo = np.maximum(np.arange(1, len(m) + 1) - window, 0)
    return (cs[1:] - cs[lo]) > 0


def calibrate2(val, norm, groups, cfg, ref):
    """Per-sensor threshold: 1.1 x the largest isolation score on validation (leaks included) under clean and
    rehearsable damage, at least FLOOR."""
    from run_experiment import VAL_DAMAGE
    import round6 as R6
    top = np.full(len(groups["pressure"]) + len(groups["flow"]), -np.inf)
    for name, level in [("clean", 0)] + VAL_DAMAGE:
        for s in val:
            x, m = D.apply(norm.scenario(s), name, level, s.index, groups, cfg)
            m = m.copy(); m[R6.flat_onsets(x, m)] = 0
            top = np.maximum(top, isolation(*pair_matrix(D.causal_ffill(x, m), m, ref), act=reporting(m))[ref:].max(0))
    return R6.MARGIN * np.maximum(top, FLOOR)


def screen2(x, m, cal, ref):
    """Frozen sensors as in screen v1; then up to MAX_FLAGS sensors that become the odd one out are dropped from the
    first window they cross their threshold. Only the odd sensor is dropped, not its partner."""
    import round6 as R6
    m = m.copy()
    flat = R6.flat_onsets(x, m)
    flags = [(int(np.argmax(flat[:, c])), int(c), "frozen") for c in np.where(flat.any(0))[0]]
    m[flat] = 0
    r, ok = pair_matrix(D.causal_ffill(x, m), m, ref)
    act = reporting(m)
    out, t0 = [], ref
    for _ in range(R6.MAX_FLAGS):
        z = isolation(r, ok, out, act) / cal
        z[:t0] = -np.inf
        hit = np.argwhere(z > 1)
        if not len(hit):
            break
        t = int(hit[:, 0].min()); c = int(np.argmax(z[t]))
        if m[t:, c].any():
            m[t:, c] = 0
            flags.append((t, c, "drift"))
        out.append(c); t0 = t
    return m, flags


def _selfcheck():
    rng = np.random.default_rng(0)
    T, ref = 1344, 144
    base = np.sin(np.arange(T) / 7.6)[:, None] * np.array([1.0, 0.8, 1.2, 0.9, 1.1])
    x = base + rng.normal(0, 0.01, (T, 5)); m = np.ones_like(x)
    cal = 1.1 * np.maximum(isolation(*pair_matrix(x, m, ref), act=reporting(m))[ref:].max(0), FLOOR)
    assert screen2(x, m, cal, ref)[1] == []
    xd = x.copy(); xd[:, 2] += np.linspace(0, 2, T)
    fl = screen2(xd, m, cal, ref)[1]
    assert [c for _, c, k in fl if k == "drift"] == [2], fl
    m3 = m.copy(); m3[:, 3:] = 0
    assert [f for f in screen2(xd, m3, cal, ref)[1] if f[2] == "drift"] == []  # two others are too few to judge
    assert not switch_mask(np.c_[np.zeros((T, 2)), np.ones((T, 1))], [(200, 2, "drift")], [2], [0, 1],
                           np.arange(47, T, 2), 48).any()  # no pressure reading: never hand over
    xz = x.copy(); xz[600:, 1] = xz[600, 1]
    assert (600 + 11, 1, "frozen") in screen2(xz, m, cal, ref)[1]


def setup(k):
    from data import Normaliser, channel_groups, load_scenarios, split_scenarios
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "r5_robust.yaml")))
    cfg["data"]["split_seed"] = 100 + k
    parts = split_scenarios(load_scenarios(cfg, os.path.join(ROOT, cfg["generation"]["out_dir"])), cfg)
    ref = int(cfg["data"]["baseline_days"] * 24 * 60 / cfg["generation"]["step_minutes"])
    return cfg, parts, Normaliser(parts["train"], ref), channel_groups(cfg), ref


def train_job(arm, k):
    import torch
    from data import build_set, labelled_subset
    from run_experiment import keep_for
    from train import choose_threshold, predict_proba, train_detector

    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", 2)))
    cfg, parts, norm, groups, _ = setup(k)
    keep = keep_for(arm, groups)
    stride = cfg["data"]["eval_stride"]
    x_va, y_va = build_set(parts["val"], norm, cfg, stride, keep)
    x_tr, y_tr = build_set(labelled_subset(parts["train"], 1.0, k), norm, cfg, cfg["data"]["train_stride"], keep)
    model = train_detector(x_tr, y_tr, x_va, y_va, cfg, k, None, groups if arm == "both" else None, lambda *_: None)
    thr = choose_threshold(predict_proba(model, x_va), y_va)
    os.makedirs(MODELS, exist_ok=True)
    torch.save(dict(model=model, thr=thr, keep=keep), os.path.join(MODELS, f"{arm}_split_{k}.pt"))
    print(f"{arm} split {k}: done, thr {thr:.3f}", flush=True)


def score_job(k):
    """Both saved models on every test condition: raw, behind screen v1 (round 6) and behind screen v2."""
    import torch
    import round6 as R6
    from data import scenario_windows
    from train import predict_proba

    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", 2)))
    cfg, parts, norm, groups, ref = setup(k)
    stride = cfg["data"]["eval_stride"]
    nets = {a: torch.load(os.path.join(MODELS, f"{a}_split_{k}.pt"), weights_only=False) for a in ARMS}
    cal1, part = R6.calibrate(parts["train"], parts["val"], norm, groups, cfg, ref)
    cal2 = calibrate2(parts["val"], norm, groups, cfg, ref)
    out = dict(cal1=cal1, cal2=cal2, **{f"thr_{a}": nets[a]["thr"] for a in ARMS})
    flags = {}
    for name, level in D.conditions(cfg):
        key = f"{name}:{level}"
        sc = {f"{a}|{v}": [] for a in ARMS for v in ("raw", "v1", "v2")}
        ys, fl = [], []
        x0s = [norm.scenario(s) for s in parts["test"]]
        for s, x0 in zip(parts["test"], x0s):
            x, m = D.apply(x0, name, level, s.index, groups, cfg)
            m1, f1 = R6.screen(x, m, cal1, ref, part)
            m2, f2 = screen2(x, m, cal2, ref)
            for a in ARMS:
                for v, mm in (("raw", m), ("v1", m1), ("v2", m2)):
                    xw, y, ends = scenario_windows(s, norm, cfg, stride, nets[a]["keep"], x_override=x, mask_override=mm)
                    sc[f"{a}|{v}"].append(predict_proba(nets[a]["model"], xw))
            ys.append(y)
            faulty = np.where(np.abs(x - x0).max(0) > 1e-9)[0].tolist() if name in R6.FAULTS else []
            fl.append(dict(scenario=s.index, leak=bool(s.has_leak), faulty=faulty, v1=f1, v2=f2))
        for kk, v in sc.items():
            out[f"{key}|{kk}"] = np.stack(v)
        out[f"{key}|y"] = np.stack(ys)
        flags[key] = fl
    out.update(ends=ends, test_onset=[s.onset if s.has_leak else -1 for s in parts["test"]],
               test_index=[s.index for s in parts["test"]])
    np.savez_compressed(os.path.join(OUT, f"split_{k}.npz"), **out)
    json.dump(flags, open(os.path.join(OUT, f"split_{k}.json"), "w"))
    print(f"split {k}: scored", flush=True)


def switch_mask(m, flags, flow, pressure, ends, window):
    """(n_windows,) bool: the pressure-only model takes over once the screen has flagged a flow meter, or while no flow
    reading is left in the 24-h window (causal), but never while it has no pressure reading to work with."""
    t_flag = min([t for t, c, _ in flags if c in flow], default=np.inf)
    idx = ends[:, None] - np.arange(window - 1, -1, -1)[None, :]
    no_flow = (m[idx][:, :, flow] == 0).all(axis=(1, 2))
    no_pressure = (m[idx][:, :, pressure] == 0).all(axis=(1, 2))
    return ((ends >= t_flag) | no_flow) & ~no_pressure


def analyse():
    import pandas as pd
    from scipy import stats
    from metrics import event_metrics, window_metrics

    rows, scr = [], []
    repro = []
    for k in SPLITS:
        cfg, parts, norm, groups, ref = setup(k)
        flow, window = groups["flow"], cfg["data"]["window_steps"]
        k_alarm, stride, step_h = cfg["evaluation"]["alarm_consecutive"], cfg["data"]["eval_stride"], cfg["generation"]["step_minutes"] / 60
        z = np.load(os.path.join(OUT, f"split_{k}.npz"))
        fl = json.load(open(os.path.join(OUT, f"split_{k}.json")))
        assert list(z["test_index"]) == [s.index for s in parts["test"]]
        ends, onsets = z["ends"], z["test_onset"]
        tb, tp = float(z["thr_both"]), float(z["thr_pressure"])
        r6 = np.load(os.path.join(ROOT, "results_r6", f"robust_split_{k}.npz"))
        r5p = np.load(os.path.join(ROOT, "results_r5", "robust", f"split_{k}", "scores", f"{k}_pressure_1.0_supervised.npz"))
        repro.append(dict(split=k, both_vs_r6=float(np.abs(z["clean:0|both|raw"] - r6["clean:0|raw"].astype(float)).max()),
                          pressure_vs_r5=float(np.abs(z["clean:0|pressure|raw"] - r5p["clean:0"].astype(float) / 65535).max())))
        for name, level in D.conditions(cfg):
            key = f"{name}:{level}"
            y = z[f"{key}|y"]
            masks = {}
            for v in ("v1", "v2"):
                masks[v] = np.stack([switch_mask(D.apply(norm.scenario(s), name, level, s.index, groups, cfg)[1], e[v], flow,
                                                 groups["pressure"], ends, window)
                                     for s, e in zip(parts["test"], fl[key])])
            variants = {f"{a}_{v}": (z[f"{key}|{a}|{v}"].astype(float), tb if a == "both" else tp) for a in ARMS for v in ("raw", "v1", "v2")}
            for v in ("v1", "v2"):
                pf, pp = z[f"{key}|both|{v}"].astype(float), z[f"{key}|pressure|{v}"].astype(float)
                variants[f"switch_{v}"] = (np.clip(0.5 * np.where(masks[v], pp / tp, pf / tb), 0, 1), 0.5)
            # the round-8 switch: screened fused, unscreened pressure-only
            pf, pp = z[f"{key}|both|v1"].astype(float), z[f"{key}|pressure|raw"].astype(float)
            variants["switch_r8"] = (np.clip(0.5 * np.where(masks["v1"], pp / tp, pf / tb), 0, 1), 0.5)
            for v, (sc, th) in variants.items():
                per = [(sc[i], ends, (o if o >= 0 else None), stride) for i, o in enumerate(onsets)]
                rows.append(dict(split=k, cond=key, variant=v, **window_metrics(sc.ravel(), y.ravel(), th),
                                 **event_metrics(per, th, k_alarm, step_h)))
            for e in fl[key]:
                bad = set(e["faulty"])
                for v in ("v1", "v2"):
                    got = {c for _, c, kind in e[v] if kind == "drift"}
                    first = min([t for t, c, kind in e[v] if kind == "drift" and c in bad], default=None)
                    scr.append(dict(split=k, cond=key, screen=v, leak=e["leak"], drift_flag=bool(got),
                                    wrong=bool(got - bad), caught=bool(got & bad), day=None if first is None else first / 48))
    df, sf = pd.DataFrame(rows), pd.DataFrame(scr)
    df.to_csv(os.path.join(OUT, "metrics.csv"), index=False); sf.to_csv(os.path.join(OUT, "screen_flags.csv"), index=False)
    cols = ["f1", "auprc", "event_recall", "false_alarms_per_day", "median_delay_h"]
    out = dict(repro=repro, mean={f"{c}|{v}": {m: round(float(g[m].mean()), 3) for m in cols} for (c, v), g in df.groupby(["cond", "variant"])})

    def diff(a, b, c):
        x = df[df.cond == c]
        d = x[x.variant == a].set_index("split").f1 - x[x.variant == b].set_index("split").f1
        h = stats.t.ppf(0.975, 4) * d.std(ddof=1) / np.sqrt(5)
        return [round(float(d.mean()), 3), round(float(d.mean() - h), 3), round(float(d.mean() + h), 3)]

    conds = sorted(df.cond.unique())
    out["diff"] = {f"{a}-{b}|{c}": diff(a, b, c) for c in conds for a, b in
                   (("both_v2", "both_v1"), ("switch_v2", "switch_v1"), ("switch_v2", "both_v1"), ("switch_v1", "switch_r8"),
                    ("pressure_v1", "pressure_raw"), ("pressure_v2", "pressure_raw"))}
    out["screen"] = {}
    for (c, v), g in sf.groupby(["cond", "screen"]):
        faulty = g[g.cond.str.startswith("drift")]
        out["screen"][f"{c}|{v}"] = dict(any_drift_flag=round(float(g.drift_flag.mean()), 3), wrong_flag=round(float(g.wrong.mean()), 3),
                                         caught=round(float(g.caught.mean()), 3) if len(faulty) else None,
                                         median_day=None if g.day.isna().all() else round(float(g.day.median()), 1),
                                         by_split_caught=[round(float(x.caught.mean()), 3) for _, x in g.groupby("split")])
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print(json.dumps(repro))
    for c in ("clean:0", "drift:2.0", "drift_inlet:2.0", "drift_node:2.0", "flatline:1", "flatline:3", "modality_loss:flow",
              "random_missing:0.5", "block_gaps:0.5", "gaussian_noise:1.0", "common_outage:0.5"):
        print(c, {v: out["mean"][f"{c}|{v}"]["f1"] for v in ("both_v1", "both_v2", "pressure_raw", "pressure_v2", "switch_r8", "switch_v1", "switch_v2")})
        print("   screen", {v: out["screen"].get(f"{c}|{v}") for v in ("v1", "v2")})


def throttle():
    """Stay awake; idle priority on 6 of the 16 logical cores so the machine stays usable (inherited by the jobs)."""
    if os.name != "nt":
        return
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p  # 64-bit pseudo-handle; the default int return truncates it
    me = ctypes.c_void_p(k32.GetCurrentProcess())
    k32.SetThreadExecutionState(0x80000000 | 0x00000001)
    assert k32.SetPriorityClass(me, 0x40)  # IDLE_PRIORITY_CLASS
    assert k32.SetProcessAffinityMask(me, ctypes.c_size_t(0xFC00))  # cores 10-15


def fan_out(cmd, todo, done_path, workers):
    throttle()
    env = {**os.environ, "TORCH_THREADS": "2", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "PYTHONIOENCODING": "utf-8"}
    os.makedirs(MODELS, exist_ok=True)

    def one(a):
        arm, k = a
        if os.path.exists(done_path(arm, k)):
            return 0
        with open(os.path.join(OUT, f"{cmd}_{arm}_split_{k}.log"), "a") as log:
            code = subprocess.call([sys.executable, os.path.abspath(__file__), cmd + "_job", arm, str(k)], cwd=ROOT,
                                   env=env, stdout=log, stderr=subprocess.STDOUT)
        print(f"{cmd} {arm} split {k}: exit {code}", flush=True)
        return code

    with ThreadPoolExecutor(workers) as pool:
        codes = list(pool.map(one, todo))
    print("ALL DONE" if not any(codes) else f"FAILED: {sum(c != 0 for c in codes)} jobs", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "train_job":
        train_job(sys.argv[2], int(sys.argv[3]))
    elif cmd == "train":
        fan_out("train", [(a, k) for k in SPLITS for a in ARMS],
                lambda a, k: os.path.join(MODELS, f"{a}_split_{k}.pt"), int(sys.argv[2]) if len(sys.argv) > 2 else 3)
    elif cmd == "score_job":
        score_job(int(sys.argv[3]))
    elif cmd == "score":
        _selfcheck()
        fan_out("score", [("all", k) for k in SPLITS], lambda a, k: os.path.join(OUT, f"split_{k}.npz"),
                int(sys.argv[2]) if len(sys.argv) > 2 else 3)
    elif cmd == "analyse":
        throttle()
        analyse()
    elif cmd == "selfcheck":
        _selfcheck(); print("selfcheck ok")
