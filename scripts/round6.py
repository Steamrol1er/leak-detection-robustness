"""Round 6: a sensor-fault screen, the night-flow rule combined with the detector, and a small-leak test set.

Retrains the fused supervised detector (100% labels) of the standard and robust five-split runs with the same seeds,
splits and thread count as results_r5 (the clean scores are checked against it), then scores every test condition
with and without the fault screen, next to the minimum-night-flow rule, and on data/scenarios_small (5 to 20 mm holes,
from configs/small_leaks.yaml).
Run: python scripts/round6.py run [workers]  ->  results_r6/<regime>_split_<k>.npz (+ .json)
     python scripts/round6.py analyse        ->  results_r6/summary.json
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
from metrics import event_metrics, window_metrics  # noqa: E402

OUT = os.path.join(ROOT, "results_r6")
SMALL_DIR = os.path.join(ROOT, "data", "scenarios_small")
REGIMES, SPLITS = ("standard", "robust"), range(5)
FLAT_STEPS = 12   # 6 h of identical readings = frozen sensor
SMOOTH = 48       # 24-h causal mean of the cross-sensor residual
MARGIN = 1.1      # drift threshold = 1.1 x the largest smoothed residual seen on validation data
MAX_FLAGS = 2     # at most two sensors flagged as drifting per scenario
FAULTS = ("flatline", "drift", "drift_inlet", "drift_node")


# ---------------------------------------------------------------- the fault screen (causal, uses observed readings only)
def flat_onsets(x, m):
    """(T, C) bool: True once a sensor has given FLAT_STEPS identical observed readings in a row."""
    T, C = x.shape
    same = np.zeros((T, C), bool)
    same[1:] = (np.abs(np.diff(x, axis=0)) < 1e-9) & (m[1:] > 0) & (m[:-1] > 0)
    run = np.zeros((T, C), int)
    for t in range(1, T):
        run[t] = np.where(same[t], run[t - 1] + 1, 0)
    return run >= FLAT_STEPS - 1


def partners(xs):
    """Each sensor's most similar sensor: highest correlation in clean data (fixed from the training scenarios)."""
    c = np.corrcoef(xs.T)
    np.fill_diagonal(c, -2)
    return c.argmax(1)


def smoothed_residuals(xf, m, ref, part):
    """|24-h causal mean| of each sensor's residual from a linear fit on its partner over the reference days,
    averaged only over steps where both were really observed (filled gaps would look like a mismatch). Training SDs."""
    T, C = xf.shape
    e = np.zeros((T, C))
    w = np.zeros((T, C))
    for c in range(C):
        p = part[c]
        w[:, c] = (m[:, c] > 0) & (m[:, p] > 0)
        ok = w[:ref, c] > 0  # fit on reference readings where both were really observed
        if ok.sum() < 12:
            continue  # too little reference data to check this pair
        A = np.c_[np.ones(ok.sum()), xf[:ref, p][ok]]
        coef = np.linalg.lstsq(A, xf[:ref, c][ok], rcond=None)[0]
        e[:, c] = xf[:, c] - (coef[0] + coef[1] * xf[:, p])
    cs = np.cumsum(np.vstack([np.zeros((1, C)), e * w]), 0)
    cn = np.cumsum(np.vstack([np.zeros((1, C)), w]), 0)
    lo = np.maximum(np.arange(1, T + 1) - SMOOTH, 0)
    num, den = cs[1:] - cs[lo], cn[1:] - cn[lo]
    return np.where(den > 0, np.abs(num) / np.maximum(den, 1), 0.0)


def screen(x, m, cal, ref, part):
    """New mask in which frozen sensors, and both sensors of a pair that stop agreeing, are marked missing,
    plus [(t, c, kind)] of what was flagged. A two-sensor check cannot tell which one drifted, so both are dropped."""
    m = m.copy()
    flat = flat_onsets(x, m)
    flags = [(int(np.argmax(flat[:, c])), int(c), "frozen") for c in np.where(flat.any(0))[0]]
    m[flat] = 0
    xf = D.causal_ffill(x, m)
    r = smoothed_residuals(xf, m, ref, part) / cal
    r[:ref] = 0
    for _ in range(MAX_FLAGS):
        hit = np.argwhere(r > 1)
        if not len(hit):
            break
        t = int(hit[:, 0].min()); c = int(np.argmax(r[t]))
        for j in (c, int(part[c])):
            if m[t:, j].any():
                m[t:, j] = 0
                flags.append((t, j, "drift"))
        r[:, [c, part[c]]] = 0
        r[:, np.isin(part, [c, part[c]])] = 0  # checks that lean on a dropped sensor stop too
    return m, flags


def calibrate(train, val, norm, groups, cfg, ref):
    """Sensor pairs from clean training data; per-sensor drift threshold from validation scenarios (leaks included)
    under clean and rehearsable damage. Returns (thresholds, partners)."""
    from run_experiment import VAL_DAMAGE
    part = partners(np.concatenate([norm.scenario(s) for s in train]))
    top = np.zeros(len(groups["pressure"]) + len(groups["flow"]))
    for name, level in [("clean", 0)] + VAL_DAMAGE:
        for s in val:
            x, m = D.apply(norm.scenario(s), name, level, s.index, groups, cfg)
            m = m.copy(); m[flat_onsets(x, m)] = 0
            xf = D.causal_ffill(x, m)
            z = smoothed_residuals(xf, m, ref, part)[ref:]
            top = np.maximum(top, z.max(0))
    return MARGIN * top, part


def _selfcheck():
    rng = np.random.default_rng(0)
    T, ref = 1344, 144
    base = np.sin(np.arange(T) / 7.6)[:, None] * np.array([1.0, 0.8, 1.2, 0.9])
    x = base + rng.normal(0, 0.01, (T, 4)); m = np.ones_like(x)
    part = partners(x)
    cal = 1.1 * smoothed_residuals(x, m, ref, part)[ref:].max(0)
    assert screen(x, m, cal, ref, part)[1] == []
    xd = x.copy(); xd[:, 2] += np.linspace(0, 2, T)
    fl = screen(xd, m, cal, ref, part)[1]
    assert fl and 2 in [c for _, c, k in fl if k == "drift"], fl
    xz = x.copy(); xz[600:, 1] = xz[600, 1]
    fl = screen(xz, m, cal, ref, part)[1]
    assert (600 + FLAT_STEPS - 1, 1, "frozen") in fl, fl


# ---------------------------------------------------------------- one regime x split
def job(regime, k):
    import torch
    from data import (Normaliser, build_set, channel_groups, labelled_subset, load_scenarios, scenario_windows,
                      split_scenarios)
    from rule_baseline import fit_rule
    from run_experiment import damaged_thresholds
    from train import choose_threshold, predict_proba, train_detector

    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", 2)))
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", f"r5_{regime}.yaml")))
    cfg["data"]["split_seed"] = 100 + k
    seed = k
    scen = load_scenarios(cfg, os.path.join(ROOT, cfg["generation"]["out_dir"]))
    parts = split_scenarios(scen, cfg)
    ref = int(cfg["data"]["baseline_days"] * 24 * 60 / cfg["generation"]["step_minutes"])
    norm = Normaliser(parts["train"], ref)
    groups = channel_groups(cfg)
    keep = groups["pressure"] + groups["flow"]
    stride = cfg["data"]["eval_stride"]

    x_va, y_va = build_set(parts["val"], norm, cfg, stride, keep)
    lab = labelled_subset(parts["train"], 1.0, seed)
    x_tr, y_tr = build_set(lab, norm, cfg, cfg["data"]["train_stride"], keep)
    model = train_detector(x_tr, y_tr, x_va, y_va, cfg, seed, None, groups, lambda *_: None)
    thr = choose_threshold(predict_proba(model, x_va), y_va)
    out = dict(thr_clean=thr, **damaged_thresholds(model, parts["val"], norm, groups, keep, cfg))
    cal, part = calibrate(parts["train"], parts["val"], norm, groups, cfg, ref)
    rule_fn, rule_thr = fit_rule(cfg, norm, groups, "night_flow", parts["val"])
    out.update(cal=cal, partners=part, rule_thr=rule_thr)

    def cnn(s, x, m):
        xw, yw, ends = scenario_windows(s, norm, cfg, stride, keep, x_override=x, mask_override=m)
        return predict_proba(model, xw), yw, ends

    vc, vr, vy = [], [], []
    for s in parts["val"]:
        x = norm.scenario(s); one = np.ones_like(x)
        p, y, ends = cnn(s, x, one)
        vc.append(p); vr.append(rule_fn(s, x, one)[0]); vy.append(y)
    out.update(val_cnn=np.stack(vc), val_rule=np.stack(vr), val_y=np.stack(vy), ends=ends)

    flags = {}

    def run_set(prefix, scens, conds):
        for name, level in conds:
            key = f"{prefix}{name}:{level}"
            raw, scr, rul, ys, fl = [], [], [], [], []
            for s in scens:
                x0 = norm.scenario(s)
                x, m = D.apply(x0, name, level, s.index, groups, cfg)
                p, y, _ = cnn(s, x, m)
                m2, f = screen(x, m, cal, ref, part)
                raw.append(p); scr.append(cnn(s, x, m2)[0]); rul.append(rule_fn(s, x, m)[0]); ys.append(y)
                faulty = np.where(np.abs(x - x0).max(0) > 1e-9)[0].tolist() if name in FAULTS else []
                fl.append(dict(scenario=s.index, leak=bool(s.has_leak), faulty=faulty, flags=f))
            out[key + "|raw"], out[key + "|scr"] = np.stack(raw), np.stack(scr)
            out[key + "|rule"], out[key + "|y"] = np.stack(rul), np.stack(ys)
            flags[key] = fl

    run_set("", parts["test"], D.conditions(cfg))
    small = load_scenarios(cfg, SMALL_DIR)
    run_set("small/", small, [("clean", 0), ("random_missing", 0.3)])
    out["test_onset"] = [s.onset if s.has_leak else -1 for s in parts["test"]]
    out["small_onset"] = [s.onset if s.has_leak else -1 for s in small]
    out["small_index"] = [s.index for s in small]
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, f"{regime}_split_{k}.npz"), **out)
    json.dump(flags, open(os.path.join(OUT, f"{regime}_split_{k}.json"), "w"))
    print(f"{regime} split {k}: done, thr {thr:.2f}", flush=True)


def run(workers):
    if os.name == "nt":  # keep Windows awake while this process lives
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    env = {**os.environ, "TORCH_THREADS": "2", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "PYTHONIOENCODING": "utf-8"}
    os.makedirs(OUT, exist_ok=True)

    def one(a):
        regime, k = a
        if os.path.exists(os.path.join(OUT, f"{regime}_split_{k}.npz")):
            return 0
        with open(os.path.join(OUT, f"{regime}_split_{k}.log"), "a") as log:
            code = subprocess.call([sys.executable, os.path.abspath(__file__), "job", regime, str(k)], cwd=ROOT, env=env,
                                   stdout=log, stderr=subprocess.STDOUT)
        print(f"{regime} split {k}: exit {code}", flush=True)
        return code

    with ThreadPoolExecutor(workers) as pool:
        codes = list(pool.map(one, [(r, k) for r in REGIMES for k in SPLITS]))
    print("ALL DONE" if not any(codes) else f"FAILED: {sum(c != 0 for c in codes)} jobs", flush=True)


# ---------------------------------------------------------------- analysis
def analyse():
    import pandas as pd
    from scipy import stats
    from train import choose_threshold

    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "r5_standard.yaml")))
    k_alarm, stride = cfg["evaluation"]["alarm_consecutive"], cfg["data"]["eval_stride"]
    step_h = cfg["generation"]["step_minutes"] / 60

    def metrics(p, y, onsets, ends, thr):
        per = [(p[i], ends, (o if o >= 0 else None), stride) for i, o in enumerate(onsets)]
        return {**window_metrics(p.ravel(), y.ravel(), thr), **event_metrics(per, thr, k_alarm, step_h)}

    rows, scr_rows, repro = [], [], []
    small_flow = small_leak_flow()
    for regime in REGIMES:
        r5 = pd.concat([pd.read_csv(os.path.join(ROOT, "results_r5", regime, f"split_{k}", "raw_results.csv")) for k in SPLITS])
        for k in SPLITS:
            z = np.load(os.path.join(OUT, f"{regime}_split_{k}.npz"))
            fl = json.load(open(os.path.join(OUT, f"{regime}_split_{k}.json")))
            ends, tc, tr = z["ends"], float(z["thr_clean"]), float(z["rule_thr"])
            mean_thr = choose_threshold((z["val_cnn"] + z["val_rule"]).ravel() / 2, z["val_y"].ravel())
            old = r5[(r5.seed == k) & (r5.modality == "both") & (r5.label_fraction == 1.0) & (r5.method == "supervised")
                     & (r5.degradation == "clean")].f1.iloc[0]
            for key in sorted({f.rsplit("|", 1)[0] for f in z.files if "|" in f}):
                p, ps, r, y = (z[f"{key}|{s}"].astype(float) for s in ("raw", "scr", "rule", "y"))
                onsets = z["small_onset"] if key.startswith("small/") else z["test_onset"]
                variants = dict(raw=(p, tc), screened=(ps, tc), rule=(r, tr),
                                raw_or_rule=(np.clip(0.5 * np.maximum(p / tc, r / tr), 0, 1), 0.5),
                                screened_or_rule=(np.clip(0.5 * np.maximum(ps / tc, r / tr), 0, 1), 0.5),
                                screened_and_rule=(np.clip(0.5 * np.minimum(ps / tc, r / tr), 0, 1), 0.5),
                                screened_mean_rule=((ps + r) / 2, mean_thr))
                for v, (sc, th) in variants.items():
                    row = dict(regime=regime, split=k, cond=key, variant=v, **metrics(sc, y, onsets, ends, th))
                    if v in ("raw", "screened"):  # alarm budget threshold, chosen on damaged validation data
                        b = metrics(sc, y, onsets, ends, float(z["thr_budget_damaged"]))
                        row.update(budget_recall=b["event_recall"], budget_delay=b["median_delay_h"], budget_fa=b["false_alarms_per_day"])
                    if key.startswith("small/") and v in ("raw", "screened", "rule", "screened_or_rule"):
                        idx = z["small_index"]
                        for band, lo, hi in (("under 2 l/s", 0, 2), ("2 to 5 l/s", 2, 5), ("over 5 l/s", 5, 1e9)):
                            sel = [i for i, (o, j) in enumerate(zip(onsets, idx)) if o >= 0 and lo <= small_flow[int(j)] < hi]
                            if sel:
                                mm = metrics(sc[sel], y[sel], onsets[sel], ends, th)
                                row[f"recall {band}"], row[f"n {band}"] = mm["event_recall"], len(sel)
                    rows.append(row)
                for f in fl.get(key, []):  # what the screen flagged
                    bad = set(f["faulty"]); got = {c for _, c, _ in f["flags"]}
                    scr_rows.append(dict(regime=regime, split=k, cond=key, leak=f["leak"], any_flag=bool(got),
                                         false_flags=len(got - bad), faulty=len(bad), caught=len(got & bad)))
            new = [r for r in rows if r["regime"] == regime and r["split"] == k and r["cond"] == "clean:0" and r["variant"] == "raw"][0]["f1"]
            repro.append(dict(regime=regime, split=k, r5_f1=round(float(old), 4), r6_f1=round(float(new), 4)))
    df, sf = pd.DataFrame(rows), pd.DataFrame(scr_rows)
    df.to_csv(os.path.join(OUT, "metrics.csv"), index=False); sf.to_csv(os.path.join(OUT, "screen_flags.csv"), index=False)
    out = dict(repro=repro)
    g = df.groupby(["regime", "cond", "variant"])
    cols = [c for c in df.columns if c not in ("regime", "split", "cond", "variant")]
    out["mean"] = {"|".join(key): {c: (None if pd.isna(v[c].mean()) else round(float(v[c].mean()), 3)) for c in cols} for key, v in g}

    def ci(a, b, regime, cond, col="f1"):
        x = df[(df.regime == regime) & (df.cond == cond)]
        d = x[x.variant == a].set_index("split")[col] - x[x.variant == b].set_index("split")[col]
        h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
        return [round(float(d.mean()), 3), round(float(d.mean() - h), 3), round(float(d.mean() + h), 3)]

    out["screened_minus_raw"] = {f"{r}|{c}": ci("screened", "raw", r, c) for r in REGIMES for c in sorted(df.cond.unique())}
    out["screened_or_rule_minus_raw"] = {f"{r}|{c}": ci("screened_or_rule", "raw", r, c) for r in REGIMES for c in sorted(df.cond.unique())}
    sg = sf.groupby(["cond", "leak"])
    out["screen"] = {f"{c}|{'leak' if l else 'no leak'}": dict(scenarios=int(len(v)), with_flag=round(float(v.any_flag.mean()), 3),
                     false_flag_rate=round(float((v.false_flags > 0).mean()), 3),
                     caught=round(float(v.caught.sum() / max(v.faulty.sum(), 1)), 3) if v.faulty.sum() else None)
                     for (c, l), v in sg}
    fl = np.array(list(small_flow.values()))
    out["small_leak_flow_ls"] = dict(n=len(fl), min=round(float(fl.min()), 2), median=round(float(np.median(fl)), 2), max=round(float(fl.max()), 2))
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print(json.dumps(out["repro"]))
    show = ["clean:0", "flatline:1", "flatline:3", "drift:2.0", "drift_inlet:2.0", "drift_node:2.0", "random_missing:0.5",
            "gaussian_noise:1.0", "modality_loss:flow", "small/clean:0", "small/random_missing:0.3"]
    for r in REGIMES:
        for c in show:
            print(r, c, {v: out["mean"].get(f"{r}|{c}|{v}", {}).get("f1") for v in ("raw", "screened", "rule", "screened_or_rule", "screened_mean_rule")})


def small_leak_flow():
    """Peak leak flow (l/s) of each small-leak scenario: orifice equation with WNTR's defaults at the leak node's final pressure."""
    out = {}
    for f in sorted(os.listdir(SMALL_DIR)):
        if f.endswith(".json") and f.startswith("scenario_"):
            meta = json.load(open(os.path.join(SMALL_DIR, f)))
            if meta["leak"] is None:
                continue
            z = np.load(os.path.join(SMALL_DIR, f.replace(".json", ".npz")))
            p = float(z["pressure"][-1, meta["nodes"].index(meta["leak"]["node"])])
            out[meta["index"]] = 1000 * 0.75 * meta["leak"]["area_m2"] * np.sqrt(2 * 9.81 * max(p, 0))
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "job":
        job(sys.argv[2], int(sys.argv[3]))
    elif cmd == "analyse":
        analyse()
    elif cmd == "selfcheck":
        _selfcheck(); print("selfcheck ok")
    else:
        _selfcheck()
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 8)
