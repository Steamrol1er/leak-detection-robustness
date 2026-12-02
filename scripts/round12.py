"""Round 12: four checks on limitations named in the paper.

  faults  new test-time sensor faults (spikes, coarse quantisation, one sensor's clock lagging) on the fused detectors
          (standard: retrained here with the round-5 seeds; robust: round 9, also behind the second screen;
          drift-and-frozen: round 11) and the two non-learned rules
  events  leak-free scenarios with fire-flow draws or a new permanent customer: do they raise alarms?
  scarce  the fused 5% arms retrained with only 5% of validation scenarios labelled, so early stopping and the alarm
          threshold see no more labels than a utility with 5% labels would have
  cost    parameter count and CPU time per window
Run: python scripts/round12.py gen [workers]     ->  data/scenarios_events_fire, data/scenarios_events_demand
     python scripts/round12.py train [workers]   ->  results_r12/models/both_split_<k>.pt (standard, 100% labels)
     python scripts/round12.py score [workers]   ->  results_r12/faults_split_<k>.csv, events_split_<k>.csv
     python scripts/round12.py scarce [workers]  ->  results_r12/scarce/<regime>_split_<k>.csv
     python scripts/round12.py cost              ->  results_r12/cost.json
     python scripts/round12.py analyse           ->  results_r12/summary.json
"""
import copy
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
import degradations as D  # noqa: E402
import round9 as R9  # noqa: E402

OUT = os.path.join(ROOT, "results_r12")
MODELS = os.path.join(OUT, "models")
SPLITS = range(5)
FAULTS = [("clean", 0), ("spikes", 0.01), ("spikes", 0.05), ("quantise", 0.1), ("quantise", 0.5),
          ("clock_lag", 2), ("clock_lag", 6)]
EVENTS = {
    "fire": dict(kind="fire", n=3, start_days=[7, 27], hours=[2, 6], flow_m3h=[100, 500]),
    "demand": dict(kind="demand", n=1, start_days=[7, 24], flow_m3h=[100, 500]),
}
EVENT_SEEDS = {"fire": 7071, "demand": 8081}
AFTER = {"fire": 24, "demand": 7 * 48}  # an alarm starting this many steps after the event begins counts as raised by it
MODEL_PATHS = {"standard": lambda k: os.path.join(MODELS, f"both_split_{k}.pt"),
               "robust": lambda k: os.path.join(ROOT, "results_r9", "models", f"both_split_{k}.pt"),
               "drift_frozen": lambda k: os.path.join(ROOT, "results_r11", "models", f"both_split_{k}.pt")}


def setup(k, regime="standard"):
    from data import Normaliser, channel_groups, load_scenarios, split_scenarios
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", f"r5_{regime}.yaml")))
    cfg["data"]["split_seed"] = 100 + k
    parts = split_scenarios(load_scenarios(cfg, os.path.join(ROOT, cfg["generation"]["out_dir"])), cfg)
    ref = int(cfg["data"]["baseline_days"] * 24 * 60 / cfg["generation"]["step_minutes"])
    return cfg, parts, Normaliser(parts["train"], ref), channel_groups(cfg), ref


# round 9's train step, pointed at the standard config and this folder (it looks these names up at call time)
R9.setup, R9.MODELS = setup, MODELS


def _selfcheck():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, (1344, 8))
    xs, m = D.spikes(x, 0.05, rng)
    share = (np.abs(xs - x) > 0).mean()
    assert 0.04 < share < 0.06 and np.abs(xs - x).max() <= 6 and m.all(), share
    xq = D.quantise(x, 0.5, rng)[0]
    assert np.allclose(xq / 0.5, np.round(xq / 0.5)) and np.abs(xq - x).max() <= 0.25 + 1e-9
    xl = D.clock_lag(x, 6, rng)[0]
    moved = [c for c in range(8) if not np.allclose(xl[:, c], x[:, c])]
    assert len(moved) == 1 and np.allclose(xl[12:, moved[0]], x[:-12, moved[0]])


# ---------------------------------------------------------------- jobs
def gen(workers):
    for name, ev in EVENTS.items():
        cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "default.yaml")))
        cfg["seed"] = EVENT_SEEDS[name]
        g = cfg["generation"]
        g.update(n_scenarios=60, leak_probability=0.0, out_dir=f"data/scenarios_events_{name}", workers=workers, event=ev)
        path = os.path.join(ROOT, "configs", f"events_{name}.yaml")
        yaml.safe_dump(cfg, open(path, "w"))
        subprocess.check_call([sys.executable, os.path.join(ROOT, "src", "generate_scenarios.py"), "--config", path], cwd=ROOT)


def scarce_job(regime, k):
    import csv
    import torch
    from data import build_set, labelled_subset
    from run_experiment import evaluate, keep_for
    from train import choose_threshold, predict_proba, pretrain_contrastive, train_detector

    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", 2)))
    cfg, parts, norm, groups, _ = setup(k, regime)
    keep, log = keep_for("both", groups), (lambda msg: print(msg, flush=True))
    val = labelled_subset(parts["val"], 0.05, k)  # the validation scenarios that keep their labels
    log(f"{regime} split {k}: {len(val)} labelled validation scenarios ({sum(s.has_leak for s in val)} with a leak)")
    x_va, y_va = build_set(val, norm, cfg, cfg["data"]["eval_stride"], keep)
    x_un, _ = build_set(parts["train"], norm, cfg, cfg["data"]["train_stride"], keep)
    pre = pretrain_contrastive(x_un, cfg, k, groups, log)
    x_tr, y_tr = build_set(labelled_subset(parts["train"], 0.05, k), norm, cfg, cfg["data"]["train_stride"], keep)
    rows = []
    for method in ("supervised", "contrastive"):
        model = train_detector(x_tr, y_tr, x_va, y_va, cfg, k, copy.deepcopy(pre) if method == "contrastive" else None,
                               groups, log)
        thr = choose_threshold(predict_proba(model, x_va), y_va)
        rows += [dict(split=k, regime=regime, method=method, threshold=thr, **r)
                 for r in evaluate(model, parts["test"], norm, groups, keep, thr, cfg)]
        log(f"  {method}: threshold {thr:.2f}")
    os.makedirs(os.path.join(OUT, "scarce"), exist_ok=True)
    with open(os.path.join(OUT, "scarce", f"{regime}_split_{k}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def scorer(k):
    """Split k's saved detectors (with the second screen) and both rules. Returns scores(s, x, m) ->
    ({scorer: (window scores, threshold)}, window labels, window ends, second-screen flags), plus the split setup.
    Windows come from data.scenario_windows looked up at call time, so round 13 can patch it."""
    import torch
    import data
    from rule_baseline import fit_rule
    from train import predict_proba

    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", 2)))
    cfg, parts, norm, groups, ref = setup(k)
    stride = cfg["data"]["eval_stride"]
    nets = {n: torch.load(p(k), weights_only=False) for n, p in MODEL_PATHS.items()}
    cal2 = R9.calibrate2(parts["val"], norm, groups, cfg, ref)
    rules = {r: fit_rule(cfg, norm, groups, r, parts["val"]) for r in ("night_flow", "six_hour")}

    def scores(s, x, m):
        m2, flags = R9.screen2(x, m, cal2, ref)
        out = {}
        for n, net in nets.items():
            for v, mm in (("raw", m), ("v2", m2)) if n == "robust" else (("raw", m),):
                xw, y, ends = data.scenario_windows(s, norm, cfg, stride, net["keep"], x_override=x, mask_override=mm)
                out[n if v == "raw" else "robust_v2"] = (predict_proba(net["model"], xw), net["thr"])
        for r, (fn, thr) in rules.items():
            out[r] = (fn(s, x, m)[0], thr)
        return out, y, ends, flags

    return scores, cfg, parts, norm, groups


def score_job(k):
    import pandas as pd
    from data import load_scenarios
    from metrics import alarms, event_metrics, window_metrics

    scores, cfg, parts, norm, groups = scorer(k)
    stride, k_alarm, step_h = cfg["data"]["eval_stride"], cfg["evaluation"]["alarm_consecutive"], cfg["generation"]["step_minutes"] / 60

    rows = []
    for name, level in FAULTS:
        per, ys = {}, []
        for s in parts["test"]:
            sc, y, ends, _ = scores(s, *D.apply(norm.scenario(s), name, level, s.index, groups, cfg))
            ys.append(y)
            for n, (p, thr) in sc.items():
                per.setdefault(n, []).append((p, ends, s.onset, stride, thr))
        for n, lst in per.items():
            thr = lst[0][4]
            rows.append(dict(split=k, cond=f"{name}:{level}", scorer=n,
                             **window_metrics(np.concatenate([p for p, *_ in lst]), np.concatenate(ys), thr),
                             **event_metrics([e[:4] for e in lst], thr, k_alarm, step_h)))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"faults_split_{k}.csv"), index=False)

    rows = []
    sets = {n: load_scenarios(cfg, os.path.join(ROOT, f"data/scenarios_events_{n}")) for n in EVENTS}
    sets["none"] = [s for s in parts["test"] if not s.has_leak]  # ordinary leak-free test scenarios, for comparison
    for kind, scen in sets.items():
        for s in scen:
            x = norm.scenario(s)
            sc, _, ends, flags = scores(s, x, np.ones_like(x))
            evs = s.meta.get("event") or []
            for n, (p, thr) in sc.items():
                a = alarms(p, thr, k_alarm)
                rise = ends[a & ~np.r_[False, a[:-1]]]
                fa = event_metrics([(p, ends, None, stride)], thr, k_alarm, step_h)["false_alarms_per_day"]
                rows.append(dict(split=k, kind=kind, scenario=s.index, scorer=n, false_alarms_per_day=fa,
                                 screen_flags=len(flags), n_events=len(evs),
                                 events_alarmed=sum(bool(((rise >= e["start_step"]) & (rise < e["start_step"] + AFTER[kind])).any())
                                                    for e in evs)))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"events_split_{k}.csv"), index=False)
    print(f"split {k}: scored", flush=True)


def fan_out(cmd, todo, done, workers):
    env = {**os.environ, "TORCH_THREADS": "2", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "PYTHONIOENCODING": "utf-8"}
    os.makedirs(MODELS, exist_ok=True)

    def one(args):
        if os.path.exists(done(*args)):
            return 0
        tag = "_".join(map(str, args))
        with open(os.path.join(OUT, f"{cmd}_{tag}.log"), "a") as log:
            code = subprocess.call([sys.executable, os.path.abspath(__file__), cmd + "_job", *map(str, args)], cwd=ROOT,
                                   env=env, stdout=log, stderr=subprocess.STDOUT)
        print(f"{cmd} {tag}: exit {code}", flush=True)
        return code

    with ThreadPoolExecutor(workers) as pool:
        codes = list(pool.map(one, todo))
    print("ALL DONE" if not any(codes) else f"FAILED: {sum(c != 0 for c in codes)} jobs", flush=True)


# ---------------------------------------------------------------- cost
def cost():
    import re
    import torch
    from data import scenario_windows
    from train import predict_proba

    torch.set_num_threads(1)
    cfg, parts, norm, groups, _ = setup(0)
    net = torch.load(MODEL_PATHS["robust"](0), weights_only=False)
    model = net["model"].eval()
    xw = scenario_windows(parts["test"][0], norm, cfg, 1, net["keep"])[0]  # every 30-min step of one 28-day scenario
    predict_proba(model, xw[:64])  # warm-up
    t = time.perf_counter(); predict_proba(model, xw); batch = (time.perf_counter() - t) / len(xw)
    t = time.perf_counter()
    for i in range(200):
        predict_proba(model, xw[i:i + 1])
    single = (time.perf_counter() - t) / 200
    secs = []  # fine-tuning times of the fused supervised all-label models in round 5 (2 threads each)
    for k in SPLITS:
        for regime in ("standard", "robust"):
            log = open(os.path.join(ROOT, "results_r5", regime, f"split_{k}", "log.txt"), encoding="utf-8").read()
            m = re.search(r"\| both \| labels 100% [^\n]*\| supervised\]\n(?:.*\n)*?\s+threshold [^\n]*done in (\d+)s", log)
            secs.append(int(m.group(1)))
    out = dict(parameters=int(sum(p.numel() for p in model.parameters())),
               ms_per_window_batched=round(1000 * batch, 4), ms_per_window_single=round(1000 * single, 3),
               windows_per_day_in_service=48, train_seconds_fused_supervised=dict(median=float(np.median(secs)),
                                                                                  min=min(secs), max=max(secs)),
               cpu="AMD Ryzen AI 7 350, 1 thread for inference, 2 threads per training job")
    json.dump(out, open(os.path.join(OUT, "cost.json"), "w"), indent=1)
    print(out)


# ---------------------------------------------------------------- analyse
ORIG = ("gaussian_noise", "random_missing", "block_gaps", "drift", "modality_loss")


def analyse():
    import glob
    import pandas as pd
    from corrected_intervals import both

    out = {}
    fa = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(OUT, "faults_split_*.csv"))])
    # the retrained standard models must reproduce round 5's clean scores
    r5 = [pd.read_csv(os.path.join(ROOT, "results_r5", "standard", f"split_{k}", "raw_results.csv")) for k in SPLITS]
    r5 = [float(r[(r.modality == "both") & (r.label_fraction == 1.0) & (r.method == "supervised") & (r.degradation == "clean")].f1.iloc[0])
          for r in r5]
    mine = fa[(fa.cond == "clean:0") & (fa.scorer == "standard")].sort_values("split").f1.tolist()
    out["repro_standard_clean_f1_max_diff"] = float(np.abs(np.array(mine) - r5).max())
    print("standard models vs round 5, max clean F1 difference:", out["repro_standard_clean_f1_max_diff"])
    out["faults"] = {f"{c}|{n}": {m: round(float(g[m].mean()), 3) for m in ("f1", "auprc", "event_recall", "false_alarms_per_day")}
                     for (c, n), g in fa.groupby(["cond", "scorer"])}
    piv = fa.pivot_table(index=["cond", "split"], columns="scorer", values="f1")
    out["faults_diff"] = {f"{c}|{a}-{b}": both(piv.loc[c][a] - piv.loc[c][b])["corrected"]
                          for c in piv.index.get_level_values(0).unique()
                          for a, b in (("robust", "standard"), ("robust_v2", "robust"), ("drift_frozen", "robust"),
                                       ("robust", "night_flow"))}
    ev = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(OUT, "events_split_*.csv"))])
    out["events"] = {}
    for (kind, n), g in ev.groupby(["kind", "scorer"]):
        per_split = g.groupby("split").false_alarms_per_day.mean()
        out["events"][f"{kind}|{n}"] = dict(false_alarms_per_day=round(float(per_split.mean()), 3),
                                            scenarios_with_alarm=round(float((g.false_alarms_per_day > 0).mean()), 3),
                                            events_alarmed=None if g.n_events.sum() == 0 else
                                            round(float(g.events_alarmed.sum() / g.n_events.sum()), 3),
                                            screen_flagged=round(float((g.screen_flags > 0).mean()), 3))
    sp = ev.pivot_table(index=["kind", "split"], columns="scorer", values="false_alarms_per_day")
    out["events_diff"] = {f"{kind}-none|{n}": both(sp.loc[kind][n] - sp.loc["none"][n])["corrected"]
                          for kind in EVENTS for n in sp.columns}

    # scarce-label arms against the round-5 models (fully labelled validation)
    new = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(OUT, "scarce", "*.csv"))])
    old = []
    for regime in ("standard", "robust"):
        for k in SPLITS:
            r = pd.read_csv(os.path.join(ROOT, "results_r5", regime, f"split_{k}", "raw_results.csv"))
            r = r[(r.modality == "both") & (r.label_fraction == 0.05) & r.method.isin(["supervised", "contrastive"])]
            old.append(r.assign(split=k, regime=regime))
    old = pd.concat(old)

    def summary(df):
        df = df.assign(level=df.level.astype(str))
        clean = df[df.degradation == "clean"].set_index(["regime", "method", "split"]).f1
        dmg = df[df.degradation.isin(ORIG)].groupby(["regime", "method", "split"]).f1.mean()
        thr = df.groupby(["regime", "method", "split"]).threshold.first()
        return pd.DataFrame(dict(clean=clean, damaged=dmg, loss=clean - dmg, threshold=thr))

    s_new, s_old = summary(new), summary(old)
    assert len(s_new) == len(s_old) == 20, (len(s_new), len(s_old))
    out["scarce"] = {}
    for regime in ("standard", "robust"):
        for method in ("supervised", "contrastive"):
            a, b = s_new.loc[(regime, method)], s_old.loc[(regime, method)]
            out["scarce"][f"{regime}|{method}"] = dict(
                new={c: round(float(a[c].mean()), 3) for c in a}, old={c: round(float(b[c].mean()), 3) for c in b},
                damaged_change=both(a.damaged - b.damaged)["corrected"], clean_change=both(a.clean - b.clean)["corrected"])
        for tag, s in (("new", s_new), ("old", s_old)):
            con, sup = s.loc[(regime, "contrastive")], s.loc[(regime, "supervised")]
            out["scarce"][f"{regime}|ssl_{tag}"] = dict(damaged_gain=both(con.damaged - sup.damaged)["corrected"],
                                                        loss_reduction=both(sup.loss - con.loss)["corrected"])
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=float)

    for c in [f"{n}:{lv}" for n, lv in FAULTS]:
        print(c, {n: out["faults"][f"{c}|{n}"]["f1"] for n in ("standard", "robust", "robust_v2", "drift_frozen", "night_flow")})
    for key, v in out["events"].items():
        print("events", key, v)
    for key, v in out["scarce"].items():
        print("scarce", key, v)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    cmd, rest = sys.argv[1], sys.argv[2:]
    workers = int(rest[0]) if rest and not cmd.endswith("_job") else 6
    if cmd == "selfcheck":
        _selfcheck(); R9._selfcheck(); print("selfcheck ok")
    elif cmd == "gen":
        gen(workers)
    elif cmd == "train_job":
        R9.train_job("both", int(rest[0]))
    elif cmd == "train":
        fan_out("train", [(k,) for k in SPLITS], lambda k: MODEL_PATHS["standard"](k), workers)
    elif cmd == "score_job":
        score_job(int(rest[0]))
    elif cmd == "score":
        _selfcheck(); R9._selfcheck()
        fan_out("score", [(k,) for k in SPLITS], lambda k: os.path.join(OUT, f"events_split_{k}.csv"), workers)
    elif cmd == "scarce_job":
        scarce_job(rest[0], int(rest[1]))
    elif cmd == "scarce":
        fan_out("scarce", [(r, k) for k in SPLITS for r in ("standard", "robust")],
                lambda r, k: os.path.join(OUT, "scarce", f"{r}_split_{k}.csv"), workers)
    elif cmd == "cost":
        cost()
    elif cmd == "analyse":
        analyse()
