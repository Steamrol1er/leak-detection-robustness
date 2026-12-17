"""Round 25: the same detectors on an outside benchmark, BattLeDIM (L-Town; Vrachimis et al., Zenodo 10.5281/zenodo.4017659, CC BY 4.0).

BattLeDIM is simulated as well, so this is not field data. It was built by other authors, on a larger network (782 junctions), with
metered demand that has a yearly season, 33 leaks that overlap, and slow leaks that grow for months. 2018 is used for training and
validation and 2019 for testing, as in the competition. Put the Zenodo CSV files and L-TOWN.inp in data/battledim_raw.

How the two-year record becomes the scenarios that the existing code reads. Every choice was made on the 2018 year only.
  Step        30 minutes (means of the six 5-minute readings), as in the Hanoi runs.
  Sensors     the 33 pressure sensors, and two flows from a water balance: "zone inflow" = p227 + p235 - PUMP_1 (what enters the two
              lower zones) and "tank outflow" = PUMP_1 minus the water stored in tank T1 during the step (what the upper zone takes).
              The night rules and CUSUM read the zone inflow, as they read the inlet meter on Hanoi. On 2018, its week-to-week change at
              night followed the change in total leak flow more closely (r = 0.98) than the raw inflow p227 + p235 did (r = 0.76).
  Segments    28 days starting at midnight, one start per day. A segment is dropped if any leak starts or is repaired in its first
              7 days, so the first week is a fixed reference, as on Hanoi. Leaks already running in that week are part of the reference.
  Label       a window is positive if a leak that started inside the segment is running at the window's last step (leak flow above
              zero in the published leak file, which is rounded to 0.01 m3/h). Old leaks that keep growing are not positives.
  Split       validation = segments inside 1 March to 31 May 2018, the only three-month block of 2018 that holds leak-free
              segments, a slow leak and an abrupt one; training = segments inside the rest of 2018; test = all of 2019.
  Everything else (windows, network, training, damage, thresholds, trees, rules, CUSUM, scoring) is the code of rounds 19 to 24. The
  network has 70 input channels here in place of 16. Nothing is tuned on L-Town beyond what that code already tunes on validation data.

Fixed before the 2019 readings and leak flows were opened. (The 2019 leak schedule in dataset_configuration.yaml had been read.)
  Methods: standard, robust, robust_weekday (five training seeds each, mean reported), boosted, boosted_damaged, night_flow,
  weekday_night, weekday_cusum, weekday_cusum_tuned. No contrastive arm.
  Main outcomes on 2019, the three comparisons of the paper that involve these methods, each on clean F1 and on F1 averaged over the
  15 original damage conditions:  robust - standard,  robust - weekday_night,  robust - boosted_damaged.
  Secondary: every method by kind of damage and for the physical faults of round 22; robust_weekday against the trees and the rule;
  leaks followed by an alarm, delay and false alarms; leaks found by type (abrupt or incipient).
  Uncertainty: 2019 is one year with 19 new leaks, so there is no independent replication. Intervals come from resampling thirteen
  28-day blocks of segment start dates (2,000 draws); segments overlap across blocks, so these intervals are too narrow and are a rough
  guide only. The result is reported whatever it shows.

Run: python scripts/round25.py smoke          2018 only: validation segments stand in for the test set, 2 epochs (checks the code)
     python scripts/round25.py run <seed>     ->  results_r25/seed_<seed>.csv, segs_seed_<seed>.csv
     python scripts/round25.py analyse        ->  results_r25/summary.json
"""
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
import round19 as R19  # noqa: E402
import round22 as R22  # noqa: E402
import round24 as R24  # noqa: E402
from data import Scenario  # noqa: E402

RAW, OUT = os.path.join(ROOT, "data", "battledim_raw"), os.path.join(ROOT, "results_r25")
DAY, DAYS, REF, SEEDS = 48, 28, 7, range(5)
VAL = ("2018-03-01", "2018-06-01")
TANK_AREA = np.pi * 16 ** 2 / 4  # m2; tank T1 has a diameter of 16 m in L-TOWN.inp
NETS = ("standard", "robust", "robust_weekday")
KINDS = ["gaussian_noise", "random_missing", "block_gaps", "drift", "modality_loss"]


def read(year, name):
    return pd.read_csv(os.path.join(RAW, f"{year}_{name}.csv"), sep=";", decimal=",", index_col=0, parse_dates=True)


class Seg(Scenario):
    """One 28-day segment, with the attributes the Hanoi code expects of a scenario."""

    def __init__(self, index, start, pressure, flow, labels, leak, peak):
        self.index, self.pressure, self.flow, self.labels = index, pressure, flow, labels.astype(np.float32)
        self.has_leak = bool(labels.any())
        self.onset = int(labels.argmax()) if self.has_leak else None
        self.meta = {"index": index, "start": start, "leak": leak, "peak_m3h": peak}


def segments(year, start=None, stop=None):
    p = read(year, "SCADA_Pressures").resample("30min").mean()
    f = read(year, "SCADA_Flows").resample("30min").mean()
    level = read(year, "SCADA_Levels").T1.resample("30min").first()
    leak = read(year, "Leakages").resample("30min").mean()
    assert len(p) == len(f) == len(level) == len(leak) == 365 * DAY and not p.isna().any(axis=None) and not f.isna().any(axis=None)
    stored = (level.shift(-1) - level).fillna(0) * TANK_AREA / 0.5  # m3/h going into the tank during the step
    flow = np.c_[f.p227 + f.p235 - f.PUMP_1, f.PUMP_1 - stored]
    on, lo = leak.to_numpy() > 0, 0 if start is None else p.index.get_loc(pd.Timestamp(start))
    hi, out = len(p) if stop is None else p.index.get_loc(pd.Timestamp(stop)), []
    for a in range(lo, hi - DAYS * DAY + 1, DAY):
        w = on[a:a + DAYS * DAY]
        first = w[:REF * DAY]
        if (first.any(0) != first.all(0)).any():  # a leak starts or is repaired in the reference week
            continue
        new = ~first[0] & w.any(0)
        labels = w[:, new].any(1)
        name = leak.columns[new][w[:, new].argmax(0).argmin()] if new.any() else None  # the first new leak
        peak = float(leak[name].iloc[a:a + DAYS * DAY].max()) if name else 0.0
        assert not labels[:REF * DAY].any()
        out.append(Seg((p.index[a] - pd.Timestamp("2018-01-01")).days, str(p.index[a].date()), p.to_numpy()[a:a + DAYS * DAY],
                       flow[a:a + DAYS * DAY], labels, name, peak))
    return out


def config(regime, seed):
    c = yaml.safe_load(open(os.path.join(ROOT, "configs", f"{regime}.yaml")))
    c["seed"] = 250000 + seed
    c["evaluation"]["fill_variants"] = []
    c["sensors"] = {"pressure_nodes": list(range(33)), "flow_links": ["zone inflow", "tank outflow"]}
    return c


def worker(seed, smoke=False):
    """Round 22's worker with the splits taken from L-Town; smoke never opens 2019."""
    import torch
    from sklearn.ensemble import HistGradientBoostingClassifier
    import degradations as D
    import rule_baseline as RB
    import run_experiment as R
    from data import Normaliser, channel_groups, scenario_windows
    from metrics import event_metrics, window_metrics
    from train import choose_threshold, corrupt, modality_dropout, predict_proba, train_detector
    torch.set_num_threads(3)
    tag = f"{'smoke' if smoke else 'seed'}_{seed}"
    os.makedirs(os.path.join(OUT, "models"), exist_ok=True)
    cfg, rob = config("r5_standard", seed), config("r5_robust", seed)
    val = segments(2018, *VAL)
    parts = {"train": segments(2018, None, VAL[0]) + segments(2018, VAL[1], None), "val": val,
             "test": val[::7] if smoke else segments(2019)}
    if smoke:
        parts["train"] = parts["train"][::10]
        cfg["training"]["epochs"] = rob["training"]["epochs"] = 2
    print({k: (len(v), sum(s.has_leak for s in v), round(float(np.mean([s.labels.mean() for s in v])), 3)) for k, v in parts.items()},
          "= segments, with a new leak, share of positive steps", flush=True)
    norm, groups = Normaliser(parts["train"], int(cfg["data"]["baseline_days"] * DAY)), channel_groups(cfg)
    keep, stride, ka = R.keep_for("both", groups), cfg["data"]["eval_stride"], cfg["evaluation"]["alarm_consecutive"]
    ts = cfg["data"]["train_stride"]

    def windows(s, xm=None, residual=False, step=stride):
        x, m = xm if xm else (norm.scenario(s), np.ones((len(s.labels), len(keep)), np.float32))
        return scenario_windows(s, norm, cfg, step, keep, x_override=x - R19.week(s, norm) if residual else x, mask_override=m)

    def stack(group, residual, step):
        got = [windows(s, None, residual, step) for s in group]
        return np.concatenate([g[0] for g in got]), np.concatenate([g[1] for g in got])

    raw_tr, raw_va = stack(parts["train"], False, ts), stack(parts["val"], False, stride)
    res_tr, res_va = stack(parts["train"], True, ts), stack(parts["val"], True, stride)
    methods = {}  # name -> (score of one segment's damaged signals, threshold)

    def net(name, c, tr, va, residual):
        t0, path = time.time(), os.path.join(OUT, "models", f"{tag}_{name}.pt")
        if os.path.exists(path):
            z = torch.load(path, weights_only=False)
            model, thr = z["model"], z["thr"]
        else:
            model = train_detector(*tr, *va, c, seed, None, groups)
            thr = choose_threshold(predict_proba(model, va[0]), va[1])
            torch.save(dict(model=model, thr=thr, keep=keep), path)
        methods[name] = (lambda s, xm: predict_proba(model, windows(s, xm, residual)[0]), thr)
        print(f"{name}: {time.time() - t0:.0f}s", flush=True)

    net("standard", cfg, raw_tr, raw_va, False)
    net("robust", rob, raw_tr, raw_va, False)
    net("robust_weekday", rob, res_tr, res_va, True)

    gen, rng, X = torch.Generator().manual_seed(seed + 7), np.random.default_rng(seed), torch.from_numpy(res_tr[0])
    damaged = np.concatenate([R19.features(modality_dropout(corrupt(X, rob, gen), groups, rob["variants"]["modality_dropout_p"],
                                                            rng).numpy()) for _ in range(3)])
    fva = R19.features(res_va[0])
    for name, f, y in (("boosted", R19.features(res_tr[0]), res_tr[1]), ("boosted_damaged", damaged, np.tile(res_tr[1], 3))):
        est = HistGradientBoostingClassifier(class_weight="balanced", early_stopping=False, random_state=seed).fit(f, y)
        methods[name] = (lambda s, xm, est=est: est.predict_proba(R19.features(windows(s, xm, True)[0]))[:, 1],
                         choose_threshold(est.predict_proba(fva)[:, 1], res_va[1]))
    for rule in ("night_flow", "weekday_night", "weekday_cusum"):
        fn, thr = RB.fit_rule(cfg, norm, groups, rule, parts["val"])
        methods[rule] = (lambda s, xm, fn=fn: fn(s, *xm)[0], thr)

    def val_f1(fn, thr):  # as in round 24
        got = [fn(s, norm.scenario(s), np.ones_like(norm.scenario(s)))[:2] for s in parts["val"]]
        return window_metrics(np.concatenate([g[0] for g in got]), np.concatenate([g[1] for g in got]), thr)["f1"]

    fits = {k: RB.fit_rule(cfg, norm, groups, "weekday_cusum", parts["val"], k) for k in R24.K_GRID}
    best = max(R24.K_GRID, key=lambda k: val_f1(*fits[k]))
    methods["weekday_cusum_tuned"] = (lambda s, xm, fn=fits[best][0]: fn(s, *xm)[0], fits[best][1])

    rows, segs = [], []
    info = [windows(s)[1:] for s in parts["test"]]
    y = np.concatenate([g[0] for g in info])
    for name, level in list(D.conditions(cfg)) + R22.PHYS:
        dam = [R19.physical(s, norm, name, level, groups) if (name, level) in R22.PHYS else
               D.apply(norm.scenario(s), name, level, s.index, groups, cfg) for s in parts["test"]]
        for m, (score, thr) in methods.items():
            cases = [(score(s, xm), g[1], s.onset, stride) for s, xm, g in zip(parts["test"], dam, info)]
            rows.append(dict(method=m, degradation=name, level=level, **window_metrics(np.concatenate([c[0] for c in cases]), y, thr),
                             **event_metrics(cases, thr, ka, 0.5)))
            for s, c, g in zip(parts["test"], cases, info):
                pred, e = c[0] >= thr, event_metrics([c], thr, ka, 0.5) if name == "clean" else {}
                segs.append(dict(method=m, degradation=name, level=level, segment=s.index, tp=int((pred & (g[0] == 1)).sum()),
                                 fp=int((pred & (g[0] == 0)).sum()), fn=int((~pred & (g[0] == 1)).sum()), leak=s.meta["leak"],
                                 peak_m3h=s.meta["peak_m3h"], hit=e.get("event_recall"), delay_h=e.get("median_delay_h")))
    pd.DataFrame(segs).assign(seed=seed).to_csv(os.path.join(OUT, f"segs_{tag}.csv"), index=False)
    path = os.path.join(OUT, f"{tag}.csv")
    pd.DataFrame(rows).assign(seed=seed, cusum_k=best).to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)
    d = pd.DataFrame(rows)
    print(d[d.degradation == "clean"][["method", "precision", "recall", "f1", "event_recall", "median_delay_h",
                                       "false_alarms_per_day"]].round(3).to_string(index=False), flush=True)


def f1(t):
    return 2 * t.tp / np.maximum(2 * t.tp + t.fp + t.fn, 1)


def analyse():
    d = pd.concat([pd.read_csv(os.path.join(OUT, f"seed_{k}.csv")) for k in SEEDS], ignore_index=True)
    g = pd.concat([pd.read_csv(os.path.join(OUT, f"segs_seed_{k}.csv")) for k in SEEDS], ignore_index=True)
    for t in (d, g):
        t["cond"] = t.degradation + ":" + t.level.astype(str).str.replace(r"\.0$", "", regex=True)
    u = d.pivot(index=["method", "seed"], columns="cond", values="f1")
    base = [c for c in u.columns if c.split(":")[0] in KINDS]
    assert len(base) == 15 and u.notna().all(axis=None)
    rules = [m for m in u.index.unique("method") if m.startswith(("night", "weekday"))]
    assert (u.loc[rules].groupby("method").std().fillna(0) < 1e-12).all(axis=None), "rules must not depend on the training seed"
    groups = {"clean": ["clean:0"], "damaged_15": base, "no_flow_loss": [c for c in base if c != "modality_loss:flow"],
              **{k: [c for c in base if c.startswith(k + ":")] for k in KINDS}, **{c: [c] for c in u.columns if c not in base}}
    out = {"mean_f1": {n: u[c].mean(axis=1).groupby("method").mean().round(4).to_dict() for n, c in groups.items()},
           "seed_range_f1": {n: {m: [round(float(v.min()), 4), round(float(v.max()), 4)] for m, v in u[c].mean(axis=1).groupby("method")
                                 if m in NETS} for n, c in (("clean", ["clean:0"]), ("damaged_15", base))},
           "clean_events": d[d.degradation == "clean"].groupby("method")[["precision", "recall", "event_recall", "median_delay_h",
                                                                         "false_alarms_per_day"]].mean().round(4).T.to_dict(),
           "events_2pct_flow_offset": d[d.cond == "offset_flow:2"].groupby("method")[["event_recall", "median_delay_h",
                                                                                      "false_alarms_per_day"]].mean().round(4).T.to_dict(),
           "cusum_k": float(d.cusum_k.iloc[0])}

    # rough intervals: resample thirteen 28-day blocks of segment start dates; a network's F1 is its mean over the five seeds
    c = g.groupby(["method", "seed", "cond", "segment"])[["tp", "fp", "fn"]].sum().unstack("segment").fillna(0)
    seg_ids = np.array(sorted(g.segment.unique()))
    block, rng = (seg_ids - seg_ids.min()) // DAYS, np.random.default_rng(25)
    parts = {k: np.stack([c[k][s].to_numpy() for s in seg_ids], 1) for k in ("tp", "fp", "fn")}  # rows of c x segments

    def score(weight):
        t = pd.DataFrame({k: v @ weight for k, v in parts.items()}, index=c.index)
        return f1(t).unstack("cond").groupby("method").mean()  # method x cond

    point = score(np.ones(len(seg_ids)))
    draws = []
    for _ in range(2000):
        pick = rng.integers(0, block.max() + 1, block.max() + 1)
        draws.append(score(np.array([(pick == b).sum() for b in block], float)))
    pairs = [("robust", "standard"), ("robust", "weekday_night"), ("robust", "boosted_damaged"), ("robust_weekday", "boosted_damaged"),
             ("robust_weekday", "weekday_night"), ("boosted_damaged", "weekday_night"), ("weekday_cusum_tuned", "weekday_night")]
    out["differences"] = {n: {f"{a} minus {b}": [round(float(point.loc[a, cs].mean() - point.loc[b, cs].mean()), 4),
                                                 *np.percentile([x.loc[a, cs].mean() - x.loc[b, cs].mean() for x in draws],
                                                                [2.5, 97.5]).round(4).tolist()] for a, b in pairs}
                          for n, cs in (("clean", ["clean:0"]), ("damaged_15", base))}
    assert np.allclose(point["clean:0"].sort_index(), u["clean:0"].groupby("method").mean().sort_index(), atol=1e-9)

    kind = {m[0]: m[1] for m in re.findall(r"- (p\d+),[^,]+,[^,]+,[^,]+, (\w+),",
                                           open(os.path.join(RAW, "dataset_configuration.yaml"), encoding="utf-8").read())}
    lk = g[(g.cond == "clean:0") & g.leak.notna()].assign(type=lambda t: t.leak.map(kind))
    out["test_set"] = {"segments": int(len(seg_ids)), "with_new_leak": int(lk.segment.nunique()), "distinct_leaks": int(lk.leak.nunique()),
                       "positive_window_share": round(float((c["tp"].iloc[0] + c["fn"].iloc[0]).sum() / (len(seg_ids) * ((DAYS * DAY - 48) // 2 + 1))), 3)}
    out["leaks_by_type"] = {t: {m: [round(float(e.hit.mean()), 3), round(float(e.delay_h.median()), 1)] for m, e in x.groupby("method")}
                            for t, x in lk.groupby("type")}
    per = lk.groupby(["leak", "type", "method"]).hit.mean().unstack("method").round(2)
    per.to_csv(os.path.join(OUT, "leaks_2019.csv"))
    out["distinct_leaks_found_in_most_segments"] = (per > 0.5).sum().to_dict()
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "analyse":
        analyse()
    else:
        worker(int(sys.argv[2]) if len(sys.argv) > 2 else 0, smoke=sys.argv[1] == "smoke")
