"""Round 27: a fairer version of the main comparison, on ten new scenario sets.

Rounds 22 to 24 compared a network, boosted trees, a weekday night rule and a CUSUM chart under sensor damage. A review of that
comparison found four faults in it. This round removes them and changes nothing else (same network file, generator, leaks, sensors,
windows, damage conditions and seeds per scenario and condition).

  1 The reference was never damaged. Every method measured readings against the scenario's first days, taken from the undamaged
    signal, so under "50% missing" or heavy noise the reference was still complete and exact. Here the reference is the first week
    of the same damaged record: each reading minus the reading at the same weekday and time in the first week, and the result counts
    as missing when either of the two readings is missing. The night hours of the rule also come from that damaged first week.
    Damaged training damages the window and its reference independently, with the settings of r5_robust.yaml.
  2 Reference-week windows were scored. For weekday residuals they are zero by construction, so they were free correct negatives.
    Here windows that end in the first 7 days are left out of training, validation and testing.
  3 The network used a 3-day reference and the trees and rules a 7-day one. Here every method uses the same weekday reference,
    so the network of this round is the one the paper called "weekday reference".
  4 Only CUSUM had a setting chosen on validation data. Here every method gets four settings, the first being the one used so
    far, and the one with the best window AUPRC on clean validation data is used:
      network   learning rate 0.001 or 0.0003, with 32/64/64 or 64/128/128 filters (damaged training)
      trees     library defaults; 300 trees; 15 leaves; 300 trees at learning rate 0.05 (damaged training)
      rule      quietest 4, 2, 6 or 8 hours of the night
      CUSUM     allowance k = 0.5, 0.1, 0.25 or 1.0
    The trees still see three fixed damaged copies of each window and the network fresh damage in every epoch.

Scores. The main score is window AUPRC, which needs no threshold. Window F1 at the threshold that maximises F1 on clean
validation data is kept for comparison with the earlier rounds. For operation, each method's threshold is also set so that it
raises 4, or 12, false alarms a year on clean validation data, and the test then reports the share of leaks with an alarm within
72 hours of onset, the median delay, and the false alarms a year actually raised.

Fixed before the new scenarios were simulated (this file was committed and pushed first).
  Data: ten new sets of 300 scenarios, sets 11 to 20, simulation and training seeds 270011 to 270020, split 60/20/20 by scenario.
  Primary outcomes, regular demand: differences in AUPRC averaged over the 15 original damage conditions between the tuned,
  damaged-trained methods:   1 network - rule    2 network - trees    3 trees - rule.   Ordinary t intervals over the ten sets,
  Holm adjusted as a family of three. Reading fixed in advance: a baseline "matches" the network if the 95% interval of
  network - baseline lies wholly below +0.02, and the network is "better" if it lies wholly above 0.
  Second stage: the same ten sets simulated with 10% day-to-day demand variation; the same three outcomes, Holm adjusted for three.
  Secondary, unadjusted: the same differences without loss of every flow meter, by kind of damage, on clean data, for the faults
  in physical units (round22.PHYS) and in window F1; CUSUM against the rule; what tuning changed (tuned against first setting);
  the gain from damaged training at the first settings (network and trees); the operating results at both alarm budgets.
  All ten sets are reported whatever they show.

What this run cannot show. It is the same simulator, with the same very large leaks and one source. The design was written after
rounds 22 to 26 had been seen. It tests whether the earlier ranking survives a fairer protocol, and nothing about real networks.

Run: python scripts/round27.py smoke            one earlier set (data/scenarios_new0_1), 2 epochs: checks the code only
     python scripts/round27.py run [workers]    ->  data/scenarios_r27_<pct>_<set>, results_r27/d<pct>_set_<r>.csv
     python scripts/round27.py analyse          ->  results_r27/summary.json
"""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
import round19 as R19  # noqa: E402
import round22 as R22  # noqa: E402
import rule_baseline as RB  # noqa: E402

OUT = os.path.join(ROOT, "results_r27")
SETS, PCTS, DAY, REF = range(11, 21), (0, 10), 48, 7 * 48
GRID_NET = [(1e-3, 1), (3e-4, 1), (1e-3, 2), (3e-4, 2)]  # learning rate, width; the first of each grid is the setting used so far
GRID_TREE = [{}, {"max_iter": 300}, {"max_leaf_nodes": 15}, {"max_iter": 300, "learning_rate": 0.05}]
GRID_NIGHT = [8, 4, 12, 16]  # half-hours
GRID_K = [0.5, 0.1, 0.25, 1.0]
BUDGETS, WITHIN_H = (4, 12), 72  # false alarms a year on clean validation data; a leak counts as found within this many hours
KINDS = ["gaussian_noise", "random_missing", "block_gaps", "drift", "modality_loss"]
PAIRS = [("net", "rule"), ("net", "trees"), ("trees", "rule")]


def pair(x, m):
    """(T, C) readings and mask -> [x, reference], [mask, reference mask]: the reference is the same weekday and time in week 1."""
    t = np.arange(len(x)) % REF
    return np.concatenate([x, x[t]], 1), np.concatenate([m, m[t]], 1)


def resid(P, cat=np.concatenate):
    """Windows (N, 4C, W) of [x, reference, mask, reference mask] -> (N, 2C, W): residual, present only where both readings are."""
    C = P.shape[1] // 4
    m = P[:, 2 * C:3 * C] * P[:, 3 * C:]
    return cat([(P[:, :C] - P[:, C:2 * C]) * m, m], 1)


assert resid(np.array([[[5.], [9.], [2.], [2.], [1.], [1.], [1.], [0.]]])).ravel().tolist() == [3., 0., 1., 0.]


class Resid(torch.nn.Module):
    """First layer of the network, so that training damage can fall on a window and on its reference separately."""

    def forward(self, x):
        return resid(x, torch.cat)


def night_of(x, m, inlet, n):
    """The n quietest consecutive half-hours of the first week's mean day, from the readings that are present."""
    k = m[:REF, inlet].reshape(7, DAY).sum(0)
    prof = np.where(k > 0, (x[:REF, inlet] * m[:REF, inlet]).reshape(7, DAY).sum(0) / np.maximum(k, 1), np.inf)
    return (int(np.argmin([np.take(prof, range(i, i + n), mode="wrap").mean() for i in range(DAY)])) + np.arange(n)) % DAY


def night_rule(Rw, ends, inlet, night):
    """Mean night residual of the inlet meter in each window; a window with no night reading keeps the last valid score."""
    C, W = Rw.shape[1] // 2, Rw.shape[2]
    tod = (ends[:, None] - np.arange(W - 1, -1, -1)[None, :]) % DAY
    seen = (Rw[:, C + inlet] * np.isin(tod, night)).sum(1) > 0
    return pd.Series(np.where(seen, RB.night_score(Rw, ends, inlet, C, night, W), np.nan)).ffill().fillna(0.0).to_numpy()


def cusum_score(x, m, inlet, sigma, k, ends):
    t = np.arange(len(x)) % REF
    return np.log1p(RB.cusum((x[:, inlet] - x[t, inlet]) / sigma, (m[:, inlet] * m[t, inlet]) > 0, k)[ends])


def f1_threshold(p, y):
    """Threshold with the best window F1; candidates are quantiles of the scores, so any score scale works."""
    best = (-1.0, 0.0)
    for t in np.unique(np.quantile(p, np.linspace(0.01, 0.999, 300))):
        pred = p >= t
        tp, fp, fn = (pred & (y == 1)).sum(), (pred & (y == 0)).sum(), (~pred & (y == 1)).sum()
        best = max(best, (2 * tp / max(2 * tp + fp + fn, 1), float(t)))
    return best[1]


def events(cases, thr, ka):
    """Share of leaks with a new alarm within WITHIN_H of onset, median delay of those alarms, false alarms a year."""
    from metrics import event_metrics
    d = np.array([event_metrics([c], thr, ka, 0.5)["median_delay_h"] for c in cases if c[2] is not None], float)
    hit = d <= WITHIN_H  # nan (no alarm) compares False
    return (float(hit.mean()), float(np.median(d[hit])) if hit.any() else float("nan"),
            365 * event_metrics(cases, thr, ka, 0.5)["false_alarms_per_day"])


def budget_threshold(cases, per_year, ka):
    """Lowest threshold whose false alarms on these (clean validation) scenarios stay within the budget."""
    from metrics import event_metrics
    cand = np.unique(np.quantile(np.concatenate([c[0] for c in cases]), np.linspace(0.5, 1.0, 400)))
    for t in cand:
        if 365 * event_metrics(cases, t, ka, 0.5)["false_alarms_per_day"] <= per_year:
            return float(t)
    return float(cand[-1]) + 1e-9


def config(regime, pct, r):
    c = R22.config(regime, pct, r)
    c["seed"] = c["data"]["split_seed"] = 270000 + r
    c["generation"]["out_dir"] = f"data/scenarios_r27_{pct}_{r}"
    return c


def worker(pct, r, smoke=False):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score
    import degradations as D
    from data import Normaliser, channel_groups, load_scenarios, scenario_windows, split_scenarios
    from metrics import window_metrics
    from models import build_encoder
    from train import corrupt, modality_dropout, predict_proba, train_detector
    torch.set_num_threads(3)
    cfg, rob, tag = config("r5_standard", pct, r), config("r5_robust", pct, r), ("smoke" if smoke else f"d{pct}_set_{r}")
    if smoke:  # an earlier set stands in, so the new sets are not touched while the code is checked
        cfg["generation"]["out_dir"] = rob["generation"]["out_dir"] = f"data/scenarios_new{pct}_{r}"
        cfg["training"]["epochs"] = rob["training"]["epochs"] = 2
    scens = load_scenarios(cfg, os.path.join(ROOT, cfg["generation"]["out_dir"]))
    assert len(scens) == 300
    parts = split_scenarios(scens, cfg)
    for s in scens:  # damage draws are seeded by the scenario index, so give every set its own
        s.folder, s.index = cfg["generation"]["out_dir"], s.index + 1000 * r
    norm, groups = Normaliser(parts["train"], int(cfg["data"]["baseline_days"] * DAY)), channel_groups(cfg)
    C, inlet = len(groups["pressure"]) + len(groups["flow"]), groups["flow"][0]
    both = {k: list(g) + [c + C for c in g] for k, g in groups.items()}  # a lost sensor type is lost in the reference too
    stride, ts, ka = cfg["data"]["eval_stride"], cfg["data"]["train_stride"], cfg["evaluation"]["alarm_consecutive"]

    def windows(s, xm=None, step=stride):
        """Paired windows of one scenario's (damaged) record, without those that end in the reference week."""
        x, m = xm if xm else (norm.scenario(s), np.ones((len(s.labels), C), np.float32))
        P, y, ends = scenario_windows(s, norm, cfg, step, None, *pair(x, m))
        keep = ends >= REF
        return P[keep], y[keep], ends[keep], x, m

    def stack(group, step):
        got = [windows(s, None, step) for s in group]
        return np.concatenate([g[0] for g in got]), np.concatenate([g[1] for g in got])

    (Ptr, ytr), val = stack(parts["train"], ts), [windows(s) for s in parts["val"]]
    Pva, yva = np.concatenate([g[0] for g in val]), np.concatenate([g[1] for g in val])
    Rva = resid(Pva)
    print(f"windows: train {len(ytr)} (positive {ytr.mean():.3f}), validation {len(yva)} ({yva.mean():.3f})", flush=True)
    methods, chosen = {}, {}  # name -> score(P, ends, x, m) for one scenario

    def pick(name, grid, fit):
        """Fit every setting; '<name>_first' is the first, '<name>' the one with the best clean validation AUPRC."""
        fits = [fit(g) for g in grid]
        ap = [average_precision_score(yva, np.concatenate([f(*v[:1], *v[2:]) for v in val])) for f in fits]
        chosen[name] = int(np.argmax(ap))
        methods[name + "_first"], methods[name] = fits[0], fits[chosen[name]]
        print(name, "validation AUPRC", np.round(ap, 4).tolist(), "-> setting", chosen[name], flush=True)

    def net(c, name):
        t0, path = time.time(), os.path.join(OUT, "models", f"{tag}_{name}.pt")
        if os.path.exists(path):
            model = torch.load(path, weights_only=False)  # a file this script wrote itself
        else:
            model = train_detector(Ptr, ytr, Pva, yva, c, c["seed"], torch.nn.Sequential(Resid(), build_encoder(c, 2 * C)), both)
            torch.save(model, path)
        print(f"{name}: {time.time() - t0:.0f}s", flush=True)
        return lambda P, ends, x, m: predict_proba(model, P)

    def net_grid(g):
        c = json.loads(json.dumps(rob))
        c["training"]["lr"], c["model"]["channels"] = g[0], [k * g[1] for k in rob["model"]["channels"]]
        return net(c, f"net_{GRID_NET.index(g)}")

    methods["net_clean"] = net(cfg, "net_clean")
    pick("net", GRID_NET, net_grid)

    gen, rng, X = torch.Generator().manual_seed(r + 7), np.random.default_rng(r), torch.from_numpy(Ptr)
    feats = lambda P: R19.features(resid(P))  # noqa: E731
    fdam = np.concatenate([feats(modality_dropout(corrupt(X, rob, gen), both, rob["variants"]["modality_dropout_p"], rng).numpy())
                           for _ in range(3)])

    def trees(f, y, kw):
        est = HistGradientBoostingClassifier(class_weight="balanced", early_stopping=False, random_state=r, **kw).fit(f, y)
        return lambda P, ends, x, m: est.predict_proba(feats(P))[:, 1]

    methods["trees_clean"] = trees(feats(Ptr), ytr, {})
    pick("trees", GRID_TREE, lambda kw: trees(fdam, np.tile(ytr, 3), kw))
    pick("rule", GRID_NIGHT, lambda n: lambda P, ends, x, m: night_rule(resid(P), ends, inlet, night_of(x, m, inlet, n)))
    sigma = np.concatenate([resid(v[0])[:, inlet, -1] for s, v in zip(parts["val"], val) if not s.has_leak]).std()
    pick("cusum", GRID_K, lambda k: lambda P, ends, x, m: cusum_score(x, m, inlet, sigma, k, ends))

    def cases_of(group, got, fn):
        return [(fn(v[0], v[2], v[3], v[4]), v[2], s.onset, stride) for s, v in zip(group, got)]

    thr = {}
    for name, fn in methods.items():
        cs = cases_of(parts["val"], val, fn)
        thr[name] = {"f1": f1_threshold(np.concatenate([c[0] for c in cs]), yva), **{b: budget_threshold(cs, b, ka) for b in BUDGETS}}

    rows = []
    for dname, level in list(D.conditions(cfg)) + R22.PHYS:
        got = [windows(s, R19.physical(s, norm, dname, level, groups) if (dname, level) in R22.PHYS else
                       D.apply(norm.scenario(s), dname, level, s.index, groups, cfg)) for s in parts["test"]]
        y = np.concatenate([g[1] for g in got])
        for name, fn in methods.items():
            cs = cases_of(parts["test"], got, fn)
            row = dict(method=name, degradation=dname, level=level, prevalence=float(y.mean()),
                       **window_metrics(np.concatenate([c[0] for c in cs]), y, thr[name]["f1"]))
            for b in ("f1",) + BUDGETS:
                row[f"found_{b}"], row[f"delay_h_{b}"], row[f"false_alarms_{b}"] = events(cs, thr[name][b], ka)
            rows.append(row)
    path = os.path.join(OUT, f"{tag}.csv")
    pd.DataFrame(rows).assign(set=r, pct=pct, **{f"setting_{k}": v for k, v in chosen.items()}).to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)
    d = pd.DataFrame(rows)
    print(d[d.degradation == "clean"][["method", "auprc", "f1", "found_4", "delay_h_4", "false_alarms_4"]].round(3).to_string(index=False))
    print("done", flush=True)


def run(workers):
    os.makedirs(os.path.join(OUT, "models"), exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": "3", "MKL_NUM_THREADS": "3", "PYTHONIOENCODING": "utf-8"}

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


def analyse():
    out = {}
    for pct in PCTS:
        files = [os.path.join(OUT, f"d{pct}_set_{r}.csv") for r in SETS]
        if not all(map(os.path.exists, files)):
            continue
        d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        d["cond"] = d.degradation + ":" + d.level.astype(str).str.replace(r"\.0$", "", regex=True)
        base = sorted(c for c in d.cond.unique() if c.split(":")[0] in KINDS)
        assert len(base) == 15 and d.groupby(["method", "cond"]).set.nunique().eq(len(SETS)).all()
        groups = {"clean": ["clean:0"], "damaged_15": base, "no_flow_loss": [c for c in base if c != "modality_loss:flow"],
                  **{k: [c for c in base if c.startswith(k + ":")] for k in KINDS},
                  **{c: [c] for c in d.cond.unique() if c not in base and c != "clean:0"}}
        cols = ["auprc", "f1"] + [f"{a}_{b}" for b in ("f1",) + BUDGETS for a in ("found", "delay_h", "false_alarms")]
        o = {"prevalence": round(float(d.prevalence.mean()), 3), "mean": {}, "differences": {}, "tuning": {}, "damaged_training": {},
             "settings": {k[8:]: {int(a): int(b) for a, b in d.drop_duplicates("set")[k].value_counts().sort_index().items()}
                          for k in d.columns if k.startswith("setting_")}}
        per = {c: d.pivot_table(index=["method", "set"], columns="cond", values=c) for c in cols}  # method x set, by condition
        for g, cs in groups.items():
            o["mean"][g] = {c: per[c][cs].mean(axis=1).groupby("method").mean().round(4).to_dict() for c in cols}
        for score in ("auprc", "f1"):
            u = {g: per[score][cs].mean(axis=1).unstack("set") for g, cs in groups.items()}
            diff = lambda a, b, g: R22.ci((u[g].loc[a] - u[g].loc[b]).to_numpy())  # noqa: E731
            o["differences"][score] = {g: {f"{a} minus {b}": diff(a, b, g) for a, b in PAIRS + [("cusum", "rule")]} for g in u}
            o["tuning"][score] = {m: diff(m, m + "_first", "damaged_15") for m in ("net", "trees", "rule", "cusum")}
            o["damaged_training"][score] = {m: {g: diff(m + "_first", m + "_clean", g) for g in ("clean", "damaged_15")} for m in ("net", "trees")}
        prim = [o["differences"]["auprc"]["damaged_15"][f"{a} minus {b}"] for a, b in PAIRS]
        o["holm_primary"] = dict(zip([f"{a} minus {b}" for a, b in PAIRS], R22.holm([p[3] for p in prim])))
        out[f"{pct}%"] = o
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    for k, o in out.items():
        print(k, "primary (AUPRC, 15 conditions):", {n: v[:3] for n, v in o["differences"]["auprc"]["damaged_15"].items()}, o["holm_primary"])


if __name__ == "__main__":
    os.makedirs(os.path.join(OUT, "models"), exist_ok=True)
    if sys.argv[1] == "worker":
        worker(int(sys.argv[2]), int(sys.argv[3]))
    elif sys.argv[1] == "smoke":
        worker(0, 1, smoke=True)
    elif sys.argv[1] == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 5)
    else:
        analyse()
