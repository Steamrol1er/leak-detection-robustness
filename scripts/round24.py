"""Round 24: a CUSUM baseline on the ten new scenario sets of round 22 (a reviewer's question: classical change-point detection).

CUSUM reads the same inlet residual as the weekday rule (each reading minus the same weekday and time in the first, leak-free week),
in units of its SD in clean leak-free validation scenarios after day 7. One-sided upper CUSUM with the textbook reference value
k = 0.5 SD (weekday_cusum), and a second version whose k is picked from K_GRID by clean validation F1 (weekday_cusum_tuned), added
after the first version's results were seen. A missing reading leaves the sum unchanged. The alarm threshold is chosen on clean
validation data like every other method.
Nothing was tuned on the test sets. Networks are not retrained: their round-22 scores are reused, and the weekday rule is rescored here
and must reproduce its saved round-22 scores, which shows the damage is identical.

Run: python scripts/round24.py run      ->  results_r24/d<pct>_set_<r>.csv, leaks_d<pct>_set_<r>.csv
     python scripts/round24.py analyse  ->  results_r24/summary.json
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
import round22 as R22  # noqa: E402

OUT, R22OUT = os.path.join(ROOT, "results_r24"), os.path.join(ROOT, "results_r22")
RULES = ("weekday_cusum", "weekday_night")
K_GRID = (0.1, 0.25, 0.5, 1.0, 2.0)  # weekday_cusum_tuned takes the k with the best clean validation F1


def worker(job):
    pct, r = job
    import degradations as D
    import round19 as R19
    import rule_baseline as RB
    from data import Normaliser, channel_groups, load_scenarios, scenario_windows, split_scenarios
    from metrics import event_metrics, window_metrics
    cfg = R22.config("r5_standard", pct, r)
    scens = load_scenarios(cfg, os.path.join(ROOT, cfg["generation"]["out_dir"]))
    assert len(scens) == 300
    parts = split_scenarios(scens, cfg)
    for s in scens:  # as in round 22: damage draws are seeded by this shifted index
        s.folder, s.index = cfg["generation"]["out_dir"], s.index + 1000 * r
    norm, groups = Normaliser(parts["train"], int(cfg["data"]["baseline_days"] * R22.DAY)), channel_groups(cfg)
    stride, ka = cfg["data"]["eval_stride"], cfg["evaluation"]["alarm_consecutive"]
    keep = list(range(len(groups["pressure"]) + len(groups["flow"])))
    methods = {rule: RB.fit_rule(cfg, norm, groups, rule, parts["val"]) for rule in RULES}

    def val_f1(fn, thr):
        got = [fn(s, norm.scenario(s), np.ones_like(norm.scenario(s)))[:2] for s in parts["val"]]
        return window_metrics(np.concatenate([g[0] for g in got]), np.concatenate([g[1] for g in got]), thr)["f1"]

    fits = {k: RB.fit_rule(cfg, norm, groups, "weekday_cusum", parts["val"], k) for k in K_GRID}
    best = max(K_GRID, key=lambda k: val_f1(*fits[k]))  # ties go to the first, smaller k
    methods["weekday_cusum_tuned"], chosen = fits[best], best

    rows, leaks = [], []
    info = [scenario_windows(s, norm, cfg, stride, keep)[1:] for s in parts["test"]]
    y = np.concatenate([g[0] for g in info])
    for name, level in list(D.conditions(cfg)) + R22.PHYS:
        dam = [R19.physical(s, norm, name, level, groups) if (name, level) in R22.PHYS else
               D.apply(norm.scenario(s), name, level, s.index, groups, cfg) for s in parts["test"]]
        for m, (fn, thr) in methods.items():
            cases = [(fn(s, *xm)[0], g[1], s.onset, stride) for s, xm, g in zip(parts["test"], dam, info)]
            rows.append(dict(method=m, degradation=name, level=level, **window_metrics(np.concatenate([c[0] for c in cases]), y, thr),
                             **event_metrics(cases, thr, ka, 0.5)))
            if name == "clean" and m.startswith("weekday_cusum"):
                for s, c in zip(parts["test"], cases):
                    if s.has_leak:
                        e = event_metrics([c], thr, ka, 0.5)
                        leaks.append(dict(scenario=s.index, method=m, flow=R22.leak_flow(s), type=s.meta["leak"]["type"],
                                          hit=e["event_recall"], delay_h=e["median_delay_h"]))
    pd.DataFrame(leaks).assign(set=r, pct=pct).to_csv(os.path.join(OUT, f"leaks_d{pct}_set_{r}.csv"), index=False)
    pd.DataFrame(rows).assign(set=r, pct=pct, cusum_k=chosen).to_csv(os.path.join(OUT, f"d{pct}_set_{r}.csv"), index=False)
    return job


def run():
    os.makedirs(OUT, exist_ok=True)
    jobs = [(p, r) for p in R22.PCTS for r in R22.SETS if not os.path.exists(os.path.join(OUT, f"d{p}_set_{r}.csv"))]
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        for job in pool.map(worker, jobs):
            print(job, "done", flush=True)
    analyse()


def analyse():
    kinds = ["gaussian_noise", "random_missing", "block_gaps", "drift", "modality_loss"]
    out = {}
    for pct in R22.PCTS:
        new = pd.concat([pd.read_csv(os.path.join(OUT, f"d{pct}_set_{r}.csv")) for r in R22.SETS], ignore_index=True)
        old = pd.concat([pd.read_csv(os.path.join(R22OUT, f"d{pct}_set_{r}.csv")) for r in R22.SETS], ignore_index=True)
        key = ["method", "set", "degradation", "level"]
        check = new[new.method == "weekday_night"].merge(old, on=key, suffixes=("", "_r22"))
        assert len(check) == (new.method == "weekday_night").sum() > 0 and np.allclose(check.f1, check.f1_r22, atol=1e-9), \
            "weekday rule did not reproduce round 22"
        d = pd.concat([old, new[new.method != "weekday_night"]], ignore_index=True)
        d["cond"] = d.degradation + ":" + d.level.astype(str).str.replace(r"\.0$", "", regex=True)
        u = d.pivot(index=["method", "set"], columns="cond", values="f1")
        base = [c for c in u.columns if c.split(":")[0] in kinds]
        assert len(base) == 15 and u.notna().all(axis=None)
        groups = {"damaged_15": base, "no_flow_loss": [c for c in base if c != "modality_loss:flow"], "clean": ["clean:0"],
                  **{k: [c for c in base if c.startswith(k + ":")] for k in kinds}, **{c: [c] for c in u.columns if c not in base}}
        others = [m for m in ("weekday_night", "robust", "robust_weekday", "boosted_damaged") if m in u.index.unique("method")]
        o = out[f"{pct}%"] = {"tuned_k_by_set": new.groupby("set").cusum_k.first().to_dict()}
        cus = ("weekday_cusum", "weekday_cusum_tuned")
        for name, conds in groups.items():
            m = u[conds].mean(axis=1).unstack("set")
            o[name] = {"mean_f1": m.mean(axis=1).round(4).to_dict(), **{f"{a} minus {b}": R22.ci(m.loc[a] - m.loc[b])
                                                                         for a in cus for b in others}}
        o["clean_events"] = d[d.degradation == "clean"].groupby("method")[["event_recall", "median_delay_h", "false_alarms_per_day"]] \
            .mean().round(4).T.to_dict()
        k = pd.concat([pd.read_csv(os.path.join(f, f"leaks_d{pct}_set_{r}.csv")) for f in (R22OUT, OUT) for r in R22.SETS])
        k["size"] = pd.cut(k.flow, [0, 50, 100, 200, 400, 800, np.inf], right=False)
        o["leaks_by_size"] = {m: {str(i): [int(g.hit.count()), round(float(g.hit.mean()), 3), round(float(g.delay_h.median()), 1)]
                                  for i, g in e.groupby("size", observed=True)}
                              for m, e in k[k.method.isin([*cus, *others])].groupby("method")}
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print("written", os.path.join(OUT, "summary.json"), flush=True)


if __name__ == "__main__":
    {"run": run, "analyse": analyse}[sys.argv[1]]()
