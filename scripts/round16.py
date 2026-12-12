"""Round 16: a stronger night inflow rule on every test of the paper (five splits, same seeds and damage, no training).

The paper's night rule compares each night with the mean of three reference nights and reads "no leak" when a window holds
no night reading. Utilities compare like weekday with like and keep the last valid night, so `weekday_night`
(rule_baseline.fit_rule) does both. It uses the first 7 days as its reference, against 3 for the detectors.
The old rule is rescored next to it and must reproduce its saved scores.
Run: python scripts/round16.py  ->  results_r16/tests.csv, events.csv
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
import data  # noqa: E402
import degradations as D  # noqa: E402
import round12 as R12  # noqa: E402
import round13 as R13  # noqa: E402
import round14 as R14  # noqa: E402
import rule_baseline as RB  # noqa: E402
from metrics import alarms, event_metrics, window_metrics  # noqa: E402

OUT = os.path.join(ROOT, "results_r16")
RULES = ("night_flow", "weekday_night")


def split(k):
    cfg, parts, norm, groups, _ = R12.setup(k)
    stride, ka, step_h = cfg["data"]["eval_stride"], cfg["evaluation"]["alarm_consecutive"], cfg["generation"]["step_minutes"] / 60
    rules = {r: RB.fit_rule(cfg, norm, groups, r, parts["val"]) for r in RULES}
    tests, evs = [], []

    def test(cond, scen, damage):
        for r, (fn, thr) in rules.items():
            got = [fn(s, *damage(s)) + (s.onset,) for s in scen]
            per = [(p, e, onset, stride) for p, _, e, onset in got]
            tests.append(dict(split=k, cond=cond, rule=r, **window_metrics(np.concatenate([g[0] for g in got]),
                              np.concatenate([g[1] for g in got]), thr), **event_metrics(per, thr, ka, step_h)))

    whole = lambda s: (norm.scenario(s), np.ones_like(norm.scenario(s)))  # noqa: E731
    for name, level in list(D.conditions(cfg)) + [f for f in R12.FAULTS if f[0] != "clean"]:
        test(f"{name}:{level}", parts["test"], lambda s: D.apply(norm.scenario(s), name, level, s.index, groups, cfg))
    chans = {"flow": groups["flow"], "pressure": groups["pressure"], "all": groups["pressure"] + groups["flow"]}
    orig = data.scenario_windows
    for who, hours in R13.LATE[1:]:
        RB.scenario_windows = R13.late_windows(orig, chans[who], int(hours * 2))
        test(f"late_{who}:{hours}", parts["test"], whole)
    RB.scenario_windows = orig
    for cond, comps in R14.CONDS.items():
        if "+" in cond or cond == "all_five":
            test(cond, parts["test"], lambda s: R14.combine(norm.scenario(s), comps, s.index, groups, cfg))
    test("small", data.load_scenarios(cfg, os.path.join(ROOT, "data/scenarios_small")), whole)

    after = {**R12.AFTER, **R13.AFTER}
    sets = {n: data.load_scenarios(cfg, os.path.join(ROOT, f"data/scenarios_events_{n}")) for n in after}
    sets["none"] = [s for s in parts["test"] if not s.has_leak]
    for kind, scen in sets.items():
        for s in scen:
            for r, (fn, thr) in rules.items():
                p, _, ends = fn(s, *whole(s))
                a = alarms(p, thr, ka)
                rise = ends[a & ~np.r_[False, a[:-1]]]
                ev = s.meta.get("event") or []
                evs.append(dict(split=k, kind=kind, scenario=s.index, rule=r, n_events=len(ev),
                                false_alarms_per_day=event_metrics([(p, ends, None, stride)], thr, ka, step_h)["false_alarms_per_day"],
                                events_alarmed=sum(bool(((rise >= e["start_step"]) & (rise < e["start_step"] + after[kind])).any())
                                                   for e in ev)))
    print(f"split {k} done", flush=True)
    return pd.DataFrame(tests), pd.DataFrame(evs)


def check(t, e):
    """The old rule must reproduce rounds 5, 6, 12, 13 and 14."""
    lev = lambda c: c[:-2] if c.endswith(".0") else c  # noqa: E731
    t = t[t.rule == "night_flow"].assign(cond=t.cond.map(lev)).set_index(["split", "cond"]).f1
    saved = {}
    for k in range(5):
        a = pd.read_csv(os.path.join(ROOT, f"results_r5/rule/split_{k}.csv")).query("rule == 'night_flow'")
        saved.update({(k, lev(f"{d}:{v}")): f for d, v, f in zip(a.degradation, a.level, a.f1)})
        for f, pre in ((f"results_r12/faults_split_{k}.csv", ""), (f"results_r13/late_split_{k}.csv", "late_"), (f"results_r14/combo_split_{k}.csv", "")):
            b = pd.read_csv(os.path.join(ROOT, f)).query("scorer == 'night_flow'")
            saved.update({(k, lev(pre + c)): v for c, v in zip(b.cond, b.f1)})
    both = [(t[i], saved[i]) for i in t.index if i in saved]
    gap = max(abs(a - b) for a, b in both)
    assert len(both) == 5 * (23 + 6 + 4 + 5) and gap < 1e-6, (len(both), gap)
    old = pd.concat(pd.read_csv(os.path.join(ROOT, f"results_{r}/events_split_{k}.csv")) for r in ("r12", "r13") for k in range(5))
    g = lambda d: d[d.kind != "none"].groupby(["kind", "split"]).events_alarmed.sum().sort_index()  # noqa: E731
    assert (g(old[old.scorer == "night_flow"]) == g(e[e.rule == "night_flow"])).all()
    print(f"old rule reproduced on {len(both)} scores and all events (largest gap {gap:.1e})")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    parts_ = [split(k) for k in range(5)]
    T, E = (pd.concat(x, ignore_index=True) for x in zip(*parts_))
    T.to_csv(os.path.join(OUT, "tests.csv"), index=False)
    E.to_csv(os.path.join(OUT, "events.csv"), index=False)
    check(T, E)
