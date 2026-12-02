"""Round 13: three more limitations, on the round-12 fused detectors (standard, robust, robust behind the second
screen, drift-and-frozen) and both rules.

  late   delayed transmission: one sensor type's readings (or every sensor's) reach the detector some hours late, so at
         each decision the last hours of those sensors are missing from the window (the screen still sees whole
         scenarios)
  ramp   leak-free scenarios in which all demand rises by 10-30% over 7-14 days and stays up (a heatwave)
  valve  leak-free scenarios with three temporary pipe closures of 2-12 h on pipes inside loops (valve operations)
Run: python scripts/round13.py gen [workers]    ->  data/scenarios_events_ramp, data/scenarios_events_valve
     python scripts/round13.py score [workers]  ->  results_r13/late_split_<k>.csv, events_split_<k>.csv
     python scripts/round13.py analyse          ->  results_r13/summary.json
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
import round12 as R12  # noqa: E402

OUT = os.path.join(ROOT, "results_r13")
LATE = [("none", 0), ("flow", 2), ("flow", 6), ("pressure", 6), ("all", 2)]  # (sensors, hours late)
EVENTS = {"ramp": dict(kind="ramp", n=1, start_days=[7, 14], growth=[0.1, 0.3], ramp_days=[7, 14]),
          "valve": dict(kind="valve", n=3, start_days=[7, 27], hours=[2, 12])}
SEEDS = {"ramp": 9091, "valve": 10101}
AFTER = {"ramp": 28 * 48, "valve": 48}  # alarm counted as raised by the event if it starts within this many steps


def gen(workers):
    for name, ev in EVENTS.items():
        cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "default.yaml")))
        cfg["seed"] = SEEDS[name]
        cfg["generation"].update(n_scenarios=60, leak_probability=0.0, out_dir=f"data/scenarios_events_{name}",
                                 workers=workers, event=ev)
        path = os.path.join(ROOT, "configs", f"events_{name}.yaml")
        yaml.safe_dump(cfg, open(path, "w"))
        subprocess.check_call([sys.executable, os.path.join(ROOT, "src", "generate_scenarios.py"), "--config", path], cwd=ROOT)


def late_windows(orig, chans, lag):
    """scenario_windows with the last `lag` steps of `chans` missing in every window: data that have not arrived."""
    def windows(*a, **kw):
        xw, y, ends = orig(*a, **kw)
        C = xw.shape[1] // 2
        xw = xw.copy()
        xw[:, chans, -lag:] = 0
        xw[:, [C + c for c in chans], -lag:] = 0
        return xw, y, ends
    return windows


def _selfcheck():
    xw = np.ones((3, 16, 48), np.float32)
    w = late_windows(lambda: (xw, None, None), [5, 6, 7], 4)()[0]
    assert w[:, 5:8, -4:].sum() == 0 and w[:, 13:16, -4:].sum() == 0 and w[:, 5:8, :-4].all() and w[:, :5].all()


def score_job(k):
    import pandas as pd
    import data
    import rule_baseline as RB
    from metrics import alarms, event_metrics, window_metrics

    scores, cfg, parts, norm, groups = R12.scorer(k)
    stride, k_alarm, step_h = cfg["data"]["eval_stride"], cfg["evaluation"]["alarm_consecutive"], cfg["generation"]["step_minutes"] / 60
    sets = {"flow": groups["flow"], "pressure": groups["pressure"], "all": groups["pressure"] + groups["flow"]}
    orig = data.scenario_windows
    rows = []
    for who, hours in LATE:
        data.scenario_windows = RB.scenario_windows = late_windows(orig, sets[who], int(hours * 2)) if hours else orig
        per, ys = {}, []
        for s in parts["test"]:
            x = norm.scenario(s)
            sc, y, ends, _ = scores(s, x, np.ones_like(x))
            ys.append(y)
            for n, (p, thr) in sc.items():
                per.setdefault(n, []).append((p, ends, s.onset, stride, thr))
        for n, lst in per.items():
            thr = lst[0][4]
            rows.append(dict(split=k, cond=f"{who}:{hours}", scorer=n,
                             **window_metrics(np.concatenate([p for p, *_ in lst]), np.concatenate(ys), thr),
                             **event_metrics([e[:4] for e in lst], thr, k_alarm, step_h)))
    data.scenario_windows = RB.scenario_windows = orig
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"late_split_{k}.csv"), index=False)

    rows = []
    sets = {n: data.load_scenarios(cfg, os.path.join(ROOT, f"data/scenarios_events_{n}")) for n in EVENTS}
    sets["none"] = [s for s in parts["test"] if not s.has_leak]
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


def fan_out(workers):
    env = {**os.environ, "TORCH_THREADS": "2", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "PYTHONIOENCODING": "utf-8"}

    def one(k):
        if os.path.exists(os.path.join(OUT, f"events_split_{k}.csv")):
            return 0
        with open(os.path.join(OUT, f"score_{k}.log"), "a") as log:
            code = subprocess.call([sys.executable, os.path.abspath(__file__), "score_job", str(k)], cwd=ROOT, env=env,
                                   stdout=log, stderr=subprocess.STDOUT)
        print(f"score {k}: exit {code}", flush=True)
        return code

    with ThreadPoolExecutor(workers) as pool:
        codes = list(pool.map(one, R12.SPLITS))
    print("ALL DONE" if not any(codes) else f"FAILED: {sum(c != 0 for c in codes)} jobs", flush=True)


def analyse():
    import glob
    import pandas as pd
    from corrected_intervals import both

    out = {}
    la = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(OUT, "late_split_*.csv"))])
    out["late"] = {f"{c}|{n}": {m: round(float(g[m].mean()), 3) for m in ("f1", "auprc", "event_recall", "median_delay_h", "false_alarms_per_day")}
                   for (c, n), g in la.groupby(["cond", "scorer"])}
    piv = la.pivot_table(index=["cond", "split"], columns="scorer", values="f1")
    out["late_diff"] = {f"{c}|{n}-on_time": both(piv.loc[c][n] - piv.loc["none:0"][n])["corrected"]
                        for c in piv.index.get_level_values(0).unique() if c != "none:0" for n in piv.columns}
    out["late_diff"].update({f"{c}|robust-night_flow": both(piv.loc[c]["robust"] - piv.loc[c]["night_flow"])["corrected"]
                             for c in piv.index.get_level_values(0).unique()})
    ev = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(OUT, "events_split_*.csv"))])
    out["events"] = {}
    for (kind, n), g in ev.groupby(["kind", "scorer"]):
        out["events"][f"{kind}|{n}"] = dict(false_alarms_per_day=round(float(g.groupby("split").false_alarms_per_day.mean().mean()), 3),
                                            scenarios_with_alarm=round(float((g.false_alarms_per_day > 0).mean()), 3),
                                            events_alarmed=None if g.n_events.sum() == 0 else round(float(g.events_alarmed.sum() / g.n_events.sum()), 3),
                                            screen_flagged=round(float((g.screen_flags > 0).mean()), 3))
    sp = ev.pivot_table(index=["kind", "split"], columns="scorer", values="false_alarms_per_day")
    out["events_diff"] = {f"{kind}-none|{n}": both(sp.loc[kind][n] - sp.loc["none"][n])["corrected"] for kind in EVENTS for n in sp.columns}
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=float)
    for c in [f"{w}:{h}" for w, h in LATE]:
        print(c, {n: (out["late"][f"{c}|{n}"]["f1"], out["late"][f"{c}|{n}"]["median_delay_h"])
                  for n in ("standard", "robust", "robust_v2", "drift_frozen", "night_flow", "six_hour")})
    for k, v in out["events"].items():
        print("events", k, v)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "gen":
        gen(int(rest[0]) if rest else 12)
    elif cmd == "score_job":
        score_job(int(rest[0]))
    elif cmd == "score":
        _selfcheck(); R12._selfcheck()
        fan_out(int(rest[0]) if rest else 5)
    elif cmd == "analyse":
        analyse()
