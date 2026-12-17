"""Round 29: round 28 again with a locator built on the hydraulic model.

Round 28 scored BattLeDIM as one year by the benchmark's own rule. Its detectors shared a naive locator (a pipe beside the pressure
sensor that had fallen furthest), which pointed within 300 m of 3 of 19 new leaks, and no method beat a list of pipes that reads
no sensor. Here only the locator changes. The detection times are those of round 28, read from its saved score files.

The locator. It is the usual sensitivity method of model-based leak location.
  Signatures  the benchmark's nominal model (L-TOWN.inp, the file given to the competitors) is run for one day at hourly steps,
              once as it is and once for each of its 782 junctions with 10 m3/h of extra outflow at that junction. The mean change
              in pressure at the 33 sensors is that junction's signature.
  Observed    for each sensor, the mean over the last 24 hours of (reading minus the reading LAG days earlier), as in round 28.
  Match       both are divided by each sensor's usual spread of the observed quantity in 2018 (median absolute deviation), and the
              junction whose signature points most nearly the same way (largest cosine) is taken. The first pipe in L-TOWN.inp
              that touches that junction is reported. Junctions whose signature is under 1 mm at every sensor are left out.
  Two choices were left to the 2018 data, where 14 leaks with known pipes and times were given to the competitors:
              LAG, 7 or 21 days; and whether the pressure pattern of a town-wide 5% rise in demand is removed from the signatures
              first, so that a seasonal change is not read as a leak. `dev` asks each of the four variants where the leak is 3, 7
              and 14 days after each 2018 leak began, and the variant with the most answers within 300 m is used (ties: the
              smaller median distance). Result of `dev`, on 2018 only, before 2019 was touched with this locator:
                see DEV below.

Everything else is round 28 unchanged and imported from it: the benchmark's score, the detectors, the alarm rule, a detection at
most every 7 days (1 and 28 as a check), the blanket lists, and the reading fixed in advance: a method is worth having on this
benchmark only if it scores above zero and above both blanket lists (150,288 and 325,508 EUR in round 28). Clean readings only.

Status. Exploratory, like round 28: one year, 23 leaks, no intervals, and designed after round 28's result was known. The locator
was developed on 2018 and this file was committed before any 2019 list was located with it. It uses the nominal model, which the
benchmark says differs from the true network by up to 10% in pipe parameters, and it was not calibrated.

Run: python scripts/round29.py signatures     ->  results_r29/signatures.npz
     python scripts/round29.py dev            2018 only: the four variants
     python scripts/round29.py analyse <year> ->  results_r29/summary_<year>.json   (2018 is a dry run on the training year)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import round28 as Q  # noqa: E402

R, DAY, DAYS = Q.R, Q.DAY, Q.DAYS
OUT = os.path.join(R.ROOT, "results_r29")
LEAK = 10.0  # m3/h of extra outflow for a signature
VARIANTS = [(21, False), (21, True), (7, False), (7, True)]  # LAG in days, demand pattern removed
ASK = (3, 7, 14)  # days after a leak begins
VARIANT = (21, True)  # chosen by `dev` on 2018; see DEV
DEV = """Answers within 300 m, of 33 questions on 12 leaks of 2018 (median distance):
  LAG 21 days                 13 (596 m)      LAG 21 days, demand pattern removed   14 (692 m)   <- used
  LAG 7 days                  12 (no path)    LAG 7 days, demand pattern removed    12 (825 m)
  the naive locator of round 28 on the same questions: 11 (463 m)
Also tried on 2018, outside this file, and not adopted because none was clearly better (10 to 16 of 33): night hours only,
correlation in place of cosine, no division by the usual spread, a 3-day mean, and pressures with the measured flows regressed
out over three reference windows (best 16 of 33, median 312 m). So the locator is right about four times in ten on the year
it was built on, which is the level to expect at best in 2019."""


def signatures(sensors):
    """Mean pressure change at the sensors (m) for LEAK at each junction, and for a 5% rise in every demand."""
    path = os.path.join(OUT, "signatures.npz")
    if os.path.exists(path):
        f = np.load(path)
        assert list(f["sensors"]) == list(sensors)
        return list(f["nodes"]), f["S"], f["demand"]
    import wntr
    wn = wntr.network.WaterNetworkModel(os.path.join(R.RAW, "L-TOWN.inp"))
    o = wn.options
    o.time.duration, o.time.hydraulic_timestep, o.time.report_timestep = 24 * 3600, 3600, 3600
    o.hydraulic.accuracy, o.hydraulic.trials = 1e-4, 200  # the file's 0.01 is too coarse for differences of centimetres
    wn.add_pattern("one", [1.0])
    os.makedirs(os.path.join(OUT, "tmp"), exist_ok=True)

    def run():
        got = wntr.sim.EpanetSimulator(wn).run_sim(file_prefix=os.path.join(OUT, "tmp", "sim"))
        return got.node["pressure"][list(sensors)].to_numpy(float).mean(0)

    base, S = run(), []
    for n in wn.junction_name_list:
        j = wn.get_node(n)
        j.add_demand(LEAK / 3600, "one")
        S.append(run() - base)
        del j.demand_timeseries_list[-1]
    assert np.allclose(run(), base, atol=1e-4), "the model is back as it was"
    o.hydraulic.demand_multiplier = 1.05
    np.savez(path, nodes=wn.junction_name_list, S=np.array(S), demand=run() - base, sensors=list(sensors))
    return signatures(sensors)


def locator(p, pipes, node, lag, project):
    """step of the 30-minute record -> pipe reported for a leak, from the pressures up to that step."""
    from scipy.stats import median_abs_deviation
    nodes, S, demand = signatures(p.columns)
    z = pd.DataFrame(p.to_numpy() - p.shift(lag * DAY).to_numpy()).rolling(DAY).mean().to_numpy()
    scale = median_abs_deviation(z[DAYS * DAY:365 * DAY], axis=0, scale="normal")  # each sensor's usual spread in 2018
    Sw = S / scale
    if project:
        u = demand / scale / np.linalg.norm(demand / scale)
        Sw = Sw - np.outer(Sw @ u, u)
    touch = {}
    for name, q in pipes.iterrows():  # the first pipe of the file at each node
        touch.setdefault(q.a, name), touch.setdefault(q.b, name)
    at = [touch.get(node[n]) for n in nodes]
    ok = (np.abs(S).max(1) >= 1e-3) & np.array([a is not None for a in at])
    unit = np.where(ok[:, None], Sw / np.maximum(np.linalg.norm(Sw, axis=1), 1e-12)[:, None], 0.0)
    where = lambda step: at[int(np.argmax(np.where(ok, unit @ (z[step] / scale), -np.inf)))]  # noqa: E731
    if not project:  # the self-check: a pressure change equal to a junction's own signature is located at that junction
        for k in np.flatnonzero(ok)[::97]:
            assert at[int(np.argmax(np.where(ok, unit @ (S[k] / scale), -np.inf)))] == at[k]
    return where, int(ok.sum())


def setup(year):
    p, _, leak = Q.load([2018] if year == 2018 else [2018, 2019])
    pipes, D, node = Q.network()
    Y = Q.Year(year, leak, pipes, D)
    first = (Y.start - pd.Timestamp("2018-01-01")).days * DAY  # record step of 1 January of this year
    return p, pipes, D, node, Y, first


def alone(Y, pipes, D, where, first, start):
    """Asked ASK days after each new leak began (if it is still running): distance in m from the reported pipe to the leak."""
    out = {}
    for j, name in enumerate(Y.names):
        for d in ASK:
            td = Y.t0[j] + d * 288
            if Y.t0[j] >= start and td < 365 * 288 and Y.active(td)[j]:
                out[f"{name}+{d}"] = float(Q.distances(pipes, D, [where(first + td // 6)], [name]).iloc[0, 0])
    return out


def dev():
    p, pipes, D, node, Y, first = setup(2018)
    start, rows = (Q.scored_days(2018)[0] * DAY - first) * 6, []
    for lag, project in VARIANTS:
        where, n = locator(p, pipes, node, lag, project)
        x = np.array(list(alone(Y, pipes, D, where, first, start).values()))
        rows.append(dict(lag=lag, demand_removed=project, asked=len(x), within_300_m=int((x <= Q.XMAX).sum()),
                         median_m=round(float(np.median(x)), 0), candidates=n))
    t = pd.DataFrame(rows)
    best = t.sort_values(["within_300_m", "median_m"], ascending=[False, True]).iloc[0]
    print(t.to_string(index=False), "\nchosen:", (int(best.lag), bool(best.demand_removed)), flush=True)


def analyse(year):
    from metrics import alarms
    p, pipes, D, node, Y, first = setup(year)
    where, _ = locator(p, pipes, node, *VARIANT)
    five = lambda step: (step - first) * 6 + 5  # noqa: E731

    def handed_in(alarm, step, repeat):  # as in round 28
        out = []
        for s in step[alarm]:
            if not out or s - out[-1] >= repeat * DAY:
                out.append(int(s))
        return out

    rows = []
    for seed in R.SEEDS:
        f = np.load(os.path.join(Q.OUT, str(year), f"scores_seed_{seed}.npz"))  # round 28's scores: the same detection times
        for name, sc, thr in zip(Q.NAMES, f["scores"], f["thr"]):
            alarm = alarms(sc, thr, int(f["ka"]))
            for rep in Q.REPEATS:
                steps = handed_in(alarm, f["step"], rep)
                rows.append(dict(method=name, seed=seed, repeat=rep, **Y.score([(five(s), where(s)) for s in steps])))
    d = pd.DataFrame(rows)
    d.drop(columns="delay_days").to_csv(os.path.join(OUT, f"methods_{year}.csv"), index=False)
    old = json.load(open(os.path.join(Q.OUT, f"summary_{year}.json")))
    cols = ["score", "share", "detections", "found", "found_new", "wrong", "repeats"]
    out = {"year": year, "variant": list(VARIANT), "perfect_score": round(Y.perfect, 2), "methods": {}}
    for rep, g in d.groupby("repeat"):
        assert all(abs(t.detections.mean() - old["methods"][f"repeat_{rep}"][m]["detections"]) < 1e-9 for m, t in g.groupby("method")), \
            "the detection times are round 28's"
        out["methods"][f"repeat_{rep}"] = {
            m: {**t[cols].mean().round(4).to_dict(), "score_range": [float(t.score.min()), float(t.score.max())],
                "naive_locator_score": old["methods"][f"repeat_{rep}"][m]["score"],
                "median_delay_days": float(np.median([v for x in t.delay_days for v in x.values()] or [np.nan])),
                "leaks_found_in_seeds": pd.Series([k for x in t.delay_days for k in x]).value_counts().sort_index().to_dict()}
            for m, t in g.groupby("method", sort=False)}
    start = (Q.scored_days(year)[0] * DAY - first) * 6
    x = alone(Y, pipes, D, where, first, start)
    out["locator_alone"] = {f"{k}_days": {"asked": sum(n.endswith(f"+{k}") for n in x),
                                          "within_300_m": sum(v <= Q.XMAX for n, v in x.items() if n.endswith(f"+{k}"))} for k in ASK}
    out["locator_alone"]["distance_m"] = {k: (round(v) if np.isfinite(v) else None) for k, v in x.items()}
    out["no_sensor"] = {k: (v if isinstance(v, (int, float)) else v["score"]) for k, v in old["no_sensor"].items()}
    json.dump(out, open(os.path.join(OUT, f"summary_{year}.json"), "w"), indent=1)
    print(d[d.repeat == Q.REPEAT].groupby("method", sort=False)[cols].mean().round(3).to_string(),
          "\n", json.dumps({k: v for k, v in out["locator_alone"].items() if k != "distance_m"}), out["no_sensor"], flush=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == "signatures":
        print(signatures(R.read(2018, "SCADA_Pressures").columns)[1].shape)
    elif sys.argv[1] == "dev":
        dev()
    else:
        analyse(int(sys.argv[2]))
