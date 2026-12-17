"""Round 28: BattLeDIM scored as one continuous year, with the benchmark's own economic score.

Rounds 25 and 26 cut 2019 into overlapping 28-day segments and scored windows. Both runs were beaten by a rule that reads nothing,
and neither could be set beside the competition entries. Here 2019 is one timeline, each method hands in a list of (pipe, time)
detections, and the list is scored by the rule of the competition (Scoring_Algorithm.m of github.com/KIOS-Research/BattLeDIM,
re-implemented here; none of that code is copied).

The benchmark's score. A detection counts for a leak if the leak is running at that time and the reported pipe is within 300 m
of the leaking pipe: 0 m for the same pipe, otherwise the shortest path between the nearest end nodes along pipes of L-TOWN.inp
plus half the length of each of the two pipes. It earns the water the leak would still lose from that time to the end of 2019 at
0.80 EUR per m3, minus 500 EUR x distance / 300. If several unfound leaks qualify, the nearest gets it. A detection near leaks
that were all found already costs nothing. Any other detection costs 500 EUR. 23 leaks are scored (19 that start in 2019 and four
that run on from 2018); finding all of them at once on their own pipes earns 523,154 EUR, which this file checks.

The detectors are those of round 25, unchanged: its trained networks (the files in results_r25/models) with their thresholds, and
its trees, rules and CUSUM, refitted by round 25's own code on the same 2018 data. Round 25's labels suit this task, because its
methods were trained to say that a leak has started since the reference week. Clean readings only. No sensor damage is applied.

What is new, all of it fixed before any 2019 score of this kind was computed:
  Timeline   every day of 2019 is scored as the last day of the 28-day segment that ends with it, so each reading is compared with
             readings three to four weeks older, and January uses December 2018 as history. Segments are not dropped when a leak
             starts or is repaired in the reference week, because an operator could not know. The 24 hourly windows of that last
             day are kept, which gives one score an hour for the whole year.
  Alarm      round 25's rule: three windows in a row at or above the method's round 25 threshold.
  Detection  a detection is handed in whenever the alarm is on and the method has handed none in during the last 7 days.
             (1 and 28 days are reported as a check on that choice.)
  Where      none of these methods locates a leak, so all of them share one naive locator. For each pressure sensor it takes the
             mean over the last 24 hours of (reading minus the reading 21 days earlier), divides it by that sensor's usual spread
             of the same quantity in 2018 (median absolute deviation), and reports the first pipe in L-TOWN.inp that touches the
             sensor with the largest drop. The detector decides when and the locator decides where.

Reported for each of the nine methods (networks and trees: mean and range over the five training seeds of round 25):
  the benchmark's score in EUR and as a share of 523,154; detections handed in; leaks found (of 23, and of the 19 new ones); wrong
  detections; the delay of the leaks found; and the score the same detection times would earn with a perfect locator (each
  detection given to the running leak that pays most, by optimal assignment), which separates timing from location.
Lines that read no sensor, for scale: a "blanket" list (a set of pipes chosen so that every pipe of the town is within 300 m of
  one of them) handed in once on 1 January, and the same list every 28 days; and a detection every 7 days with a perfect locator.
Reading fixed in advance: a method is worth having on this benchmark only if its score is above zero and above both blanket
  lists. One year and 23 leaks give no interval, so methods are ranked without a test. Reported whatever it shows.

Status. Designed after rounds 25 and 26 had shown window scores on 2019, so this is exploratory. The choices above were made
without looking at any economic score. `dry` runs the whole pipeline on 2018, the training year, to check the code; those scores
are in-sample and are not results.

Run: python scripts/round28.py dry <seed>      2018 only  ->  results_r28/2018/
     python scripts/round28.py run <seed>      2019       ->  results_r28/2019/scores_seed_<seed>.npz
     python scripts/round28.py analyse <year>  ->  results_r28/summary_<year>.json
"""
import json
import os
import re
import shutil
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import round25 as R  # noqa: E402

OUT, R25 = os.path.join(R.ROOT, "results_r28"), R.OUT
DAY, DAYS = R.DAY, R.DAYS
XMAX, WATER, CREW, PERFECT = 300.0, 0.80, 500.0, 523153.82  # m, EUR per m3, EUR per wrong detection, EUR (2019)
REPEAT, REPEATS, LAG = 7, (1, 7, 28), 21  # days
NAMES = ["standard", "robust", "robust_weekday", "boosted", "boosted_damaged", "night_flow", "weekday_night", "weekday_cusum",
         "weekday_cusum_tuned"]  # the order in which round25.worker builds and scores its methods
SCHEDULE = {m[0]: (pd.Timestamp(m[1]), pd.Timestamp(m[2])) for m in re.findall(
    r"- (p\d+),\s+([\d: -]+?),\s+([\d: -]+?),\s+[\d.]+,", open(os.path.join(R.RAW, "dataset_configuration.yaml"), encoding="utf-8").read())}
assert len(SCHEDULE) == 33


def load(years):
    """One record from 1 January 2018: 30-minute pressures and the two flows of round 25, and the 5-minute leak flows (m3/h)."""
    p = pd.concat([R.read(y, "SCADA_Pressures") for y in years]).resample("30min").mean()
    f = pd.concat([R.read(y, "SCADA_Flows") for y in years]).resample("30min").mean()
    level = pd.concat([R.read(y, "SCADA_Levels") for y in years]).T1.resample("30min").first()
    leak = pd.concat([R.read(y, "Leakages") for y in years]).fillna(0.0)
    assert len(p) == len(f) == len(level) == 365 * DAY * len(years) == len(leak) // 6 and not p.isna().any(axis=None)
    stored = (level.shift(-1) - level).fillna(0) * R.TANK_AREA / 0.5
    return p, np.c_[f.p227 + f.p235 - f.PUMP_1, f.PUMP_1 - stored], leak


def scored_days(year):
    """Day numbers, counted from 1 January 2018, of the days that are scored: those with 27 days of record before them."""
    first = (pd.Timestamp(f"{year}-01-01") - pd.Timestamp("2018-01-01")).days
    return range(max(first, DAYS - 1), first + 365)


def rolling(year, p, flow, leak):
    """For every scored day, the 28-day segment that ends with it, in the form round25.worker reads."""
    on, P, n = leak.resample("30min").mean().to_numpy() > 0, p.to_numpy(), DAYS * DAY
    out = []
    for d in scored_days(year):
        a = (d - DAYS + 1) * DAY
        w = on[a:a + n]
        labels = w[:, ~w[0] & w.any(0)].any(1)  # round 25's label; only window scores are used here
        out.append(R.Seg(d - DAYS + 1, str(p.index[a].date()), P[a:a + n], flow[a:a + n], labels, None, 0.0))
    return out


def detect(seed, year):
    """Round 25's worker on the rolling segments, clean readings only; keeps the scores of each day's last 24 windows."""
    import degradations as D
    import metrics as M
    segs = rolling(year, *load([2018] if year == 2018 else [2018, 2019]))
    got, old_segments, old_events = [], R.segments, M.event_metrics

    def events(cases, thr, k, step_hours):  # the worker hands every method's window scores to this function
        if len(cases) == len(segs):
            got.append((cases, thr, k))
        return old_events(cases, thr, k, step_hours)

    R.OUT = os.path.join(OUT, str(year))
    shutil.copytree(os.path.join(R25, "models"), os.path.join(R.OUT, "models"), dirs_exist_ok=True)  # round 25's trained networks
    R.segments = lambda y, a=None, b=None: segs if (y, a, b) == (2019, None, None) else old_segments(y, a, b)
    M.event_metrics, D.conditions, R.R22.PHYS = events, (lambda cfg: [("clean", 0)]), []
    R.worker(seed)
    assert len(got) == len(NAMES), len(got)
    last = [c[1] >= (DAYS - 1) * DAY for c in got[0][0]]
    assert all(k.sum() == 24 for k in last)
    step = np.concatenate([s.index * DAY + c[1][k] for s, c, k in zip(segs, got[0][0], last)])  # record step that ends each window
    assert (np.diff(step) == 2).all()
    np.savez(os.path.join(R.OUT, f"scores_seed_{seed}.npz"), step=step, thr=[g[1] for g in got], ka=got[0][2],
             scores=np.stack([np.concatenate([c[0][k] for c, k in zip(g[0], last)]) for g in got]))


def network():
    """Pipes of L-TOWN.inp, and node-to-node shortest paths along pipes (pumps and valves have no length and are left out)."""
    import wntr
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import shortest_path
    wn = wntr.network.WaterNetworkModel(os.path.join(R.RAW, "L-TOWN.inp"))
    node = {n: i for i, n in enumerate(wn.node_name_list)}
    pipes = pd.DataFrame([(n, node[q.start_node_name], node[q.end_node_name], q.length) for n, q in wn.pipes()],
                         columns=["name", "a", "b", "length"]).set_index("name")
    G = np.zeros((len(node), len(node)))
    G[pipes.a, pipes.b] = G[pipes.b, pipes.a] = pipes.length
    return pipes, shortest_path(csr_matrix(G), directed=False), node


def distances(pipes, D, rows, cols):
    """Benchmark distance (m) between pipes: nearest end nodes along the network plus half of each pipe; 0 for the same pipe."""
    a, b = pipes.loc[rows], pipes.loc[cols]
    ends = D[a[["a", "b"]].to_numpy()[:, :, None, None], b[["a", "b"]].to_numpy()[None, None, :, :]].min(axis=(1, 3))
    x = ends + a.length.to_numpy()[:, None] / 2 + b.length.to_numpy()[None, :] / 2
    x[np.equal.outer(np.array(rows), np.array(cols))] = 0.0
    return pd.DataFrame(x, index=rows, columns=cols)


def blanket(pipes, D):
    """A set of pipes such that every pipe is within XMAX of one of them (greedy)."""
    near = distances(pipes, D, list(pipes.index), list(pipes.index)).to_numpy() <= XMAX
    todo, chosen = np.ones(len(pipes), bool), []
    while todo.any():
        chosen.append(int(near[:, todo].sum(1).argmax()))
        todo &= ~near[chosen[-1]]
    return list(pipes.index[chosen])


class Year:
    """The leaks of one year as the benchmark sees them. Time is counted in 5-minute steps from 1 January of that year."""

    def __init__(self, year, leak, pipes, D):
        t = leak.loc[str(year)]
        self.start, self.names = pd.Timestamp(f"{year}-01-01"), list(t.columns[(t > 0).any().to_numpy()])
        self.tail = t[self.names].to_numpy()[::-1].cumsum(0)[::-1] / 12 * WATER  # EUR still to be lost from each step on
        five = lambda ts: int((ts - self.start) / pd.Timedelta("5min"))  # noqa: E731
        self.t0, self.t1 = (np.array([five(SCHEDULE[n][k]) for n in self.names]) for k in (0, 1))
        self.pipes, self.D, self.perfect = pipes, D, float(self.tail[0].sum())

    def active(self, td):
        return (self.t0 <= td) & (td <= self.t1)

    def score(self, dets):
        """dets: (5-minute step, pipe). Returns the benchmark's score and what happened to each detection."""
        x = distances(self.pipes, self.D, sorted({d[1] for d in dets}), self.names)
        found, total, wrong, again = {}, 0.0, 0, 0
        for td, pipe in sorted(dets):
            ok = self.active(td) & (x.loc[pipe].to_numpy() <= XMAX)
            new = [j for j in np.flatnonzero(ok) if j not in found]
            if not ok.any():
                total, wrong = total - CREW, wrong + 1
            elif not new:
                again += 1
            else:
                j = min(new, key=lambda j: x.loc[pipe].iloc[j])
                found[j] = td
                total += self.tail[td, j] - x.loc[pipe].iloc[j] / XMAX * CREW
        delay = {self.names[j]: round((td - max(self.t0[j], 0)) / 288, 2) for j, td in found.items()}  # days
        new19 = int(sum(self.t0[j] >= 0 for j in found))
        return dict(score=round(float(total), 2), share=round(float(total) / self.perfect, 4), detections=len(dets), found=len(found), found_new=new19,
                    wrong=wrong, repeats=again, delay_days=delay)

    def best_possible(self, tds):
        """Score of these detection times with a perfect locator: each goes to the running leak that pays most (optimal assignment)."""
        from scipy.optimize import linear_sum_assignment
        if not len(tds):
            return 0.0
        V = np.array([np.where(self.active(td), self.tail[td], 0.0) for td in tds])
        r, c = linear_sum_assignment(V, maximize=True)
        return round(float(V[r, c].sum() - CREW * sum(not self.active(td).any() for td in tds)), 2)


def analyse(year):
    from scipy.stats import median_abs_deviation
    from metrics import alarms
    p, _, leak = load([2018] if year == 2018 else [2018, 2019])
    pipes, D, node = network()
    Y = Year(year, leak, pipes, D)
    if year == 2019:  # the self-check: all 23 leaks found at once on their own pipes earn the published perfect score
        got = Y.score([(max(t, 0), n) for t, n in zip(Y.t0, Y.names)])
        assert abs(got["score"] - PERFECT) < 0.01 and got["found"] == 23 and got["wrong"] == 0, got
    twice = Y.score([(max(int(Y.t0[0]), 0), Y.names[0])] * 2)  # the second detection of a found leak is free
    assert (twice["found"], twice["repeats"], twice["wrong"]) == (1, 1, 0), twice

    z = pd.DataFrame(p.to_numpy() - p.shift(LAG * DAY).to_numpy()).rolling(DAY).mean().to_numpy()  # 24 h mean change over 21 days
    scale = median_abs_deviation(z[DAYS * DAY:365 * DAY], axis=0, scale="normal")  # each sensor's usual spread in 2018
    at = [next(n for n, q in pipes.iterrows() if node[s] in (q.a, q.b)) for s in p.columns]  # the pipe reported for each sensor
    where = lambda step: at[int(np.argmin(z[step] / scale))]  # noqa: E731
    first = (Y.start - pd.Timestamp("2018-01-01")).days * DAY  # record step of 1 January of this year
    five = lambda step: (step - first) * 6 + 5  # the last 5-minute reading inside a 30-minute record step  # noqa: E731

    def handed_in(alarm, step, repeat):
        out = []
        for s in step[alarm]:
            if not out or s - out[-1] >= repeat * DAY:
                out.append(int(s))
        return out

    rows = []
    for seed in R.SEEDS:
        f = np.load(os.path.join(OUT, str(year), f"scores_seed_{seed}.npz"))
        assert len(f["step"]) == 24 * len(scored_days(year)) and len(f["scores"]) == len(NAMES)
        for name, sc, thr in zip(NAMES, f["scores"], f["thr"]):
            alarm = alarms(sc, thr, int(f["ka"]))
            for rep in REPEATS:
                steps = handed_in(alarm, f["step"], rep)
                rows.append(dict(method=name, seed=seed, repeat=rep, alarm_share=round(float(alarm.mean()), 3),
                                 **Y.score([(five(s), where(s)) for s in steps]),
                                 perfect_locator=Y.best_possible([five(s) for s in steps])))
    d = pd.DataFrame(rows)
    d.drop(columns="delay_days").to_csv(os.path.join(OUT, f"methods_{year}.csv"), index=False)
    rules = d[d.method.str.startswith(("night", "weekday"))]
    assert (rules.groupby(["method", "repeat"]).score.nunique() == 1).all(), "rules and CUSUM must not depend on the training seed"

    cols = ["score", "share", "detections", "found", "found_new", "wrong", "repeats", "perfect_locator", "alarm_share"]
    out = {"year": year, "perfect_score": round(Y.perfect, 2), "leaks": len(Y.names), "new_leaks": int((Y.t0 >= 0).sum()),
           "scored_days": len(scored_days(year)), "methods": {}}
    for rep, g in d.groupby("repeat"):
        out["methods"][f"repeat_{rep}"] = {
            m: {**t[cols].mean().round(4).to_dict(), "score_range": [float(t.score.min()), float(t.score.max())],
                "median_delay_days": float(np.median([v for x in t.delay_days for v in x.values()] or [np.nan])),
                "leaks_found_in_seeds": pd.Series([k for x in t.delay_days for k in x]).value_counts().sort_index().to_dict()}
            for m, t in g.groupby("method", sort=False)}

    cover, start = blanket(pipes, D), (scored_days(year)[0] * DAY - first) * 6  # 5-minute step at which the first scored day begins
    span = range(start, 365 * 288, 288)
    out["no_sensor"] = {"blanket_pipes": len(cover),
                        "blanket_once": Y.score([(start, c) for c in cover]),
                        "blanket_every_28_days": Y.score([(t, c) for t in span[::28] for c in cover]),
                        "every_7_days_perfect_locator": Y.best_possible(list(span[::7]))}
    # the locator alone: asked three days after each new leak starts, does it point within 300 m of that leak?
    new = [j for j in range(len(Y.names)) if Y.t0[j] >= start and Y.t0[j] + 3 * 288 < 365 * 288]
    hits = {Y.names[j]: bool(distances(pipes, D, [where(first + (Y.t0[j] + 3 * 288) // 6)], [Y.names[j]]).iloc[0, 0] <= XMAX) for j in new}
    out["locator_alone"] = {"asked": len(hits), "within_300_m": int(sum(hits.values())), "by_leak": hits}
    json.dump(out, open(os.path.join(OUT, f"summary_{year}.json"), "w"), indent=1)
    show = d[d.repeat == REPEAT].groupby("method", sort=False)[cols].mean().round(3)
    print(show.to_string(), "\n", json.dumps({k: v for k, v in out.items() if k != "methods"}, indent=1), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "analyse":
        analyse(int(sys.argv[2]))
    else:
        detect(int(sys.argv[2]), 2018 if sys.argv[1] == "dry" else 2019)
