"""Round 30: round 29's locator again, on a hydraulic model calibrated to the 2018 readings.

Round 29 located leaks by matching pressure changes with signatures from the benchmark's nominal model, run as it stands for one
day. On 2019 it was right in 10 of 56 answers, and in 25 it named a pipe in another pressure zone. Here the model is calibrated
first. The matching rule, the detection times and the scoring are round 29's and round 28's, imported unchanged.

What "calibrated" means here. Everything is taken from the 2018 readings; no 2019 reading and no leak file is used.
  Boundaries  the model is solved as snapshots, with the level of tank T1 set to the measured level and the pump open or closed
              as the pump's flow meter shows. In round 29 the tank drained freely for a day, so a leak in the upper zone seemed to
              lower pressures there by up to 0.9 m, which no real leak does while the pump refills the tank.
  Demands     in each snapshot the nominal demands of the two lower zones are scaled so that they sum to the measured inflow
              (p227 + p235 - PUMP_1), and those of the upper zone so that they sum to the pump's flow minus the water stored in the
              tank. The nominal weekly pattern still decides how demand is spread between junctions.
  Roughness   four multipliers of the Hazen-Williams coefficient (pipes with C = 120; C = 140 up to 100 mm; C = 140 above
              100 mm; all pipes of the upper zone), each between 0.7 and 1.3, fitted by least squares to the 33 measured pressures
              at 28 half-hours of 1 to 7 January 2018, the only week before the first leak. 28 other half-hours of that week
              check the fit.
  Signatures  for each of the 782 junctions, 10 m3/h of extra outflow in four snapshots (03:00, 09:00, 15:00, 21:00) with the
              mean 2018 demand, tank level and pump state of that time of day; the mean change in pressure is the signature.
  Readings    for the three sensors of the upper zone the measured tank level is subtracted from the pressure before the change
              over 21 days is taken, since the model treats that level as known.
  The locator then is round 29's with its chosen settings (21 days, demand pattern removed). Nothing is selected here: `dev`
  reports the calibrated model on the 2018 questions, and the same model with the nominal roughness, to show what each step did.

Status. Exploratory. The tank was fixed because of how round 29 failed on 2019, so this design has seen that failure, and 2019 has
now been located three times. This file was committed before any 2019 detection was located with the calibrated model. The
reading is the one fixed in round 28: a method is worth having only if it scores above zero and above both blanket lists.

Run: python scripts/round30.py night              every step below in order, each with its own log in results_r30/; 2019 is
                                                   located only if this file is committed and pushed unchanged
     python scripts/round30.py calibrate          ->  results_r30/calibration.json
     python scripts/round30.py signatures [nominal]  ->  results_r30/signatures.npz (or nominal/signatures.npz)
     python scripts/round30.py dev [nominal]      2018 only
     python scripts/round30.py analyse <year>     ->  results_r30/summary_<year>.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import round29 as N  # noqa: E402

Q, R, DAY = N.Q, N.R, N.DAY
OUT = os.path.join(R.ROOT, "results_r30")
UPPER = ["n1", "n4", "n31"]  # the pressure sensors of the zone fed from tank T1
HOURS = (3, 9, 15, 21)
OLD_LOAD = Q.load


def load(years):
    """round28.load with the tank level taken off the pressures of the upper zone."""
    p, flow, leak = OLD_LOAD(years)
    level = pd.concat([R.read(y, "SCADA_Levels") for y in years]).T1.resample("30min").mean()
    p = p.copy()
    p[UPPER] = p[UPPER].sub(level, axis=0)
    return p, flow, leak


class Model:
    """L-TOWN.inp solved as snapshots with measured boundaries and demands."""

    def __init__(self):
        import networkx as nx
        import wntr
        self.wntr, self.wn = wntr, wntr.network.WaterNetworkModel(os.path.join(R.RAW, "L-TOWN.inp"))
        wn, o = self.wn, self.wn.options
        o.time.duration, o.hydraulic.accuracy, o.hydraulic.trials = 0, 1e-4, 200
        for name in list(wn.control_name_list):  # the pump follows its flow meter, not the tank rules
            wn.remove_control(name)
        wn.add_pattern("one", [1.0])
        G = nx.Graph()
        G.add_edges_from((q.start_node_name, q.end_node_name) for _, q in wn.pipes())
        upper = nx.node_connected_component(G, "T1")
        assert all(s in upper for s in UPPER) and "n54" not in upper
        self.zone = {n: n in upper for n in wn.junction_name_list}  # True = upper zone
        self.base = {n: [d.base_value for d in wn.get_node(n).demand_timeseries_list] for n in wn.junction_name_list}
        self.rough = {n: q.roughness for n, q in wn.pipes()}
        self.group = {n: 3 if q.start_node_name in upper or q.end_node_name in upper else 0 if q.roughness < 130 else 1 if q.diameter <= 0.1001 else 2
                      for n, q in wn.pipes()}
        os.makedirs(os.path.join(OUT, "tmp"), exist_ok=True)

    def nominal(self, sec):
        """Nominal demand (m3/h) of the lower zones and of the upper zone at this second of the week."""
        tot = [0.0, 0.0]
        for n, z in self.zone.items():
            for d, b in zip(self.wn.get_node(n).demand_timeseries_list, self.base[n]):
                mult = [1.0] if d.pattern_name is None else self.wn.get_pattern(d.pattern_name).multipliers
                m = mult[(sec // 300) % len(mult)]
                tot[z] += b * m * 3600
        return tot

    def set(self, sec, lower, upper, level, pump_on, theta=None):
        """Boundary and demands of one snapshot; theta = the four roughness multipliers."""
        wn = self.wn
        wn.options.time.pattern_start = int(sec)
        nom = self.nominal(int(sec))
        scale = (max(lower, 0.0) / nom[0], max(upper, 0.0) / nom[1])
        for n, z in self.zone.items():
            for d, b in zip(wn.get_node(n).demand_timeseries_list, self.base[n]):
                d.base_value = b * scale[z]
        wn.get_node("T1").init_level = float(level)
        wn.get_link("PUMP_1").initial_status = self.wntr.network.LinkStatus.Open if pump_on else self.wntr.network.LinkStatus.Closed
        if theta is not None:
            for n, q in wn.pipes():
                q.roughness = self.rough[n] * theta[self.group[n]]

    def run(self, sensors):
        got = self.wntr.sim.EpanetSimulator(self.wn).run_sim(file_prefix=os.path.join(OUT, "tmp", "snap"))
        return got.node["pressure"][list(sensors)].to_numpy(float)[0]


def readings():
    """2018 at 30 minutes: pressures, the demand of the lower zones and of the upper zone (m3/h), tank level, pump flow."""
    p, flow, _ = OLD_LOAD([2018])
    level = R.read(2018, "SCADA_Levels").T1.resample("30min").mean()
    pump = R.read(2018, "SCADA_Flows").PUMP_1.resample("30min").mean()
    upper = pd.Series(flow[:, 1]).rolling(5, center=True, min_periods=1).mean().to_numpy()  # the level is read to 1 cm, so smooth 2.5 h
    return p, flow[:, 0], upper, level.to_numpy(), pump.to_numpy()


def calibrate():
    from scipy.optimize import least_squares
    p, lower, upper, level, pump = readings()
    M, P = Model(), p.to_numpy()
    fit, check = np.arange(0, 7 * DAY, 12), np.arange(6, 7 * DAY, 12)  # 28 half-hours each, 1 to 7 January 2018

    def errors(theta, steps):
        out = []
        for t in steps:
            M.set(t * 1800, lower[t], upper[t], level[t], pump[t] > 1.0, theta)
            out.append(M.run(p.columns) - P[t])
        return np.array(out)

    rms = lambda e: round(float(np.sqrt((e ** 2).mean())), 4)  # noqa: E731
    one = np.ones(4)
    before = {"fit": rms(errors(one, fit)), "check": rms(errors(one, check))}
    got = least_squares(lambda th: errors(th, fit).ravel(), one, bounds=(0.7, 1.3), diff_step=0.03, max_nfev=15)
    e = errors(got.x, check)
    out = {"theta": got.x.round(4).tolist(), "groups": ["C=120", "C=140 up to 100 mm", "C=140 above 100 mm", "upper zone"],
           "rms_m_nominal": before, "rms_m_calibrated": {"fit": rms(errors(got.x, fit)), "check": rms(e)},
           "bias_m_by_sensor_check": dict(zip(p.columns, e.mean(0).round(3).tolist())), "evaluations": int(got.nfev)}
    json.dump(out, open(os.path.join(OUT, "calibration.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "bias_m_by_sensor_check"}), flush=True)


def signatures(nominal=False):
    """Signatures from the snapshots; saved in the form round29.signatures reads."""
    p, lower, upper, level, pump = readings()
    M = Model()
    theta = None if nominal else np.array(json.load(open(os.path.join(OUT, "calibration.json")))["theta"])
    hour = (np.arange(len(lower)) % DAY) // 2
    S, dem = 0.0, 0.0
    for h in HOURS:  # the mean state of 2018 at this time of day; Monday's nominal pattern spreads the demand
        k = hour == h
        state = (h * 3600, lower[k].mean(), upper[k].mean(), level[k].mean(), (pump[k] > 1.0).mean() >= 0.5)
        M.set(*state, theta)
        base, rows = M.run(p.columns), []
        for n in M.wn.junction_name_list:
            j = M.wn.get_node(n)
            j.add_demand(N.LEAK / 3600, "one")
            rows.append(M.run(p.columns) - base)
            del j.demand_timeseries_list[-1]
        M.set(state[0], 1.05 * state[1], 1.05 * state[2], *state[3:], theta)
        S, dem = S + np.array(rows) / len(HOURS), dem + (M.run(p.columns) - base) / len(HOURS)
        print("hour", h, "state", np.round(state[1:4], 2).tolist(), "pump on", bool(state[4]), flush=True)
    folder = os.path.join(OUT, "nominal") if nominal else OUT
    os.makedirs(folder, exist_ok=True)
    np.savez(os.path.join(folder, "signatures.npz"), nodes=M.wn.junction_name_list, S=S, demand=dem, sensors=list(p.columns))
    print(S.shape, "largest drop per junction, quantiles m:", np.quantile(-S.min(1), [0, .1, .5, .9, 1]).round(3).tolist(), flush=True)


def night():
    """The whole round, one step after another; stops at the first step that fails."""
    import subprocess
    me = os.path.abspath(__file__)
    git = lambda *a: subprocess.run(["git", "-C", R.ROOT, *a], capture_output=True, text=True).stdout.strip()  # noqa: E731
    steps = [["signatures"], ["signatures", "nominal"], ["dev"], ["dev", "nominal"], ["analyse", "2018"], ["analyse", "2019"]]
    if os.path.exists(os.path.join(OUT, "calibration.json")):
        print("calibration.json is there: kept", flush=True)
    else:
        steps.insert(0, ["calibrate"])
    for step in steps:
        if step[-1] == "2019":  # the plan must be on record before 2019 is located with it
            rel = "scripts/round30.py"
            if not git("ls-files", rel) or git("status", "--porcelain", rel) or git("rev-parse", "HEAD") != git("rev-parse", "origin/main"):
                print("2019 NOT run: commit and push scripts/round30.py first, then run `python scripts/round30.py analyse 2019`", flush=True)
                return
        log = os.path.join(OUT, "_".join(step) + ".log")
        code = subprocess.run([sys.executable, "-I", me, *step], stdout=open(log, "w"), stderr=subprocess.STDOUT,
                              env={**os.environ, "PYTHONIOENCODING": "utf-8"}).returncode
        print(" ".join(step), "exit", code, "->", log, flush=True)
        if code:
            return
    print("night run finished", flush=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    nominal = sys.argv[-1] == "nominal"
    if sys.argv[1] == "night":
        night()
    elif sys.argv[1] == "calibrate":
        calibrate()
    elif sys.argv[1] == "signatures":
        signatures(nominal)
    else:  # round 29's code with this round's signatures and readings
        N.OUT, Q.load = (os.path.join(OUT, "nominal") if nominal else OUT), load
        assert os.path.exists(os.path.join(N.OUT, "signatures.npz")), "run `signatures` first: round 29 would build its own"
        N.dev() if sys.argv[1] == "dev" else N.analyse(int(sys.argv[2]))
