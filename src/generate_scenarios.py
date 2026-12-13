"""Generate leak scenarios on the Hanoi network.

Ported from the LeakDB dataset generator (KIOS Research Center,
https://github.com/KIOS-Research/LeakDB), licensed under EUPL-1.2. This file is a
derivative work and is distributed under the same licence.

Changes from the original:
  * runs on any OS and on current WNTR (the original targets Windows and WNTR 0.1)
  * scenarios are 28 days instead of one year, so many independent scenarios exist
    and the train/validation/test split can be made by scenario
  * each scenario has its own random seed, so any single scenario can be rebuilt
  * at most one leak per scenario, starting inside a configurable window
  * output is one compressed .npz per scenario (all nodes and links) plus metadata
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import scipy.io
import wntr
import yaml
from wntr.network.elements import Junction

# Current WNTR exposes leak_area as read-only, but its solver already listens for
# changes to it. A setter lets a time control grow the hole (incipient leaks).
if Junction.leak_area.fset is None:
    Junction.leak_area = property(Junction.leak_area.fget, lambda self, v: setattr(self, "_leak_area", v))

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


# --------------------------------------------------------------------------- demand
def yearly_demand_pattern(rng, base_dir):
    """Port of LeakDB's genDem(): yearly x weekly Fourier pattern plus noise, 30-min steps."""
    week = scipy.io.loadmat(os.path.join(base_dir, "weekPat_30min.mat"))
    year = scipy.io.loadmat(os.path.join(base_dir, "yearOffset_30min.mat"))
    Aw, nw = week["Aw"], int(week["nw"][0][0])
    Ay, ny = year["Ay"], int(year["ny"][0][0])
    days = 365
    k = np.arange(1, days * 48 + 1)

    def fourier(period, n):
        w = 2 * np.pi / period
        cols = [np.ones_like(k, dtype=float)]
        for i in range(1, n + 1):
            cols += [np.sin(i * w * k), np.cos(i * w * k)]
        return np.column_stack(cols)

    unc = 0.1
    AyR = Ay * (1 - unc + 2 * unc * rng.random(Ay.shape))
    AwR = Aw * (1 - unc + 2 * unc * rng.random(Aw.shape))
    year_off = fourier(48 * days, ny) @ AyR
    week_pat = fourier(48 * 7, nw) @ AwR
    noise = rng.normal(0, 0.05, week_pat.shape)
    variation = 0.75 + rng.normal(0, 0.07)
    dem = (year_off + 1) * (week_pat * variation + 1) * (noise + 1)
    return dem[:, 0]


def add_event(wn, rng, ev, steps):
    """Leak-like operational event (no leak): `fire` adds ev["n"] temporary draws at random junctions; `demand` adds
    one permanent new customer at a random junction that follows that junction's own daily pattern.
    `ramp` raises every junction's demand linearly by ev["growth"] over ev["ramp_days"] and keeps it there (a heatwave
    or seasonal rise); `valve` closes ev["n"] pipes for a few hours each, chosen among pipes whose closure leaves every
    junction connected (valve operations). Flows are in m3/h; WNTR works in m3/s."""
    lo, hi = ev["start_days"]
    out = []
    if ev["kind"] == "ramp":
        g, s = float(rng.uniform(*ev["growth"])), int(rng.integers(lo * 48, hi * 48))
        e = min(steps, s + int(round(rng.uniform(*ev["ramp_days"]) * 48)))
        f = 1 + g * np.clip((np.arange(steps) - s) / (e - s), 0, 1)
        for j in wn.junction_name_list:
            p = wn.get_pattern(wn.get_node(j).demand_timeseries_list[0].pattern_name)
            p.multipliers = (np.array(p.multipliers) * f).tolist()
        return [dict(growth=g, start_step=s, end_step=e)]
    if ev["kind"] == "valve":
        import networkx as nx
        from wntr.network import LinkStatus
        from wntr.network.controls import Control, ControlAction, SimTimeCondition
        bridges = {frozenset(b) for b in nx.bridges(nx.Graph(wn.to_graph().to_undirected()))}
        ok = [l for l in wn.pipe_name_list
              if frozenset((wn.get_link(l).start_node_name, wn.get_link(l).end_node_name)) not in bridges]
        for i in range(ev["n"]):
            l = str(rng.choice(ok))
            s = int(rng.integers(lo * 48, hi * 48))
            e = min(steps - 1, s + int(round(rng.uniform(*ev["hours"]) * 2)))
            pipe = wn.get_link(l)
            for t, st in ((s, LinkStatus.Closed), (e, LinkStatus.Open)):
                wn.add_control(f"valve_{i}_{t}", Control(SimTimeCondition(wn, "=", t * 1800), ControlAction(pipe, "status", st)))
            out.append(dict(pipe=l, start_step=s, end_step=e))
        return out
    for i in range(ev["n"] if ev["kind"] == "fire" else 1):
        j = str(rng.choice(wn.junction_name_list))
        q = float(rng.uniform(*ev["flow_m3h"]))
        s = int(rng.integers(lo * 48, hi * 48))
        node = wn.get_node(j)
        if ev["kind"] == "fire":
            e = min(steps, s + int(round(rng.uniform(*ev["hours"]) * 2)))
            pat = np.zeros(steps); pat[s:e] = 1
        else:
            e = steps
            own = np.array(wn.get_pattern(node.demand_timeseries_list[0].pattern_name).multipliers)
            pat = np.where(np.arange(steps) >= s, own / own.mean(), 0.0)
        wn.add_pattern(f"EV_{i}", pat.tolist())
        node.add_demand(q / 3600, f"EV_{i}")
        out.append(dict(node=j, flow_m3h=q, start_step=s, end_step=e))
    return out


# --------------------------------------------------------------------------- scenario
def build_scenario(idx, cfg):
    g = cfg["generation"]
    steps = int(g["days"] * 24 * 60 / g["step_minutes"])
    dt = g["step_minutes"] * 60
    base_dir = os.path.join(ROOT, os.path.dirname(g["base_inp"]))

    for attempt in range(20):
        rng = np.random.default_rng([cfg["seed"], idx, attempt])
        wn = wntr.network.WaterNetworkModel(os.path.join(ROOT, g["base_inp"]))
        wn.options.time.duration = (steps - 1) * dt
        for key in ("hydraulic_timestep", "report_timestep", "pattern_timestep"):
            setattr(wn.options.time, key, dt)
        wn.options.time.quality_timestep = 0
        wn.options.hydraulic.demand_model = "PDD"
        wn.options.hydraulic.required_pressure = g["required_pressure_m"]
        wn.options.hydraulic.minimum_pressure = g["minimum_pressure_m"]

        levels = np.array(g["uncertainty_levels"])
        u_len, u_dia, u_rough, u_dem = rng.choice(levels, 4)

        # demands: a random 28-day slice of a fresh yearly pattern for every junction
        start = int(rng.integers(0, 365 * 48 - steps))
        for j in wn.junction_name_list:
            node = wn.get_node(j)
            ts = node.demand_timeseries_list[0]
            ts.base_value *= 1 + u_dem * (2 * rng.random() - 1)
            pat = yearly_demand_pattern(rng, base_dir)[start:start + steps]
            name = "P_" + j
            if name in wn.pattern_name_list:
                wn.get_pattern(name).multipliers = pat.tolist()
            else:
                wn.add_pattern(name, pat.tolist())
            ts.pattern_name = name

        # optional day-to-day demand variation shared by the whole network (weather, holidays): one factor per calendar
        # day, from its own stream so that the leak, pipes and patterns stay those of the scenario without it
        cv = g.get("daily_demand_cv", 0)
        if cv:
            z = np.random.default_rng([cfg["seed"], idx, 997]).normal(size=steps // 48 + 2).clip(-3, 3)
            day = (start + np.arange(steps)) // 48 - start // 48
            for j in wn.junction_name_list:
                p = wn.get_pattern("P_" + j)
                p.multipliers = (np.array(p.multipliers) * (1 + cv * z[day])).tolist()

        # pipe parameter uncertainty, as in LeakDB
        for l in wn.pipe_name_list:
            p = wn.get_link(l)
            p.length *= 1 + u_len * (2 * rng.random() - 1)
            p.diameter *= 1 + u_dia * (2 * rng.random() - 1)
            p.roughness *= 1 + u_rough * (2 * rng.random() - 1)

        labels = np.zeros(steps, dtype=np.int8)
        leak = None
        # The leak is drawn from its own stream, independent of `attempt`, so a redraw
        # after a solver failure changes the hydraulics but never the leak itself.
        lrng = np.random.default_rng([cfg["seed"], idx, 999])
        has_leak = lrng.random() < g["leak_probability"]
        # optional: leaks and the pressure check only at junctions with demand (second network, whose pump and tank
        # connections have no customers and little pressure)
        served = [j for j in wn.junction_name_list if not g.get("demand_junctions_only") or wn.get_node(j).base_demand > 0]
        node_name = str(lrng.choice(served))
        lo, hi = g["leak_onset_days"]
        onset = int(lrng.integers(lo * 48, hi * 48))
        ltype = str(lrng.choice(g["leak_types"]))
        diam = float(lrng.uniform(*g["leak_diameter_m"]))
        peak_draw = lrng.random()
        if has_leak:
            area = np.pi * (diam / 2) ** 2
            node = wn.get_node(node_name)
            if ltype == "abrupt":
                node.add_leak(wn, area=area, start_time=onset * dt, end_time=steps * dt * 2)
                peak = onset
            else:
                # incipient: hole grows linearly from almost nothing to full size at `peak`
                peak = onset + 1 + int(peak_draw * (steps - onset - 2))
                upd = int(g["incipient_update_hours"] * 2)
                grow_steps = list(range(onset, peak + 1, upd))
                node.add_leak(wn, area=area / len(grow_steps), start_time=onset * dt,
                              end_time=steps * dt * 2)
                for n, s in enumerate(grow_steps[1:], start=2):
                    cond = wntr.network.controls.SimTimeCondition(wn, "=", s * dt)
                    act = wntr.network.controls.ControlAction(node, "leak_area", area * n / len(grow_steps))
                    wn.add_control(f"grow_{s}", wntr.network.controls.Control(cond, act))
            labels[onset:] = 1
            leak = dict(node=node_name, type=ltype, diameter_m=diam, area_m2=area,
                        onset_step=onset, peak_step=peak)
        # optional leak-like event, from its own stream so redraws keep it fixed; pipe closures are redrawn too, since
        # some closures in this pressure-critical network leave a junction with no positive pressure
        ev = g.get("event")
        event = add_event(wn, np.random.default_rng([cfg["seed"], idx, 998] + ([attempt] if ev["kind"] == "valve" else [])),
                          ev, steps) if ev else None

        try:
            res = wntr.sim.WNTRSimulator(wn).run_sim()
        except Exception as exc:  # solver failure: redraw, as LeakDB does
            print(f"scenario {idx} attempt {attempt}: solver failed ({exc}); redrawing", flush=True)
            continue
        pres = res.node["pressure"][wn.junction_name_list].to_numpy()[:steps]
        if pres.shape[0] < steps or not (pres[:, [j in served for j in wn.junction_name_list]] > 0).all():
            print(f"scenario {idx} attempt {attempt}: non-positive pressure; redrawing", flush=True)
            continue

        out = os.path.join(ROOT, g["out_dir"])
        np.savez_compressed(
            os.path.join(out, f"scenario_{idx:04d}.npz"),
            pressure=pres.astype(np.float32),
            flow=res.link["flowrate"][wn.link_name_list].to_numpy()[:steps].astype(np.float32) * 3600,
            labels=labels,
        )
        meta = dict(index=idx, attempt=attempt, steps=steps, step_minutes=g["step_minutes"],
                    nodes=wn.junction_name_list, links=wn.link_name_list,
                    pattern_start_step=start,
                    uncertainty=dict(length=u_len, diameter=u_dia, roughness=u_rough, base_demand=u_dem),
                    leak=leak, event=event)
        with open(os.path.join(out, f"scenario_{idx:04d}.json"), "w") as f:
            json.dump(meta, f, indent=1, default=float)
        return idx
    raise RuntimeError(f"scenario {idx}: no valid draw after 20 attempts")


def _work(args):
    idx, cfg = args
    t = time.time()
    build_scenario(idx, cfg)
    return idx, time.time() - t


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=os.path.join(ROOT, "configs/default.yaml"))
    ap.add_argument("--n", type=int, help="override number of scenarios")
    ap.add_argument("--days", type=int, help="override scenario length")
    ap.add_argument("--out", help="override output folder")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    if args.n:
        cfg["generation"]["n_scenarios"] = args.n
    if args.days:
        cfg["generation"]["days"] = args.days
        lo, hi = cfg["generation"]["leak_onset_days"]
        cfg["generation"]["leak_onset_days"] = [min(lo, max(4, args.days // 3)), min(hi, args.days - 2)]
    if args.out:
        cfg["generation"]["out_dir"] = args.out
    out = os.path.join(ROOT, cfg["generation"]["out_dir"])
    os.makedirs(out, exist_ok=True)

    todo = [i for i in range(cfg["generation"]["n_scenarios"])
            if not os.path.exists(os.path.join(out, f"scenario_{i:04d}.json"))]
    print(f"{len(todo)} scenarios to generate in {out}", flush=True)
    t0 = time.time()
    with mp.Pool(cfg["generation"]["workers"]) as pool:
        for n, (idx, sec) in enumerate(pool.imap_unordered(_work, [(i, cfg) for i in todo]), 1):
            print(f"[{n}/{len(todo)}] scenario {idx} in {sec:.1f}s", flush=True)
    with open(os.path.join(out, "generation_config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
