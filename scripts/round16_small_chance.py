"""Are small leaks detected more often than false alarms alone would produce? (five splits, no training)

Event recall counts any alarm that starts after the onset, so a method with false alarms "detects" some leaks by chance.
Chance recall is the same count in the leak-free small-leak scenarios, with every real onset laid over each of them.
The 60 scenarios are the same for every split, so the 95% intervals resample splits and scenarios (2,000 draws).
Run: python scripts/round16_small_chance.py  ->  results_r16/small_chance.json
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
import data  # noqa: E402
import round12 as R12  # noqa: E402
import rule_baseline as RB  # noqa: E402
from metrics import event_metrics  # noqa: E402


def hit(p, ends, onset):  # p already has its threshold subtracted
    return event_metrics([(p, ends, onset, 2)], 0.0, 3, 0.5)["event_recall"]


real, chance = {}, {}  # method -> [split] -> leak scenarios; leak-free scenarios x onsets
for k in range(5):
    z = np.load(os.path.join(ROOT, "results_r6", f"robust_split_{k}.npz"), allow_pickle=True)
    ends, on = z["ends"], z["small_onset"].astype(int)
    cfg, parts, norm, groups, _ = R12.setup(k)
    scen = data.load_scenarios(cfg, os.path.join(ROOT, "data/scenarios_small"))
    assert [(-1 if s.onset is None else s.onset) for s in scen] == on.tolist()
    fn, thr = RB.fit_rule(cfg, norm, groups, "weekday_night", parts["val"])
    x = [norm.scenario(s) for s in scen]
    P = {"detector": z["small/clean:0|raw"] - float(z["thr_clean"]), "night": z["small/clean:0|rule"] - float(z["rule_thr"]),
         "weekday": np.array([fn(s, v, np.ones_like(v))[0] for s, v in zip(scen, x)]) - thr}
    P["either"] = np.maximum(P["detector"], P["night"])
    for name in ("small", "burst_control"):
        s7 = np.load(os.path.join(ROOT, "results_r7", f"{name}_split_{k}.npz"), allow_pickle=True)
        P["trained_" + name] = s7["small/clean:0|p"] - float(s7["thr_clean"])
    leak, free = np.where(on >= 0)[0], np.where(on < 0)[0]
    for m, p in P.items():
        real.setdefault(m, []).append([hit(p[i], ends, on[i]) for i in leak])
        chance.setdefault(m, []).append([[hit(p[f], ends, on[i]) for i in leak] for f in free])

rng, out = np.random.default_rng(0), {}
nl, nf = len(leak), len(free)
draws = [(rng.integers(5, size=5), rng.integers(nl, size=nl), rng.integers(nf, size=nf)) for _ in range(2000)]
for m in real:
    r, c = np.array(real[m], float), np.array(chance[m], float)
    b = [r[s][:, i].mean() - c[s][:, f][:, :, i].mean() for s, i, f in draws]
    out[m] = dict(recall=r.mean(), chance=c.mean(), diff=r.mean() - c.mean(), lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5))
    print(m, {a: round(float(v), 3) for a, v in out[m].items()})
with open(os.path.join(ROOT, "results_r16", "small_chance.json"), "w") as f:
    json.dump(out, f, indent=1)
