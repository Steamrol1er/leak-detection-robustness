"""Round 16b: would comparing the two meters in series have shown the inlet drift?

Links 1 and 2 are in series, so their difference is only the draw (or a leak) at junction 2. The 24-hour mean of the
difference, against its mean over the 3 reference days, marks a meter fault once it passes 1.1 times the largest value
seen on clean validation scenarios, leaks included. Same splits and damage as round 5.
Run: python scripts/round16_meters.py  ->  results_r16/meters.csv
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
import degradations as D  # noqa: E402
import round12 as R12  # noqa: E402

DAY = 48


def gap(x, norm, a, b, ref):
    d = x[:, a] * norm.std[a] - x[:, b] * norm.std[b]  # m3/h; constant offsets vanish with the reference below
    r = np.convolve(d, np.ones(DAY) / DAY, "valid") - d[:ref].mean()
    return np.abs(r)  # entry i covers steps i .. i + DAY - 1


rows = []
for k in range(5):
    cfg, parts, norm, groups, ref = R12.setup(k)
    a, b = groups["flow"][:2]
    line = 1.1 * max(gap(norm.scenario(s), norm, a, b, ref).max() for s in parts["val"])
    for name, level in (("clean", 0), ("drift_inlet", 2.0)):
        for s in parts["test"]:
            g = gap(D.apply(norm.scenario(s), name, level, s.index, groups, cfg)[0], norm, a, b, ref) > line
            rows.append(dict(split=k, cond=name, scenario=s.index, leak=s.has_leak, line_m3h=line,
                             flagged=bool(g.any()), day=(g.argmax() + DAY) / DAY if g.any() else np.nan))
out = pd.DataFrame(rows)
out.to_csv(os.path.join(ROOT, "results_r16", "meters.csv"), index=False)
print(out.groupby(["cond", "leak"]).agg(n=("flagged", "size"), flagged=("flagged", "mean"), day=("day", "median")))
print(out.groupby("split").line_m3h.first().round(1).tolist())
