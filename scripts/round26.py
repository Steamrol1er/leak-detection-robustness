"""Round 26: round 25 (BattLeDIM) again, with labels that follow every running leak. Exploratory.

Round 25 counted a window as positive only if a leak that STARTED inside the segment was running. A slow leak that started before the
segment and was still growing was background, so an alarm on its growth was scored as false. That was named as the run's main weakness.

The one change here. A window is positive if a leak is running at its last step that started, or was still growing, after the
segment's first week: its peakTime in the benchmark's own leak schedule (dataset_configuration.yaml) is later than the end of the
reference week. A leak that had reached its full size by then stays background, because every method here measures change against
that week and a constant leak is not a change. Old growing leaks therefore make windows positive from day 7 of the segment on.
"Any leak running at all" was not used as the label: in 2018 a leak is running in every half-hour from the first leak on, so it
would make every window positive. The rule was chosen on the 2018 schedule and labels only.

What the new label does to 2018 (python scripts/round26.py describe). Slow leaks grow almost without a break from late January to
mid-October, so 134 of the 187 eligible segments are positive from day 7 to their end, and the only leak-free segments start between
27 October and 4 December. Round 25's validation block (March to May) then holds no leak-free segment, which CUSUM needs for its
calibration and the thresholds need for their false alarms. So a second validation block is added, the segments inside 29 November
to 31 December 2018 (six leak-free segments), which leaves six leak-free segments for training. Training: 99 segments, 93 with a
positive, 67% of steps positive. Validation: 45 segments, 39 with a positive, 65% of steps positive. In round 25 the shares were 27%
and 22%. Outside the six leak-free segments, the only negative windows in training are those of reference weeks and of the days
before a new leak. This split was fixed on 2018 alone. It is a weak training set and the labels make it so.

Everything else is round 25, imported unchanged: the same segments (dropped if a leak starts or is repaired in the first week),
sensors, methods, seeds, damage, thresholds, scoring and analysis. Models are trained again, because the training labels change.

Status. This run was designed AFTER round 25's 2019 results had been seen, so nothing here is pre-specified. The same three
comparisons are reported (robust - standard, robust - weekday_night, robust - boosted_damaged) with the same rough intervals, as a
check of how far round 25's result depended on its labels. Reported whatever it shows.

Run: python scripts/round26.py describe       2018 only: how the labels change
     python scripts/round26.py run <seed>     ->  results_r26/seed_<seed>.csv, segs_seed_<seed>.csv
     python scripts/round26.py analyse        ->  results_r26/summary.json
"""
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import round25 as R  # noqa: E402

R.OUT, OLD = os.path.join(R.ROOT, "results_r26"), R.segments
VAL2 = "2018-11-29"  # the second validation block runs from here to the end of 2018
DAY, DAYS, REF = R.DAY, R.DAYS, R.REF
PEAK = {m[0]: pd.Timestamp(m[1]) for m in re.findall(r"- (p\d+),[^,]+,[^,]+,[^,]+, \w+, ([\d: -]+)",
                                                     open(os.path.join(R.RAW, "dataset_configuration.yaml"), encoding="utf-8").read())}
assert len(PEAK) == 33, "one schedule line per leak, and no pipe leaks twice"


def segments(year, start=None, stop=None):
    """round25.segments with the new label; the lines marked 'new' are the only difference."""
    p = R.read(year, "SCADA_Pressures").resample("30min").mean()
    f = R.read(year, "SCADA_Flows").resample("30min").mean()
    level = R.read(year, "SCADA_Levels").T1.resample("30min").first()
    leak = R.read(year, "Leakages").resample("30min").mean()
    assert len(p) == len(f) == len(level) == len(leak) == 365 * DAY and not p.isna().any(axis=None) and not f.isna().any(axis=None)
    stored = (level.shift(-1) - level).fillna(0) * R.TANK_AREA / 0.5
    flow = np.c_[f.p227 + f.p235 - f.PUMP_1, f.PUMP_1 - stored]
    peak_time = np.array([PEAK[c] for c in leak.columns], dtype="datetime64[ns]")  # new
    on, lo = leak.to_numpy() > 0, 0 if start is None else p.index.get_loc(pd.Timestamp(start))
    hi, out = len(p) if stop is None else p.index.get_loc(pd.Timestamp(stop)), []
    for a in range(lo, hi - DAYS * DAY + 1, DAY):
        w = on[a:a + DAYS * DAY]
        first = w[:REF * DAY]
        if (first.any(0) != first.all(0)).any():  # a leak starts or is repaired in the reference week
            continue
        each = w & (peak_time > p.index[a + REF * DAY].to_datetime64())  # new: started or still growing after the reference week
        each[:REF * DAY] = False  # new
        labels, live = each.any(1), each.any(0)
        name = leak.columns[live][each[:, live].argmax(0).argmin()] if live.any() else None  # the first leak to count
        peak = float(leak[name].iloc[a:a + DAYS * DAY].max()) if name else 0.0
        old = (~first[0] & w.any(0))  # round 25's label, for the self-check
        assert labels[w[:, old].any(1)].all() and not labels[:REF * DAY].any(), "the new label contains round 25's"
        out.append(R.Seg((p.index[a] - pd.Timestamp("2018-01-01")).days, str(p.index[a].date()), p.to_numpy()[a:a + DAYS * DAY],
                         flow[a:a + DAYS * DAY], labels, name, peak))
    return out


def split(year, start=None, stop=None):
    """What round25.worker gets: its three calls for 2018, with the second validation block cut out of training."""
    if year == 2018 and (start, stop) == R.VAL:
        return segments(year, start, stop) + segments(year, VAL2, None)
    if year == 2018 and start == R.VAL[1] and stop is None:
        return segments(year, start, VAL2)
    return segments(year, start, stop)


def describe():
    old = {"train": OLD(2018, None, R.VAL[0]) + OLD(2018, R.VAL[1], None), "val": OLD(2018, *R.VAL)}
    new = {"train": split(2018, None, R.VAL[0]) + split(2018, R.VAL[1], None), "val": split(2018, *R.VAL)}
    for k in old:
        for tag, g in (("round 25", old[k]), ("round 26", new[k])):
            print(k, tag, "segments", len(g), "| with a positive", sum(s.has_leak for s in g), "| leak-free", sum(not s.has_leak for s in g),
                  "| share of positive steps", round(float(np.mean([s.labels.mean() for s in g])), 3))
    a, b = {s.index: s for s in OLD(2018)}, {s.index: s for s in segments(2018)}
    assert a.keys() == b.keys()
    print("2018 segments:", len(a), "| labels changed in", sum(b[i].labels.sum() > a[i].labels.sum() for i in a),
          "| positive from day 7 to the end:", sum(b[i].labels[REF * DAY:].all() for i in a))
    leak = R.read(2018, "Leakages")
    print("2018 half-hours with any leak running, from the first leak on:", round(float((leak.to_numpy() > 0).any(1)[leak.to_numpy().any(1).argmax():].mean()), 3))


R.segments = split  # round25.worker and round25.analyse look these up when called

if __name__ == "__main__":
    if sys.argv[1] == "describe":
        describe()
    elif sys.argv[1] == "analyse":
        R.analyse()
    else:
        R.worker(int(sys.argv[2]) if len(sys.argv) > 2 else 0, smoke=sys.argv[1] == "smoke")
