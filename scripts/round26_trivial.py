"""Two rules that look at no reading, scored on the 2019 BattLeDIM test windows under the labels of
rounds 25 and 26: an alarm on every window, and an alarm on every window that ends after the
reference week. Written after both runs were analysed. Writes results_r26/trivial_rules.json.

    python -I scripts/round26_trivial.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import round26 as R26  # noqa: E402

out = {}
for tag, fn in (("round25", R26.OLD), ("round26", R26.segments)):
    g = fn(2019)
    # windows are 48 steps, scored every second step, labelled by their last step (as scenario_windows)
    y = np.concatenate([s.labels[47::2].astype(bool) for s in g])
    late = np.concatenate([(np.arange(len(s.labels)) >= R26.REF * R26.DAY)[47::2] for s in g])
    out[tag] = {"segments": len(g), "leak_free_segments": sum(not s.has_leak for s in g), "positive_window_share": round(float(y.mean()), 4),
                "positive_share_after_reference_week": round(float(y[late].mean()), 4),
                "f1_always": round(float(2 * y.sum() / (y.sum() + len(y))), 4),
                "f1_after_reference_week": round(float(2 * (y & late).sum() / (y.sum() + late.sum())), 4)}
    saved = json.load(open(os.path.join(R26.R.ROOT, "results_r" + tag[-2:], "summary.json")))["test_set"]["positive_window_share"]
    assert abs(saved - out[tag]["positive_window_share"]) < 1e-3, (tag, saved)  # same windows as the run scored
json.dump(out, open(os.path.join(R26.R.OUT, "trivial_rules.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
