"""Round 31 (exploratory, 21 December 2026): the step error on the inlet meter, at fixed false-alarm budgets.

Round 27 put its 2% and 5% step error on a random one of the three flow meters. The night rule and the CUSUM chart read only the
inlet meter, so they met the error about one time in three and the learned methods met it every time. Here the same error is put on
the inlet meter in every test scenario ("offset_inlet" in round19.physical), so every method is exposed.

Nothing else changes and nothing is selected. The ten scenario sets, the tuned settings and the thresholds are round 27's: the
networks are loaded from results_r27/models, and the trees, the rule and the chart are refitted with the same seeds. The clean and
random-meter conditions are run again, and each worker compares them with round 27's rows as a check that the methods are the same.
Reported per condition: AUPRC, F1, and leaks found, delay and false alarms a year at budgets of 4 and 12 a year.

  python -I scripts/round31.py run     # on half the logical cores
  python -I scripts/round31.py         # analyse
"""
import ctypes
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import round27 as R  # noqa: E402

Resid = R.Resid  # the saved networks were pickled while round 27 ran as __main__
OLD = R.OUT
OUT = R.OUT = os.path.join(R.ROOT, "results_r31")
CONDS = [("offset_flow", 2), ("offset_flow", 5), ("offset_inlet", 2), ("offset_inlet", 5)]
COLS = ["auprc", "f1"] + [f"{a}_{b}" for b in R.BUDGETS for a in ("found", "delay_h", "false_alarms")]


def load(folder, pct, r):
    d = pd.read_csv(os.path.join(folder, f"d{pct}_set_{r}.csv"))
    return d.assign(cond=d.degradation + ":" + d.level.astype(str).str.replace(r"\.0$", "", regex=True))


def worker(pct, r):
    import degradations as D
    D.conditions = lambda cfg: [("clean", 0)]  # round 27's worker then runs clean plus R22.PHYS
    R.R22.PHYS = CONDS
    R.worker(pct, r)
    both = load(OUT, pct, r).merge(load(OLD, pct, r), on=["method", "cond"], suffixes=("", "_r27"))
    assert sorted(both.cond.unique()) == ["clean:0", "offset_flow:2", "offset_flow:5"], both.cond.unique()
    gap = {c: float((both[c] - both[c + "_r27"]).abs().max()) for c in ("auprc", "f1", "found_4", "false_alarms_4")}
    print("largest difference from round 27 on the shared conditions:", gap, flush=True)
    assert gap["auprc"] < 0.005 and gap["f1"] < 0.01, gap  # the same models and thresholds, up to refitting noise


def run():
    half = max(1, os.cpu_count() // 2)
    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype, k.SetProcessAffinityMask.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_size_t]
    assert k.SetProcessAffinityMask(k.GetCurrentProcess(), (1 << half) - 1)  # the workers inherit it: half the logical cores
    os.makedirs(OUT, exist_ok=True)
    if not os.path.exists(os.path.join(OUT, "models")):
        shutil.copytree(os.path.join(OLD, "models"), os.path.join(OUT, "models"))
    sha = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
    open(os.path.join(OUT, "plan_hash.txt"), "a").write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} round31.py sha256 {sha}\n")
    env = {**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "PYTHONIOENCODING": "utf-8"}

    def one(a):
        if os.path.exists(os.path.join(OUT, f"d{a[0]}_set_{a[1]}.csv")):
            return 0
        with open(os.path.join(OUT, f"d{a[0]}_set_{a[1]}.log"), "a") as log:
            code = subprocess.call([sys.executable, "-I", os.path.abspath(__file__), "worker", str(a[0]), str(a[1])], cwd=R.ROOT, env=env,
                                   stdout=log, stderr=subprocess.STDOUT)
        print(a, "exit", code, flush=True)
        return code

    with ThreadPoolExecutor(max(1, half // 2)) as pool:
        codes = list(pool.map(one, [(pct, r) for pct in R.PCTS for r in R.SETS]))
    if any(codes):
        sys.exit(f"FAILED: {sum(c != 0 for c in codes)}")
    analyse()


def analyse():
    out = {}
    for pct in R.PCTS:
        d = pd.concat([load(OUT, pct, r) for r in R.SETS], ignore_index=True)
        assert d.groupby(["method", "cond"]).set.nunique().eq(len(R.SETS)).all()
        per = {c: d.pivot_table(index=["method", "set"], columns="cond", values=c) for c in COLS}
        o = {"mean": {g: {c: per[c][g].groupby("method").mean().round(4).to_dict() for c in COLS} for g in sorted(d.cond.unique())}}
        fa = per["false_alarms_4"].unstack("set")  # columns (cond, set)
        o["false_alarms_4_difference"] = {g: {f"{a} minus {b}": R.R22.ci((fa[g].loc[a] - fa[g].loc[b]).to_numpy())
                                              for a, b in R.PAIRS + [("cusum", "rule")]} for g in sorted(d.cond.unique())}
        out[f"{pct}%"] = o
        show = d[d.method.isin(["net", "trees", "rule", "cusum"])].groupby(["cond", "method"])[["auprc", "found_4", "delay_h_4", "false_alarms_4"]]
        print(f"demand variation {pct}%\n", show.mean().round(3).to_string(), flush=True)
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        worker(int(sys.argv[2]), int(sys.argv[3]))
    elif len(sys.argv) > 1 and sys.argv[1] == "run":
        run()
    else:
        analyse()
