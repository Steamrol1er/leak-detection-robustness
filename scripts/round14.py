"""Round 14: several kinds of damage at once, on the round-12 fused detectors (standard, robust, robust behind the
second screen, drift-and-frozen) and both rules. Each component is the same seeded damage as when tested alone;
value damage is applied first, then missing readings, and the masks are multiplied.
Run: python scripts/round14.py score [workers]  ->  results_r14/combo_split_<k>.csv
     python scripts/round14.py analyse          ->  results_r14/summary.json
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
import degradations as D  # noqa: E402
import round12 as R12  # noqa: E402

OUT = os.path.join(ROOT, "results_r14")
N, M, G, DR, F, S = ("gaussian_noise", 0.25), ("random_missing", 0.1), ("block_gaps", 0.1), ("drift", 1.0), \
    ("flatline", 1), ("spikes", 0.01)
CONDS = {"clean": [], "noise": [N], "missing": [M], "gaps": [G], "drift": [DR], "frozen": [F], "spikes": [S],
         "noise+missing": [N, M], "noise+missing+drift": [N, M, DR], "missing+frozen": [M, F],
         "gaps+spikes": [G, S], "all_five": [N, M, G, DR, S]}
MISSING = {"random_missing", "block_gaps"}


def combine(x, parts, index, groups, cfg):
    """Apply each (name, level) with its own seed, value damage before missing data; masked readings are zero."""
    mask = np.ones_like(x, dtype=np.float32)
    for name, level in sorted(parts, key=lambda p: p[0] in MISSING):
        x, m = D.apply(x, name, level, index, groups, cfg)
        mask = mask * m
    return (x * mask).astype(np.float32), mask


def _selfcheck():
    cfg = {"evaluation": {"degradations": {"block_gap_hours": 12}, "missing_fill": "zero"},
           "generation": {"step_minutes": 30}}
    x = np.random.default_rng(0).normal(size=(1344, 8)).astype(np.float32)
    one = D.apply(x, *N, 3, {}, cfg)[0]
    assert np.allclose(combine(x, [N], 3, {}, cfg)[0], one)  # a single component equals the tested-alone damage
    xc, m = combine(x, [M, N], 3, {}, cfg)
    assert (xc[m == 0] == 0).all() and np.allclose(xc[m == 1], one[m == 1]) and 0.05 < 1 - m.mean() < 0.15


def score_job(k):
    import pandas as pd
    from metrics import event_metrics, window_metrics

    scores, cfg, parts, norm, groups = R12.scorer(k)
    stride, k_alarm, step_h = cfg["data"]["eval_stride"], cfg["evaluation"]["alarm_consecutive"], cfg["generation"]["step_minutes"] / 60
    rows = []
    for cond, comps in CONDS.items():
        per, ys = {}, []
        for s in parts["test"]:
            sc, y, ends, _ = scores(s, *combine(norm.scenario(s), comps, s.index, groups, cfg))
            ys.append(y)
            for n, (p, thr) in sc.items():
                per.setdefault(n, []).append((p, ends, s.onset, stride, thr))
        for n, lst in per.items():
            thr = lst[0][4]
            rows.append(dict(split=k, cond=cond, scorer=n,
                             **window_metrics(np.concatenate([p for p, *_ in lst]), np.concatenate(ys), thr),
                             **event_metrics([e[:4] for e in lst], thr, k_alarm, step_h)))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"combo_split_{k}.csv"), index=False)
    print(f"split {k}: scored", flush=True)


def fan_out(workers):
    env = {**os.environ, "TORCH_THREADS": "2", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "PYTHONIOENCODING": "utf-8"}

    def one(k):
        if os.path.exists(os.path.join(OUT, f"combo_split_{k}.csv")):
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

    df = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(OUT, "combo_split_*.csv"))])
    out = {"mean": {f"{c}|{n}": {m: round(float(g[m].mean()), 4) for m in ("f1", "auprc", "event_recall",
                                                                              "median_delay_h", "false_alarms_per_day")}
                    for (c, n), g in df.groupby(["cond", "scorer"])}}
    piv = df.pivot_table(index=["cond", "split"], columns="scorer", values="f1")
    names = {c: cs for c, cs in CONDS.items() if len(cs) == 1}
    single = {cs[0]: c for c, cs in names.items()}
    out["diff"] = {}
    for c, comps in CONDS.items():
        if len(comps) < 2:
            continue
        for n in piv.columns:
            worst = min((single[p] for p in comps), key=lambda s: piv.loc[s][n].mean())
            out["diff"][f"{c}|{n}-worst_single({worst})"] = both(piv.loc[c][n] - piv.loc[worst][n])["corrected"]
        out["diff"][f"{c}|robust-standard"] = both(piv.loc[c]["robust"] - piv.loc[c]["standard"])["corrected"]
        out["diff"][f"{c}|robust-night_flow"] = both(piv.loc[c]["robust"] - piv.loc[c]["night_flow"])["corrected"]
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=float)
    for c in CONDS:
        print(f"{c:22s}", {n: round(piv.loc[c][n].mean(), 3) for n in piv.columns})
    for k, v in out["diff"].items():
        print(k, v)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "score_job":
        score_job(int(rest[0]))
    elif cmd == "score":
        _selfcheck()
        fan_out(int(rest[0]) if rest else 5)
    elif cmd == "analyse":
        analyse()
    elif cmd == "check":
        _selfcheck(); print("selfcheck ok")
