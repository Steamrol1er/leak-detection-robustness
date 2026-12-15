"""Non-learned baseline: alarm when the inlet flow minus its time-of-day profile from the reference days,
averaged over the last 6 h of observed
readings in the window, exceeds a threshold chosen on clean validation data (max F1).

Uses the same split, normalisation, windows, seeded degradations, threshold rule and metrics as
run_experiment.py, so its scores sit directly beside the learned detectors. Deterministic (no seeds).
Run: python scripts/rule_baseline.py  ->  results_rule/summary.csv
     python scripts/rule_baseline.py r5  ->  results_r5/rule/split_<k>.csv (five new splits, plus a minimum-night-flow rule)
"""
import os
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import degradations as D  # noqa: E402
from data import Normaliser, channel_groups, load_scenarios, scenario_windows, split_scenarios  # noqa: E402
from metrics import event_metrics, window_metrics  # noqa: E402
from train import choose_threshold  # noqa: E402

LAST = 12  # 6 h of 30-min readings


def score(xw, ch, C):
    """Mean of the last 6 h of observed inlet-flow values; 0 (no evidence) if all are missing."""
    v, m = xw[:, ch, -LAST:], xw[:, C + ch, -LAST:]
    n = m.sum(1)
    return np.where(n > 0, (v * m).sum(1) / np.maximum(n, 1), 0.0)


def night_score(xw, ends, ch, C, night, window):
    """Mean observed inlet residual over the night steps inside the window (minimum night flow)."""
    tod = (ends[:, None] - np.arange(window - 1, -1, -1)[None, :]) % 48
    sel = np.isin(tod, night)
    m = xw[:, C + ch] * sel
    n = m.sum(1)
    return np.where(n > 0, (xw[:, ch] * m).sum(1) / np.maximum(n, 1), 0.0)


def cusum(r, ok, k):
    """One-sided upper CUSUM, S_t = max(0, S_{t-1} + r_t - k); a missing reading (ok False) leaves S unchanged."""
    s, out = 0.0, []
    for v, o in zip(r.tolist(), ok.tolist()):
        if o:
            s = max(0.0, s + v - k)
        out.append(s)
    return np.array(out)


assert cusum(np.array([1., 3., 0., 5.]), np.array([1, 1, 0, 1]), 1.).tolist() == [0., 2., 2., 6.]


def fit_rule(cfg, norm, groups, rule, val, k=0.5):
    """Threshold a rule on clean validation scenarios. Returns (score_fn, thr); score_fn(s, x, m) gives squashed
    window scores in (0, 1), window labels and window end steps for one scenario's (possibly damaged) signals."""
    C, inlet = len(groups["pressure"]) + len(groups["flow"]), groups["flow"][0]  # link 1 = reservoir inlet
    stride = cfg["data"]["eval_stride"]
    day = int(24 * 60 / cfg["generation"]["step_minutes"])
    ref = int(cfg["data"]["baseline_days"] * day)

    def residual(s, x):
        """Inlet flow minus its time-of-day profile from the clean reference days (as utilities compare with history)."""
        clean = norm.scenario(s)[:ref, inlet].reshape(-1, day).mean(0)
        if rule in ("weekday_night", "weekday_cusum"):  # each step against the same weekday of the first week (no leak starts before day 7)
            clean = norm.scenario(s)[:7 * day, inlet]
        x = x.copy()
        x[:, inlet] -= np.tile(clean, len(x) // len(clean) + 1)[:len(x)]
        return x

    def raw(s, x, m):
        xw, yw, ends = scenario_windows(s, norm, cfg, stride, x_override=residual(s, x), mask_override=m)
        if rule == "six_hour":
            return score(xw, inlet, C), yw, ends
        if rule == "weekday_cusum":  # CUSUM of every inlet reading's weekday residual; log keeps the threshold grid usable
            return np.log1p(cusum(residual(s, x)[:, inlet] / sigma, m[:, inlet] > 0, k)[ends]), yw, ends
        clean = norm.scenario(s)[:ref, inlet].reshape(-1, day).mean(0)  # night = the quietest 4 h of the reference profile
        start = int(np.argmin([np.take(clean, range(i, i + 8), mode="wrap").mean() for i in range(day)]))
        night = (start + np.arange(8)) % day
        p = night_score(xw, ends, inlet, C, night, cfg["data"]["window_steps"])
        if rule == "weekday_night":  # a window with no night reading keeps the last valid score instead of "no leak"
            seen = night_score(np.ones_like(xw) * np.repeat(xw[:, C + inlet:C + inlet + 1], xw.shape[1], 1), ends, inlet, C,
                               night, cfg["data"]["window_steps"]) > 0
            p = pd.Series(np.where(seen, p, np.nan)).ffill().fillna(0.0).to_numpy()
        return p, yw, ends

    # CUSUM units: SD of the clean residual after the reference week in leak-free validation scenarios; k in those units, 0.5 by default
    sigma = np.concatenate([residual(s, norm.scenario(s))[7 * day:, inlet] for s in val if not s.has_leak]).std() \
        if rule == "weekday_cusum" else 1.0
    pv, yv = [], []
    for s in val:
        x = norm.scenario(s)
        p, yw, _ = raw(s, x, np.ones_like(x))
        pv.append(p); yv.append(yw)
    pv, yv = np.concatenate(pv), np.concatenate(yv)
    # choose_threshold scans 0.05-0.95, so map scores to (0, 1) monotonically first (ranks are unchanged)
    lo, hi = np.percentile(pv, 0.5), np.percentile(pv, 99.5)
    hi = max(hi, lo + 1e-9)  # a rule that never fires on validation (large CUSUM k) would divide by zero

    def score_fn(s, x, m):
        p, yw, ends = raw(s, x, m)
        return np.clip((p - lo) / (hi - lo), 0, 1), yw, ends

    return score_fn, choose_threshold(np.clip((pv - lo) / (hi - lo), 0, 1), yv)


def main(config="default.yaml", split_seed=None, out_csv=None, rules=("six_hour",)):
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", config)))
    if split_seed is not None:
        cfg["data"]["split_seed"] = split_seed
    scen = load_scenarios(cfg, os.path.join(ROOT, cfg["generation"]["out_dir"]))
    parts = split_scenarios(scen, cfg)
    norm = Normaliser(parts["train"], int(cfg["data"]["baseline_days"] * 24 * 60 / cfg["generation"]["step_minutes"]))
    groups = channel_groups(cfg)
    stride, k = cfg["data"]["eval_stride"], cfg["evaluation"]["alarm_consecutive"]
    step_h = cfg["generation"]["step_minutes"] / 60

    rows = []
    for rule in rules:
        score_fn, thr = fit_rule(cfg, norm, groups, rule, parts["val"])
        for name, level in D.conditions(cfg):
            ps, ys, per = [], [], []
            for s in parts["test"]:
                x, m = D.apply(norm.scenario(s), name, level, s.index, groups, cfg)
                p, yw, ends = score_fn(s, x, m)
                ps.append(p); ys.append(yw); per.append((p, ends, s.onset, stride))
            rows.append(dict(rule=rule, degradation=name, level=level, threshold=thr,
                             **window_metrics(np.concatenate(ps), np.concatenate(ys), thr),
                             **event_metrics(per, thr, k, step_h)))
    out = out_csv or os.path.join(ROOT, "results_rule", "summary.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    assert df.f1.between(0, 1).all() and len(df) == len(rules) * len(D.conditions(cfg))
    print(df[["rule", "degradation", "level", "f1", "auprc", "event_recall", "false_alarms_per_day"]].round(3).to_string(index=False))


if __name__ == "__main__":
    if sys.argv[1:] == ["r5"]:
        for k in range(5):
            main("r5_standard.yaml", 100 + k, os.path.join(ROOT, "results_r5", "rule", f"split_{k}.csv"), ("six_hour", "night_flow"))
    else:
        main()
