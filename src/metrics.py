"""Window-level and event-level metrics, plus the paper's robustness measures.

Window level: precision, recall, F1, AUPRC (threshold-free).
Event level (per test scenario, one leak at most):
  detected      an alarm is raised at or after leak onset
  delay_h       hours from onset to the first such alarm
  false_alarms  alarm onsets (rising edges) before the leak, per day of leak-free data
An alarm needs `alarm_consecutive` windows in a row above the threshold.
"""
import numpy as np
from sklearn.metrics import average_precision_score


def window_metrics(p, y, thr):
    pred = p >= thr
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum()); fn = int((~pred & (y == 1)).sum())
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    auprc = float(average_precision_score(y, p)) if 0 < y.sum() < len(y) else float("nan")
    return dict(precision=prec, recall=rec, f1=f1, auprc=auprc)


def alarms(p, thr, k):
    above = (p >= thr).astype(int)
    run = np.convolve(above, np.ones(k, dtype=int), "full")[:len(above)]
    return run >= k


def event_metrics(per_scenario, thr, k, step_hours):
    """per_scenario: list of (probs, end_steps, onset_step or None, stride)."""
    det, delays, fa, free_days = [], [], 0, 0.0
    for p, ends, onset, stride in per_scenario:
        a = alarms(p, thr, k)
        pre = ends < onset if onset is not None else np.ones_like(ends, dtype=bool)
        a_pre = a & pre
        fa += int((a_pre[1:] & ~a_pre[:-1]).sum() + a_pre[0])
        free_days += pre.sum() * stride * step_hours / 24
        if onset is not None:
            rise = a & ~np.r_[False, a[:-1]]  # an alarm already on before the leak does not count as detecting it
            hit = np.where(rise & (ends >= onset))[0]
            det.append(len(hit) > 0)
            if len(hit):
                delays.append((ends[hit[0]] - onset) * step_hours)
    return dict(
        event_recall=float(np.mean(det)) if det else float("nan"),
        median_delay_h=float(np.median(delays)) if delays else float("nan"),
        false_alarms_per_day=fa / max(free_days, 1e-9),
    )


# ------------------------------------------------- robustness (paper's framework)
def retention(s_d, s_0):
    """R(d) = 100 * S(d) / S(0)."""
    return 100.0 * s_d / s_0 if s_0 else float("nan")


def absolute_loss(s_d, s_0):
    """dS(d) = S(0) - S(d)."""
    return s_0 - s_d


def modality_advantage(s_multi_d, s_single_d):
    """A(d) = S_multimodal(d) - S_single(d), single = strongest single modality on validation."""
    return s_multi_d - s_single_d
