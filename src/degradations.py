"""Test-time sensor degradations.

All degradations act on the normalised (T, C) signal of one scenario and return
(x, mask). mask = 0 marks a missing reading. Every degradation draws from a seeded
generator keyed on (scenario, degradation, level), so every model is tested on the
identical corrupted data. That is what makes R(d) and A(d) comparisons fair.
"""
import zlib

import numpy as np


def _rng(scenario_index, name, level):
    key = zlib.crc32(f"{scenario_index}|{name}|{level}".encode())
    return np.random.default_rng(key)


def gaussian_noise(x, level, rng, **_):
    # x is z-scored, so level is the noise SD as a multiple of the training SD
    return x + rng.normal(0, level, x.shape), np.ones_like(x)


def random_missing(x, level, rng, **_):
    mask = (rng.random(x.shape) >= level).astype(np.float32)
    return x, mask


def block_gaps(x, level, rng, block_steps, **_):
    """Remove `level` of each channel's time in contiguous blocks (e.g. comms outages)."""
    T, C = x.shape
    mask = np.ones_like(x)
    n_blocks = int(round(level * T / block_steps))
    for c in range(C):
        starts = rng.choice(max(1, T - block_steps), size=n_blocks, replace=False) if n_blocks else []
        for s in starts:
            mask[s:s + block_steps, c] = 0
    return x, mask


def drift(x, level, rng, **_):
    """One randomly chosen sensor drifts linearly to `level` training SDs by the end."""
    T, C = x.shape
    c = int(rng.integers(C))
    x = x.copy()
    x[:, c] += np.linspace(0, level * (1 if rng.random() < 0.5 else -1), T)
    return x, np.ones_like(x)


def drift_inlet(x, level, rng, groups, **_):
    """The reservoir inlet meter drifts: every model that uses flow, and the rule, sees the same fault."""
    x = x.copy(); x[:, groups["flow"][0]] += np.linspace(0, level, x.shape[0])
    return x, np.ones_like(x)


def drift_node(x, level, rng, groups, **_):
    """The first pressure logger drifts."""
    x = x.copy(); x[:, groups["pressure"][0]] += np.linspace(0, level, x.shape[0])
    return x, np.ones_like(x)


def common_outage(x, level, rng, block_steps, **_):
    """Every sensor drops out together in contiguous blocks (shared telemetry or power failure)."""
    T = x.shape[0]
    mask = np.ones_like(x)
    n_blocks = int(round(level * T / block_steps))
    for s in (rng.choice(max(1, T - block_steps), size=n_blocks, replace=False) if n_blocks else []):
        mask[s:s + block_steps, :] = 0
    return x, mask


def flatline(x, level, rng, **_):
    """`level` random sensors freeze at their last value from a random time; the mask still says observed."""
    T, C = x.shape
    x = x.copy()
    for c in rng.choice(C, size=int(level), replace=False):
        s = int(rng.integers(T // 4, T // 2))
        x[s:, c] = x[s, c]
    return x, np.ones_like(x)


def modality_loss(x, level, rng, groups, **_):
    mask = np.ones_like(x)
    mask[:, groups[level]] = 0
    return x, mask


def spikes(x, level, rng, **_):
    """A `level` share of readings on every sensor jump by 3 to 6 training SDs, either way (outliers)."""
    hit = rng.random(x.shape) < level
    size = rng.uniform(3, 6, x.shape) * rng.choice([-1, 1], x.shape)
    return x + hit * size, np.ones_like(x)


def quantise(x, level, rng, **_):
    """Every reading rounded to steps of `level` training SDs (a coarse logger)."""
    return np.round(x / level) * level, np.ones_like(x)


def clock_lag(x, level, rng, **_):
    """One random sensor's clock runs `level` hours behind: it reports what it measured that long ago."""
    c, lag = int(rng.integers(x.shape[1])), int(round(level * 2))  # 30-min steps
    x = x.copy()
    x[lag:, c] = x[:-lag, c].copy()
    x[:lag, c] = x[lag, c]
    return x, np.ones_like(x)


REGISTRY = {
    "spikes": spikes,
    "quantise": quantise,
    "clock_lag": clock_lag,
    "gaussian_noise": gaussian_noise,
    "random_missing": random_missing,
    "block_gaps": block_gaps,
    "drift": drift,
    "drift_inlet": drift_inlet,
    "drift_node": drift_node,
    "common_outage": common_outage,
    "flatline": flatline,
    "modality_loss": modality_loss,
}


def apply(x, name, level, scenario_index, groups, cfg):
    if name == "clean":
        return x, np.ones_like(x)
    block_steps = int(cfg["evaluation"]["degradations"]["block_gap_hours"] * 60 / cfg["generation"]["step_minutes"])
    x, mask = REGISTRY[name](x, level, _rng(scenario_index, name, level),
                             block_steps=block_steps, groups=groups)
    if cfg["evaluation"]["missing_fill"] == "ffill":
        x = causal_ffill(x, mask)
    return x.astype(np.float32), mask.astype(np.float32)


def causal_ffill(x, mask):
    """Fill a gap with the last observed value. Uses only past readings, so it is valid in real time."""
    x = x.copy()
    for c in range(x.shape[1]):
        last = 0.0
        for t in range(x.shape[0]):
            if mask[t, c] > 0:
                last = x[t, c]
            else:
                x[t, c] = last
    return x


def conditions(cfg):
    """List of (name, level) pairs to evaluate, clean first."""
    ev = cfg["evaluation"]["degradations"]
    out = [("clean", 0)]
    for name in ("gaussian_noise", "random_missing", "block_gaps", "drift", "modality_loss",
                 "drift_inlet", "drift_node", "common_outage", "flatline"):
        for lvl in ev.get(name, []):
            out.append((name, lvl))
    return out
