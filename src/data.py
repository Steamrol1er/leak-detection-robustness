"""Load scenarios, pick sensors, split by scenario, normalise, and cut windows.

Key rule: the split is made on whole scenarios, so no window from a test scenario
(or a neighbouring window of a training one) can leak into training.
"""
import glob
import json
import os

import numpy as np

MODALITIES = ("pressure", "flow")


class Scenario:
    def __init__(self, npz_path, cfg):
        z = np.load(npz_path)
        meta = json.load(open(npz_path.replace(".npz", ".json")))
        s = cfg["sensors"]
        p_idx = [meta["nodes"].index(n) for n in s["pressure_nodes"]]
        f_idx = [meta["links"].index(l) for l in s["flow_links"]]
        self.index = meta["index"]
        self.meta = meta
        self.pressure = z["pressure"][:, p_idx]
        self.flow = z["flow"][:, f_idx]
        self.labels = z["labels"].astype(np.float32)
        self.has_leak = meta["leak"] is not None
        self.onset = meta["leak"]["onset_step"] if self.has_leak else None

    def signals(self):
        """(T, C) array with pressure channels first, then flow channels."""
        return np.concatenate([self.pressure, self.flow], axis=1).astype(np.float32)


def channel_groups(cfg):
    n_p = len(cfg["sensors"]["pressure_nodes"])
    n_f = len(cfg["sensors"]["flow_links"])
    return {"pressure": list(range(n_p)), "flow": list(range(n_p, n_p + n_f))}


def load_scenarios(cfg, folder=None):
    folder = folder or cfg["generation"]["out_dir"]
    paths = sorted(glob.glob(os.path.join(folder, "scenario_*.npz")))
    if not paths:
        raise FileNotFoundError(f"no scenarios in {folder}; run src/generate_scenarios.py first")
    return [Scenario(p, cfg) for p in paths]


def split_scenarios(scenarios, cfg):
    """Stratified (leak / no leak) split by scenario, fixed by the global seed."""
    rng = np.random.default_rng(cfg["data"].get("split_seed", cfg["seed"]))
    fr = cfg["data"]["split"]
    parts = {"train": [], "val": [], "test": []}
    for flag in (True, False):
        group = [s for s in scenarios if s.has_leak == flag]
        rng.shuffle(group)
        n = len(group)
        a, b = int(round(fr[0] * n)), int(round((fr[0] + fr[1]) * n))
        parts["train"] += group[:a]
        parts["val"] += group[a:b]
        parts["test"] += group[b:]
    return parts


def labelled_subset(train, fraction, seed):
    """Choose which training scenarios keep their labels. Stratified, nested across fractions."""
    rng = np.random.default_rng(1000 + seed)
    out = []
    for flag in (True, False):
        group = sorted([s for s in train if s.has_leak == flag], key=lambda s: s.index)
        order = rng.permutation(len(group))
        k = max(1, int(round(fraction * len(group)))) if group else 0
        out += [group[i] for i in order[:k]]
    return out


class Normaliser:
    """Per-channel scaling fitted on training scenarios only.

    With baseline_steps > 0, each scenario is first referenced to its own leak-free
    start (the mean of its first `baseline_steps` readings), the way a utility compares
    new data with the network's recent history. Leaks never start inside this period.
    The reference period counts as historical data, so it is computed before any
    test-time degradation is applied.
    """

    def __init__(self, train, baseline_steps=0):
        self.b = int(baseline_steps)
        x = np.concatenate([self._ref(s.signals()) for s in train])
        self.mean = x.mean(0)
        self.std = x.std(0) + 1e-6

    def _ref(self, x):
        return x - x[:self.b].mean(0) if self.b > 0 else x

    def __call__(self, x):
        return (self._ref(x) - self.mean) / self.std

    def scenario(self, s):
        return self(s.signals())


def make_windows(x, mask, labels, window, stride):
    """Cut causal windows. The label of a window is the label at its last step.

    x, mask: (T, C).  Returns inputs (N, 2C, window) = values and mask stacked,
    labels (N,), and the index of each window's last step (N,).
    """
    T = x.shape[0]
    ends = np.arange(window - 1, T, stride)
    idx = ends[:, None] - np.arange(window - 1, -1, -1)[None, :]
    xv = x[idx]                      # (N, W, C)
    mv = mask[idx]
    inp = np.concatenate([xv, mv], axis=2).transpose(0, 2, 1)  # (N, 2C, W)
    return inp.astype(np.float32), labels[ends].astype(np.float32), ends


def scenario_windows(s, norm, cfg, stride, keep_channels=None, x_override=None, mask_override=None):
    """Windows for one scenario. Channels not in keep_channels are zeroed with mask 0,
    which is how a single-modality model sees the world (and how modality loss looks)."""
    x = norm.scenario(s) if x_override is None else x_override
    mask = np.ones_like(x) if mask_override is None else mask_override
    if cfg["evaluation"].get("missing_fill", "zero") == "zero":  # with ffill, degradations.apply already filled the gaps
        x = np.where(mask > 0, x, 0.0)
    if keep_channels is not None:
        drop = [c for c in range(x.shape[1]) if c not in keep_channels]
        x = x.copy(); mask = mask.copy()
        x[:, drop] = 0.0
        mask[:, drop] = 0.0
    return make_windows(x, mask, s.labels, cfg["data"]["window_steps"], stride)


def build_set(scens, norm, cfg, stride, keep_channels=None):
    xs, ys = [], []
    for s in scens:
        x, y, _ = scenario_windows(s, norm, cfg, stride, keep_channels)
        xs.append(x); ys.append(y)
    return np.concatenate(xs), np.concatenate(ys)
