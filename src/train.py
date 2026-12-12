"""Training loops: supervised detection, contrastive pretraining, threshold selection."""
import copy

import numpy as np
import torch
import torch.nn.functional as F

from models import Detector, ProjectionHead, build_encoder, nt_xent


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def _batches(n, bs, rng, shuffle=True):
    order = rng.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, bs):
        yield order[i:i + bs]


def modality_dropout(x, groups, p, rng):
    """Randomly blank a whole modality (values and mask) for some training windows."""
    if p <= 0:
        return x
    x = x.clone()
    C = x.shape[1] // 2
    for i in range(x.shape[0]):
        if rng.random() < p:
            g = groups[rng.choice(list(groups))]
            x[i, g] = 0
            x[i, [c + C for c in g]] = 0
    return x


def corrupt(x, cfg, gen):
    """Training-time corruption so the detector sees imperfect data: per window, with
    probability p, random missing readings, a contiguous gap on one channel, and noise.
    Severity is drawn per window up to the configured maxima. Drift (drift_max) and frozen
    sensors (freeze_p) are off unless configured, so in the main regimes they stay unseen."""
    tc = cfg["training"].get("corruption") or {}
    if tc.get("p", 0) <= 0:
        return x
    N, C2, W = x.shape
    C = C2 // 2
    v, m = x[:, :C].clone(), x[:, C:].clone()
    hit = (torch.rand((N, 1, 1), generator=gen) < tc["p"]).float()
    # random missing: rate ~ U(0, missing_max)
    rate = torch.rand((N, 1, 1), generator=gen) * tc["missing_max"]
    m = m * (1 - hit * (torch.rand((N, C, W), generator=gen) < rate).float())
    # one contiguous gap on one channel, up to gap_max_steps long
    L = torch.randint(0, tc["gap_max_steps"] + 1, (N,), generator=gen)
    s = (torch.rand(N, generator=gen) * (W - L + 1)).long()
    ch = torch.randint(0, C, (N,), generator=gen)
    t = torch.arange(W)
    gap = ((t[None] >= s[:, None]) & (t[None] < (s + L)[:, None])).float()  # (N, W)
    sel = torch.zeros((N, C, 1)); sel[torch.arange(N), ch] = 1
    m = m * (1 - hit * sel * gap[:, None, :])
    # Gaussian noise: SD ~ U(0, noise_max) training SDs
    sd = torch.rand((N, 1, 1), generator=gen) * tc["noise_max"]
    v = v + hit * sd * torch.randn(v.shape, generator=gen)
    if tc.get("drift_max", 0) > 0:  # bias on one channel: a 28-day drift looks like an offset within a 24-h window
        dch = torch.randint(0, C, (N,), generator=gen)
        bias = (2 * torch.rand(N, generator=gen) - 1) * tc["drift_max"]
        dsel = torch.zeros((N, C, 1)); dsel[torch.arange(N), dch] = 1
        v = v + hit * dsel * bias[:, None, None]
    if tc.get("freeze_p", 0) > 0:  # frozen sensor: one channel held at its value from a random step; the mask still says observed
        fz = hit * (torch.rand((N, 1, 1), generator=gen) < tc["freeze_p"]).float()
        fch = torch.randint(0, C, (N,), generator=gen)
        fs = torch.randint(0, W, (N,), generator=gen)
        held = v[torch.arange(N), fch, fs]
        fsel = torch.zeros((N, C, 1)); fsel[torch.arange(N), fch] = 1
        fr = fz * fsel * (t[None] >= fs[:, None]).float()[:, None, :]
        v = v * (1 - fr) + fr * held[:, None, None]
    return torch.cat([v * m, m], 1)


# ----------------------------------------------------------------- contrastive
def augment(x, cfg, gen):
    """Pretraining views: small jitter, per-channel scaling, small time shift.
    Applied to value channels only; mask channels are left as they are."""
    c = cfg["contrastive"]
    C = x.shape[1] // 2
    v, m = x[:, :C], x[:, C:]
    v = v + torch.randn(v.shape, generator=gen) * c["jitter_std"]
    lo, hi = c["scale_range"]
    v = v * (lo + (hi - lo) * torch.rand((v.shape[0], C, 1), generator=gen))
    s = int(torch.randint(-c["shift_max_steps"], c["shift_max_steps"] + 1, (1,), generator=gen))
    v, m = torch.roll(v, s, -1), torch.roll(m, s, -1)
    return torch.cat([v * m, m], 1)


def pretrain_contrastive(x_unlab, cfg, seed, groups=None, log=print):
    set_seed(seed)
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed)
    enc = build_encoder(cfg, x_unlab.shape[1])
    head = ProjectionHead(cfg["model"]["embed_dim"], cfg["contrastive"]["proj_dim"])
    opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()),
                            lr=cfg["training"]["lr"], weight_decay=cfg["training"]["weight_decay"])
    X = torch.from_numpy(x_unlab)
    p_drop = cfg["variants"].get("modality_dropout_p", 0.0)
    for ep in range(cfg["contrastive"]["epochs"]):
        enc.train(); head.train(); tot = 0.0
        for b in _batches(len(X), cfg["training"]["batch_size"], rng):
            xb = X[b]
            per_view = cfg["contrastive"].get("per_view_dropout")  # each view loses its own modality, so views must agree across modalities
            if groups and p_drop > 0 and not per_view:
                xb = modality_dropout(xb, groups, p_drop, rng)
            if cfg["contrastive"].get("corrupt_views"):  # views also carry the training corruption (same as the supervised arm sees)
                v1, v2 = corrupt(augment(xb, cfg, gen), cfg, gen), corrupt(augment(xb, cfg, gen), cfg, gen)
            else:
                v1, v2 = augment(xb, cfg, gen), augment(xb, cfg, gen)
            if groups and p_drop > 0 and per_view:
                v1, v2 = modality_dropout(v1, groups, p_drop, rng), modality_dropout(v2, groups, p_drop, rng)
            loss = nt_xent(head(enc(v1)), head(enc(v2)), cfg["contrastive"]["temperature"])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b)
        if ep % 10 == 0 or ep == cfg["contrastive"]["epochs"] - 1:
            log(f"    pretrain epoch {ep:3d}  nt-xent {tot / len(X):.4f}")
    return enc


# ----------------------------------------------------------------- supervised
def train_detector(x_tr, y_tr, x_va, y_va, cfg, seed, encoder=None, groups=None, log=print, freeze=False):
    """Same schedule for both arms. `encoder=None` means training from random init."""
    set_seed(seed)
    rng = np.random.default_rng(seed)
    t = cfg["training"]
    enc = encoder if encoder is not None else build_encoder(cfg, x_tr.shape[1])
    model = Detector(enc, cfg["model"]["embed_dim"], cfg["model"].get("head_relu", True))
    if freeze:  # linear probe: only the final layer learns
        model.encoder.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    pos = y_tr.mean()
    pw = torch.tensor((1 - pos) / max(pos, 1e-3)) if t["pos_weight"] == "auto" else torch.tensor(1.0)
    Xtr, Ytr = torch.from_numpy(x_tr), torch.from_numpy(y_tr)
    Xva, Yva = torch.from_numpy(x_va), torch.from_numpy(y_va)
    p_drop = cfg["variants"].get("modality_dropout_p", 0.0)
    gen = torch.Generator().manual_seed(seed + 7)
    best, best_state, wait = float("inf"), None, 0
    for ep in range(t["epochs"]):
        model.train()
        if freeze:
            model.encoder.eval()  # otherwise batch-norm statistics keep adapting to the labelled data
        for b in _batches(len(Xtr), t["batch_size"], rng):
            xb = corrupt(Xtr[b], cfg, gen)  # identical for both arms; no-op unless configured
            if groups and p_drop > 0:
                xb = modality_dropout(xb, groups, p_drop, rng)
            loss = F.binary_cross_entropy_with_logits(model(xb), Ytr[b], pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = F.binary_cross_entropy_with_logits(predict_logits(model, Xva), Yva, pos_weight=pw).item()
        if vl < best - 1e-4:
            best, best_state, wait = vl, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= t["patience"]:
                break
    model.load_state_dict(best_state)
    log(f"    fine-tune stopped at epoch {ep}, best val loss {best:.4f}")
    return model


def predict_logits(model, X, bs=2048):
    model.eval()
    if isinstance(X, np.ndarray):
        X = torch.from_numpy(X)
    with torch.no_grad():
        return torch.cat([model(X[i:i + bs]) for i in range(0, len(X), bs)])


def predict_proba(model, X):
    return torch.sigmoid(predict_logits(model, X)).numpy()


def threshold_for_alarm_budget(per_scenario, budget, k, step_h):
    """Lowest threshold whose false alarms per leak-free day stay within budget."""
    from metrics import event_metrics
    for t in np.linspace(0.05, 0.99, 95):
        if event_metrics(per_scenario, t, k, step_h)["false_alarms_per_day"] <= budget:
            return float(t)
    return 0.99


def choose_threshold(p_val, y_val):
    """Threshold that maximises window F1 on clean validation data. Fixed before testing."""
    best_t, best_f = 0.5, -1
    for t in np.linspace(0.05, 0.95, 91):
        pred = p_val >= t
        tp = (pred & (y_val == 1)).sum(); fp = (pred & (y_val == 0)).sum(); fn = (~pred & (y_val == 1)).sum()
        f = 2 * tp / max(2 * tp + fp + fn, 1)
        if f > best_f:
            best_t, best_f = t, f
    return float(best_t)
