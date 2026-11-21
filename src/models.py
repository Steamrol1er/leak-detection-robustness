"""1D-CNN encoder shared by every arm, so differences come from training, not architecture."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    def __init__(self, in_ch, channels=(32, 64, 64), kernels=(7, 5, 3), embed_dim=64):
        super().__init__()
        layers, c = [], in_ch
        for out, k in zip(channels, kernels):
            layers += [nn.Conv1d(c, out, k, padding=k // 2), nn.BatchNorm1d(out), nn.ReLU()]
            c = out
        self.conv = nn.Sequential(*layers)
        self.out = nn.Linear(c, embed_dim)

    def forward(self, x):                 # x: (N, 2C, W) values + mask
        h = self.conv(x).mean(-1)         # global average pool over time
        return self.out(h)


class Detector(nn.Module):
    def __init__(self, encoder, embed_dim, relu=True):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(embed_dim, 1)
        self.relu = relu

    def forward(self, x):
        z = self.encoder(x)
        return self.head(F.relu(z) if self.relu else z).squeeze(-1)


class ProjectionHead(nn.Module):
    def __init__(self, embed_dim, proj_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.ReLU(), nn.Linear(embed_dim, proj_dim))

    def forward(self, z):
        return F.normalize(self.net(z), dim=-1)


def nt_xent(z1, z2, temperature):
    """SimCLR loss: each window's two augmented views are positives, all others negatives."""
    z = torch.cat([z1, z2])
    n = z1.shape[0]
    sim = z @ z.t() / temperature
    sim.fill_diagonal_(float("-inf"))
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, target)


def build_encoder(cfg, in_ch):
    m = cfg["model"]
    return Encoder(in_ch, m["channels"], m["kernel_sizes"], m["embed_dim"])
