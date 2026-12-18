"""Transmission sensitivity and paired key/value updates."""

import math

import torch
import torch.nn.functional as F
from torch import nn


@torch.no_grad()
def tss(c, cfg):
    b, v, h, w = c.shape
    x = c.float().reshape(-1, 1, h, w)

    def filt(z, k):
        n = k.shape[-1]
        return F.conv2d(F.pad(z, ((n - 1) // 2, n // 2) * 2, mode="reflect"), k)

    g = torch.arange(-2, 3, device=x.device).float().square().mul(-0.5).softmax(0)
    smooth = filt(x, torch.outer(g, g)[None, None])
    sob = x.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8
    s = filt(smooth, torch.stack([sob, sob.T])[:, None]).square().sum(1, keepdim=True)
    if cfg.sensitivity == "tss":
        high = filt(x, x.new_tensor([[[[0.5, -0.5], [-0.5, 0.5]]]]))
        local = F.unfold(F.pad(high, (3,) * 4, mode="reflect"), 7)
        mad = (local - local.median(1, True).values).abs().median(1).values.view_as(s)
        s = torch.log1p(s / ((mad / 0.6745).square() + cfg.eps))
    elif cfg.sensitivity == "uniform":
        s = torch.ones_like(s)
    elif cfg.sensitivity != "gradient":
        raise ValueError(cfg.sensitivity)
    s = s.reshape(b, v, h, w)
    s = s / s.amax((1, 2, 3), keepdim=True).clamp_min(cfg.eps)
    s = F.avg_pool2d(s, cfg.patch).flatten(1)
    total = s.sum(1, True)
    return torch.where(
        total > 0, s / total.clamp_min(1e-30), torch.full_like(s, 1 / s.size(1))
    )


def write(q, k, v, r, w, cfg, inspect=False):
    # Shapes B,heads,N,d. k is unit normalized or zero.
    n = w.size(-1)
    kc = k[:, :, :n]
    kt = (kc * w[:, None, :, None]).transpose(-1, -2)
    m0 = cfg.eta0 * (kt @ v[:, :, :n])
    hs = kt @ kc
    h = ((k @ hs) * k).sum(-1).clamp(0, 1)
    e = v - k @ m0
    energy = e.square().sum(-1)
    den = r + cfg.protection * h + cfg.mu
    a = r / den
    score = a * r * energy
    count = math.ceil(cfg.ratio * k.size(2))
    if cfg.mode in ("dense", "residual", "reliable"):
        a = r
        score = energy if cfg.mode == "residual" else r * energy
        if cfg.mode == "dense":
            count = k.size(2)
    elif cfg.mode != "gain":
        raise ValueError(cfg.mode)
    valid = k.square().sum(-1) > 0
    idx = score.masked_fill(~valid, -torch.inf).topk(count, dim=2).indices

    def pick(x):
        return x.gather(2, idx[..., None].expand(-1, -1, -1, x.size(-1)))

    ks = pick(k)
    delta = ks.transpose(-1, -2) @ (a.gather(2, idx)[..., None] * pick(e))
    m = m0 + cfg.eta * delta / count
    out = q @ m
    if inspect:
        return out, dict(m0=m0, h=h, a=a, score=score, idx=idx, m=m)
    return out


class Memory(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        d = c.width // c.heads
        self.qkv = nn.Linear(c.width, 3 * c.width)
        self.kv = nn.Linear(2 * d, d)
        self.time = nn.Linear(c.width, d)
        self.kind = nn.Embedding(2, d)
        self.g = nn.Sequential(nn.SiLU(), nn.Linear(d, 1), nn.Sigmoid())

    def forward(self, x, t, alpha, w):
        b, n, width = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, self.c.heads, -1).permute(2, 0, 3, 1, 4)
        if self.c.mode == "attention":
            out = F.scaled_dot_product_attention(q, k, v)
        else:
            with torch.autocast(x.device.type, enabled=False):
                k = F.normalize(k.float(), dim=-1)
                v = v.float()
                target = torch.arange(n, device=x.device) >= w.size(1)
                rho = torch.where(target, alpha.view(b, 1), 1.0)
                logit = (
                    self.kv(torch.cat([k, v], -1))
                    + self.time(t.float())[:, None, None]
                    + self.kind(target.long())
                )
                r = self.g(logit).squeeze(-1) * rho[:, None]
                out = write(q.float(), k, v, r, w, self.c)
        return out.transpose(1, 2).reshape(b, n, width)
