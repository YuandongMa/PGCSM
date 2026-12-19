"""Transmission sensitivity and paired key/value updates."""

import math

import torch
import torch.nn.functional as F
from torch import nn


@torch.no_grad()
def tss(c, cfg, kind=None):
    kind = cfg.sensitivity if kind is None else kind
    b, v, h, w = c.shape
    if kind == "uniform":
        n = v * (h // cfg.patch) * (w // cfg.patch)
        return torch.full((b, n), 1 / n, device=c.device, dtype=torch.float32)
    x = c.float().reshape(-1, 1, h, w)

    def filt(z, k):
        n = k.shape[-1]
        return F.conv2d(F.pad(z, ((n - 1) // 2, n // 2) * 2, mode="reflect"), k)

    g = torch.arange(-2, 3, device=x.device).float().square().mul(-0.5).softmax(0)
    smooth = filt(x, torch.outer(g, g)[None, None])
    sob = x.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8
    s = filt(smooth, torch.stack([sob, sob.T])[:, None]).square().sum(1, keepdim=True)
    if kind == "tss":
        high = filt(x, x.new_tensor([[[[0.5, -0.5], [-0.5, 0.5]]]]))
        local = F.unfold(F.pad(high, (3,) * 4, mode="reflect"), 7)
        mad = (local - local.median(1, True).values).abs().median(1).values.view_as(s)
        s = torch.log1p(s / ((mad / 0.6745).square() + cfg.eps))
    elif kind != "gradient":
        raise ValueError(kind)
    s = s.reshape(b, v, h, w)
    s = s / s.amax((1, 2, 3), keepdim=True).clamp_min(cfg.eps)
    s = F.avg_pool2d(s, cfg.patch).flatten(1)
    total = s.sum(1, True)
    return torch.where(
        total > 0, s / total.clamp_min(1e-30), torch.full_like(s, 1 / s.size(1))
    )


def memory_weights(pair, cfg):
    """Compute the two measured patch distributions once per object (Table V)."""
    if cfg.mode in ("attention", "linear"):
        return None
    init = tss(pair, cfg)
    kind = cfg.protection_sensitivity
    if kind is None or kind == cfg.sensitivity:
        return init
    return init, tss(pair, cfg, kind)


def write(q, k, v, r, w, cfg, inspect=False):
    # Shapes B,heads,N,d. k is unit normalized or zero.
    w, protect = w if isinstance(w, tuple) else (w, w)
    n = w.size(-1)
    kc = k[:, :, :n]
    kt = (kc * w[:, None, :, None]).transpose(-1, -2)
    m0 = cfg.eta0 * (kt @ v[:, :, :n])
    e = v - k @ m0
    use_gain = cfg.mode in ("gain", "gain_reliable", "diagonal")
    if inspect or use_gain:
        if protect is not w:
            kt = (kc * protect[:, None, :, None]).transpose(-1, -2)
        if cfg.mode == "diagonal":
            diag = (kt.transpose(-1, -2) * kc).sum(-2)
            h = (k.square() * diag.unsqueeze(-2)).sum(-1)
        else:
            hs = kt @ kc
            h = ((k @ hs) * k).sum(-1)
        h = h.clamp(0, 1)

    a = r
    if use_gain:
        optimal = r / (r + cfg.protection * h + cfg.mu)
        score = optimal * r * e.square().sum(-1)
        # Table VI compares two weights for the same ranking.
        if cfg.mode != "gain_reliable":
            a = optimal
    elif cfg.mode == "random":
        score = torch.rand_like(r)
    elif cfg.mode == "value":
        score = v.norm(dim=-1)
    elif cfg.mode == "residual":
        score = e.square().sum(-1)
    elif cfg.mode == "reliable":
        score = r * e.square().sum(-1)
    elif cfg.mode == "dense":
        score = None
    else:
        raise ValueError(cfg.mode)

    if cfg.mode == "dense":
        count = k.size(2)
        delta = k.transpose(-1, -2) @ (r[..., None] * e)
        if inspect:
            idx = torch.arange(count, device=k.device).expand_as(r)
    else:
        count = math.ceil(cfg.ratio * k.size(2))
        valid = k.square().sum(-1) > 0
        idx = score.masked_fill(~valid, -torch.inf).topk(count, dim=2).indices

        def pick(x):
            return x.gather(2, idx[..., None].expand(-1, -1, -1, x.size(-1)))

        ks = pick(k)
        delta = ks.transpose(-1, -2) @ (a.gather(2, idx)[..., None] * pick(e))
    m = m0 + cfg.eta * delta / count
    out = q @ m
    if inspect:
        # Equation (8) applied to the aggregate update retains the cross terms.
        change = (kc @ (m - m0)).square().sum(-1)
        drift = 0.5 * (protect[:, None] * change).sum(-1)
        return out, dict(m0=m0, h=h, a=a, score=score, idx=idx, m=m, drift=drift)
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
        elif self.c.mode == "linear":
            # Normalized positive-kernel linear attention (Table IX, ref. 31).
            with torch.autocast(x.device.type, enabled=False):
                q, k = F.elu(q.float()) + 1, F.elu(k.float()) + 1
                denom = (q * k.sum(-2, keepdim=True)).sum(-1, keepdim=True)
                out = (q @ (k.transpose(-1, -2) @ v.float())) / denom.clamp_min(1e-6)
        else:
            with torch.autocast(x.device.type, enabled=False):
                k = F.normalize(k.float(), dim=-1)
                v = v.float()
                init = w[0] if isinstance(w, tuple) else w
                target = torch.arange(n, device=x.device) >= init.size(1)
                rho = torch.where(target, alpha.view(b, 1), 1.0)
                logit = (
                    self.kv(torch.cat([k, v], -1))
                    + self.time(t.float())[:, None, None]
                    + self.kind(target.long())
                )
                r = self.g(logit).squeeze(-1) * rho[:, None]
                out = write(q.float(), k, v, r, w, self.c)
        return out.transpose(1, 2).reshape(b, n, width)
