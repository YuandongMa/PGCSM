"""Cone-beam geometry in a common [-1,1]^3 object frame."""

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint


def orbit(degrees, size, span=4.0):
    a = torch.as_tensor(degrees, dtype=torch.float32).deg2rad()
    zero = torch.zeros_like(a)
    radial = torch.stack([a.cos(), a.sin(), zero], -1)
    right = torch.stack([-a.sin(), a.cos(), zero], -1)
    down = torch.stack([zero, zero, zero - 1], -1)
    return torch.stack(
        [4 * radial, -2 * radial, right * span / size, down * span / size], -2
    )


def directions(geo, n, stride=1):
    o, u, dx, dy = geo.unbind(-2)
    axis = (torch.arange(n // stride, device=o.device) + 0.5) * stride - n / 2
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    d = F.normalize(
        (u - o)[..., None, None, :]
        + x[..., None] * dx[..., None, None, :]
        + y[..., None] * dy[..., None, None, :],
        dim=-1,
    )
    o = o[..., None, None, :].expand_as(d)
    return o, d


def rays(geo, n, stride=1):
    o, d = directions(geo, n, stride)
    safe = torch.where(d == 0, 1e-12, d)
    p, q = (-1 - o) / safe, (1 - o) / safe
    lo = torch.minimum(p, q).amax(-1).clamp_min(0)
    hi = torch.maximum(p, q).amin(-1)
    return o, d, lo, torch.maximum(lo, hi)


def rotation(q):
    w, x, y, z = F.normalize(q, dim=-1).unbind(-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ],
        -1,
    ).unflatten(-1, (3, 3))


def conv(i, o, stride=1):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, stride, 1),
        nn.GroupNorm(4, o),
        nn.SiLU(),
        nn.Conv2d(o, o, 3, 1, 1),
        nn.GroupNorm(4, o),
        nn.SiLU(),
    )


class Decoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n = c.size
        b = c.base
        self.a = conv(7, b, 2)
        self.b = conv(b, 2 * b, 2)
        self.mid = conv(2 * b, 4 * b, 2)
        self.up = conv(6 * b, 2 * b)
        self.end = nn.Sequential(conv(3 * b, b), nn.Conv2d(b, 9, 1))
        with torch.no_grad():
            self.end[-1].bias.copy_(
                torch.tensor([0.0, -1.0, -1.0, -1.0, 1.0, 0.0, 0.0, 0.0, -2.0])
            )

    def forward(self, images, geo):
        o, d = directions(geo, self.n)
        features = (
            torch.cat([images[..., None], o, d], -1).flatten(0, 1).permute(0, 3, 1, 2)
        )
        a = self.a(features)
        b = self.b(a)

        def merge(x, y):
            return torch.cat([F.interpolate(x, scale_factor=2, mode="bilinear"), y], 1)

        out = (
            self.end(merge(self.up(merge(self.mid(b), b)), a))
            .float()
            .permute(0, 2, 3, 1)
            .reshape(len(images), 5, -1, 9)
        )
        z, raw_scale, q, amp = out.split([1, 3, 4, 1], -1)
        o, d, lo, hi = rays(geo, self.n, 2)
        lo, hi = lo.flatten(2)[..., None], hi.flatten(2)[..., None]
        center = o.flatten(2, 3) + d.flatten(2, 3) * (lo + (hi - lo) * z.sigmoid())
        scale = (F.softplus(raw_scale) + 1e-4) * (8 / self.n)
        return torch.cat(
            [center, scale, F.normalize(q, dim=-1), F.softplus(amp) * (hi > lo)], -1
        ).flatten(1, 2)


def unpack(g):
    return g[:, :3], rotation(g[:, 6:10]) / g[:, None, 3:6], g[:, 10]


def integral(g, o, d, lo, hi):
    # Each Gaussian is paired with a tile of rays. Whiten in its local frame.
    m, w, amp = unpack(g)
    u = d @ w
    r = (o - m[:, None]) @ w
    a = u.square().sum(-1).clamp_min(1e-20)
    shift = (u * r).sum(-1) / a
    perp = (r - shift[..., None] * u).square().sum(-1)
    k = (a / 2).sqrt()
    prob = 0.5 * (torch.erf(k * (hi + shift)) - torch.erf(k * (lo + shift)))
    return amp[:, None] * (2 * math.pi / a).sqrt() * (-0.5 * perp).exp() * prob


def tiled(g, o, d, lo, hi, cutoff):
    # Conservative culling via a bound on distance to any line in a tile.
    center = F.normalize(d.mean(dim=1), dim=-1)
    spread = (d - center[:, None]).norm(dim=-1).amax(-1)
    origin = o[0, 0]
    result = lo.new_zeros(lo.shape)
    for start in range(0, len(g), 2048):
        block = g[start : start + 2048]
        with torch.no_grad():
            r = block[:, :3] - origin
            dist = r.norm(dim=-1)
            dot = center @ r.T
            bound = spread[:, None] * dist + cutoff * block[:, 3:6].amax(1) + 1e-4
            keep = (
                dist.square() - dot.square() <= bound.square()
                if cutoff
                else torch.ones_like(dot, dtype=torch.bool)
            )
            pairs = (keep & (hi > lo).any(1)[:, None] & (block[:, 10] > 0)).nonzero()
        for part in pairs.split(8192):
            if not part.numel():
                continue
            i, j = part.T
            value = integral(block[j], o[i], d[i], lo[i], hi[i])
            result.index_add_(0, i, value)
    return result + g[0, 0] * 0  # Keep empty tiles differentiable for checkpointing.


def render(g, geo, c):
    """Render one object. cutoff=0 evaluates every pair."""
    n = c.size

    def tiles(x):
        return (
            x.reshape(-1, n // 4, 4, n // 4, 4, *x.shape[3:])
            .transpose(2, 3)
            .reshape(-1, 16, *x.shape[3:])
        )

    outputs = []
    for view in geo:
        args = [tiles(x) for x in rays(view[None], n)]
        pieces = []
        for pos in range(0, len(args[0]), 256):
            batch = [x[pos : pos + 256] for x in args]
            if g.requires_grad and len(g) > 4096:
                p = checkpoint(tiled, g, *batch, c.cutoff, use_reentrant=True)
            else:
                p = tiled(g, *batch, c.cutoff)
            pieces.append(p)
        outputs.append(
            torch.cat(pieces).view(n // 4, n // 4, 4, 4).transpose(1, 2).reshape(n, n)
        )
    p = torch.stack(outputs)
    if c.intensity == "linear":
        return p / c.scale
    if c.intensity == "transmission":
        return torch.exp(-p)
    if c.intensity == "inverted":
        return -torch.expm1(-p)
    raise ValueError(c.intensity)


@torch.no_grad()
def volume(g, n, cutoff=5.0):
    # Evaluate at voxel centers in z,y,x array order.
    out = g.new_zeros(n**3)
    m, w, amp = unpack(g)
    for start in range(0, len(g), 256):
        sl = slice(start, start + 256)
        center = (m[sl] + 1) * n / 2 - 0.5
        radius = g[sl, 3:6].amax(-1, True) * cutoff * n / 2 if cutoff else 2 * n
        low = (center - radius).floor().long().clamp(0, n - 1)
        dims = (center + radius).ceil().long().clamp(0, n - 1) - low + 1
        counts = dims.prod(-1)
        ends = counts.cumsum(0)
        for i in range(0, int(ends[-1]), 131072):
            idx = torch.arange(i, min(i + 131072, int(ends[-1])), device=g.device)
            j = torch.searchsorted(ends, idx, right=True)
            local = idx - (ends - counts)[j]
            dx, dy, _ = dims[j].T
            xyz = (
                torch.stack([local % dx, local // dx % dy, local // (dx * dy)], 1)
                + low[j]
            )
            x, y, z = xyz.T
            r = (xyz + 0.5) * 2 / n - 1 - m[sl][j]
            energy = (r[:, None, :] @ w[sl][j]).square().sum((1, 2))
            out.index_add_(0, (z * n + y) * n + x, amp[sl][j] * (-0.5 * energy).exp())
    return out.view(n, n, n)
