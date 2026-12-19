"""View synthesis. Image batches have shape B,V,H,W."""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .memory import Memory, memory_weights
from .physics import Decoder


def use_bf16(device):
    if device.type != "cuda":
        return False
    with torch.cuda.device(device):
        return torch.cuda.is_bf16_supported()


def network_precision(device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16(device))


@dataclass
class Config:
    size: int = 256
    patch: int = 16
    width: int = 384
    heads: int = 6
    layers: int = 12
    base: int = 32
    steps: int = 1000
    ddim: int = 50
    ratio: float = 0.25
    protection: float = 2.0
    mu: float = 0.1
    eps: float = 1e-6
    eta0: float = 1.0
    eta: float = 1.0
    lc: float = 1.0
    lb: float = 1.0
    mode: str = "gain"
    sensitivity: str = "tss"
    intensity: str = "linear"
    scale: float = 1.0
    cutoff: float = 5.0
    protection_sensitivity: str | None = None

    def __post_init__(self):
        for name in (
            "size",
            "patch",
            "width",
            "heads",
            "layers",
            "base",
            "steps",
            "ddim",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.size < 16 or self.size % 8 or self.size % self.patch:
            raise ValueError("size must be at least 16 and divisible by 8 and patch")
        if self.width % self.heads or self.width % 2 or self.base % 4:
            raise ValueError(
                "width must be even and divisible by heads, base must be divisible by 4"
            )
        if self.ddim > self.steps or not 0 < self.ratio <= 1:
            raise ValueError("Require ddim <= steps and 0 < ratio <= 1")
        for name in (
            "mu",
            "eps",
            "scale",
            "eta",
            "eta0",
            "protection",
            "cutoff",
            "lc",
            "lb",
        ):
            x = getattr(self, name)
            if (
                not math.isfinite(x)
                or x < 0
                or (x == 0 and name in ("mu", "eps", "scale"))
            ):
                raise ValueError(f"Invalid {name} = {x}")
        if self.mode not in {
            "gain",
            "dense",
            "attention",
            "residual",
            "reliable",
            "linear",
            "diagonal",
            "gain_reliable",
            "random",
            "value",
        }:
            raise ValueError(f"Unknown memory mode {self.mode}")
        kinds = {"tss", "gradient", "uniform"}
        if self.sensitivity not in kinds or (
            self.protection_sensitivity is not None
            and self.protection_sensitivity not in kinds
        ):
            raise ValueError("Unknown sensitivity setting")
        if self.intensity not in {"linear", "inverted", "transmission"}:
            raise ValueError("Unknown intensity setting")


def tiny():
    return Config(
        size=32, patch=4, width=48, heads=3, layers=2, base=8, steps=32, ddim=5
    )


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c.width
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))
        self.local = nn.Conv2d(d, d, 3, padding=1)
        self.p1 = nn.Linear(d, d)
        self.mem = Memory(c)
        self.p2 = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, t, alpha, w):
        b, n, d = x.shape
        side = math.isqrt(n // 5)
        scale1, shift1, gate1, scale2, shift2, gate2 = self.mod(t)[:, None].chunk(6, -1)
        u = F.layer_norm(x, (d,)) * (1 + scale1) + shift1
        f = (
            self.local(u.reshape(b * 5, side, side, d).permute(0, 3, 1, 2))
            .permute(0, 2, 3, 1)
            .reshape_as(x)
        )
        x = x + gate1 * f * self.p2(self.mem(self.p1(u), t, alpha, w)).sigmoid()
        return x + gate2 * self.ff(F.layer_norm(x, (d,)) * (1 + scale2) + shift2)


class PGCSM(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        d, p = c.width, c.patch
        self.patch = nn.Conv2d(1, d, p, p)
        self.pos = nn.Parameter(torch.randn(1, 1, (c.size // p) ** 2, d) * 0.02)
        self.view = nn.Linear(3, d)
        self.temb = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, p * p))
        self.decoder = Decoder(c)
        f = (
            torch.cos(
                (torch.arange(c.steps + 1, dtype=torch.float64) / c.steps + 0.008)
                / 1.008
                * math.pi
                / 2
            )
            ** 2
        )
        self.register_buffer(
            "ab",
            torch.cat(
                [torch.ones(1), (f[1:] / f[:-1]).clamp_min(0.001).cumprod(0)]
            ).float(),
        )

    def parameter_counts(self):
        """Count model tensors once, including the decoder and learned positions."""
        groups = {}
        for name, param in self.named_parameters():
            key = name.split(".", 1)[0]
            groups[key] = groups.get(key, 0) + param.numel()
        registered = sum(groups.values())
        # Retain reliability modules in attention checkpoints for strict loading.
        skipped = 0
        if self.c.mode in ("attention", "linear"):
            for block in self.blocks:
                mem = block.mem
                for module in (mem.kv, mem.time, mem.kind, mem.g):
                    skipped += sum(p.numel() for p in module.parameters())
        return dict(
            registered=registered,
            active=registered - skipped,
            registered_by_component=groups,
        )

    def noise(self, images, geo, t, w):
        c = self.c
        b = len(images)
        p = c.patch
        s = c.size // p
        z = (
            self.patch(images.flatten(0, 1)[:, None])
            .flatten(2)
            .transpose(1, 2)
            .reshape(b, 5, s * s, -1)
        )
        direction = F.normalize(geo[:, :5, 1] - geo[:, :5, 0], dim=-1)
        z = (z + self.pos + self.view(direction)[:, :, None]).flatten(1, 2)
        phase = t[:, None] * torch.exp(
            -math.log(10000) * torch.arange(c.width // 2, device=t.device) * 2 / c.width
        )
        et = self.temb(torch.cat([phase.cos(), phase.sin()], 1))
        for block in self.blocks:
            z = block(z, et, self.ab[t], w)
        return (
            self.head(z[:, 2 * s * s :])
            .reshape(b, 3, s, s, p, p)
            .transpose(3, 4)
            .reshape(b, 3, c.size, c.size)
            .float()
        )

    def predict(self, pair, x, geo, t, w):
        a = self.ab[t, None, None, None]
        eps = self.noise(torch.cat([pair, x], 1), geo, t, w)
        return (x - (1 - a).sqrt() * eps) / a.sqrt(), eps

    @torch.no_grad()
    def sample(self, pair, geo, *, generator=None):
        c = self.c
        w = memory_weights(pair, c)
        x = pair.new_empty(len(pair), 3, c.size, c.size).normal_(generator=generator)
        times = torch.linspace(c.steps, 0, c.ddim + 1).round().long().tolist()
        with network_precision(pair.device):
            for i, j in zip(times, times[1:]):
                clean, eps = self.predict(
                    pair, x, geo, pair.new_full((len(pair),), i, dtype=torch.long), w
                )
                x = self.ab[j].sqrt() * clean + (1 - self.ab[j]).sqrt() * eps
            return x, self.decoder(torch.cat([pair, x], 1), geo[:, :5])
