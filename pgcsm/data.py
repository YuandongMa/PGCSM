from pathlib import Path

import numpy as np
import torch

from .physics import orbit, render, volume


def read(path, c, stage):
    with np.load(path, allow_pickle=False) as f:
        geo = torch.tensor(f["geometry"], dtype=torch.float32)
        images = torch.tensor(f["images"], dtype=torch.float32)
        ref = (
            torch.tensor(f["volume"], dtype=torch.float32)
            if stage == "eval" and "volume" in f
            else None
        )
    if geo.shape[1:] != (4, 3) or len(geo) < 5 or images.shape[1:] != (c.size, c.size):
        raise ValueError(
            f"{path}: geometry [V,4,3], images [M,{c.size},{c.size}] required"
        )
    if (stage == "infer" and len(images) != 2) or (
        stage != "infer" and (len(images) != len(geo) or len(geo) < 6)
    ):
        raise ValueError(f"{path}: invalid view count for {stage}")
    if (
        not torch.isfinite(images).all()
        or not torch.isfinite(geo).all()
        or torch.unique(geo.flatten(1), dim=0).size(0) != len(geo)
    ):
        raise ValueError(f"{path}: nonfinite input or duplicate geometry")
    source, center, dx, dy = geo.unbind(1)
    normal = torch.linalg.cross(dx, dy)
    if (((center - source) * normal).sum(-1).abs() == 0).any():
        raise ValueError(f"{path}: degenerate detector or source in detector plane")
    if ref is not None and (
        ref.ndim != 3
        or len(set(ref.shape)) != 1
        or ref.size(0) < 11
        or not torch.isfinite(ref).all()
    ):
        raise ValueError(f"{path}: expected a finite cubic reference with side >= 11")
    return images, geo, ref


def files(root, split):
    sets = {
        s: {p.stem: p for p in (Path(root) / s).glob("*.npz")}
        for s in ["train", "val", "test"]
    }
    ids = [x for d in sets.values() for x in d]
    if len(ids) != len(set(ids)):
        raise ValueError("Object IDs overlap across splits")
    if not sets[split]:
        raise ValueError(f"No npz in {root}/{split}")
    return sorted(sets[split].values())


class Objects(torch.utils.data.Dataset):
    def __init__(self, root, c, extra):
        self.paths = files(root, "train")
        self.c, self.extra = c, extra

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im, geo, _ = read(self.paths[i], self.c, "train")
        if not 1 <= self.extra <= len(im) - 5:
            raise ValueError("Check --extra")
        idx = torch.cat(
            [torch.arange(5), 5 + torch.randperm(len(im) - 5)[: self.extra]]
        )
        return im[idx], geo[idx]


def demo(root, c):
    geo = orbit([0, 90, 22.5, 45, 67.5, 110, 135, 157.5], c.size)
    for i, split in enumerate(["train", "train", "val", "test"]):
        folder = Path(root) / split
        folder.mkdir(exist_ok=True, parents=True)
        gen = torch.Generator().manual_seed(i + 50)
        g = torch.cat(
            [
                torch.rand(5, 3, generator=gen) - 0.5,
                0.07 + 0.17 * torch.rand(5, 3, generator=gen),
                torch.nn.functional.normalize(torch.randn(5, 4, generator=gen), dim=-1),
                torch.full((5, 1), 0.6),
            ],
            1,
        )
        images = render(g, geo, c)
        np.savez_compressed(
            folder / f"phantom{i}.npz",
            images=images.numpy(),
            geometry=geo.numpy(),
            volume=volume(g, 32).numpy(),
        )
    np.savez(Path(root) / "pair.npz", images=images[:2].numpy(), geometry=geo.numpy())
