"""Pack calibrated scans in acquisition order. Angles are in degrees."""

import argparse
from pathlib import Path

import numpy as np


def order(angles, reference, tolerance):
    offsets = np.array([0, 90, 22.5, 45, 67.5])
    delta = np.abs((angles[None, :] - reference - offsets[:, None] + 180) % 360 - 180)
    idx = delta.argmin(1)
    if len(set(idx)) < 5 or delta.min(1).max() > tolerance:
        raise ValueError("No distinct views within angular tolerance")
    return np.r_[idx, np.setdiff1d(np.arange(len(angles)), idx)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--reference", type=float, default=0)
    p.add_argument("--tolerance", type=float, default=3)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--pair", action="store_true")
    args = p.parse_args()
    import torch
    from torch.nn.functional import interpolate

    with np.load(args.source, allow_pickle=False) as f:
        angles = f["angles"]
        images = f["images"].astype("float32")
        geo = f["geometry"].astype("float32")
        extra = {"volume": f["volume"]} if "volume" in f and not args.pair else {}
    if (
        angles.shape != (len(images),)
        or geo.shape != (len(images), 4, 3)
        or not np.isfinite(angles).all()
    ):
        raise ValueError("Inconsistent scan metadata")
    if not args.pair and len(images) < 6:
        raise ValueError("Need additional supervision or held-out views")
    idx = order(angles, args.reference, args.tolerance)
    h, w = images.shape[1:]
    geo[:, 2] *= w / args.size
    geo[:, 3] *= h / args.size
    x = torch.from_numpy(images[idx[:2] if args.pair else idx])[:, None]
    x = interpolate(
        x,
        size=(args.size, args.size),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    args.dest.parent.mkdir(exist_ok=True, parents=True)
    with args.dest.open("xb") as out:
        np.savez_compressed(
            out, images=x[:, 0].numpy(), geometry=geo[idx], angles=angles[idx], **extra
        )


if __name__ == "__main__":
    main()
