"""Held-out projection metrics and volume export."""

import json

import numpy as np
import torch
from skimage.metrics import structural_similarity

from .data import files, read
from .physics import render, volume


def quality(x, y, span):
    mse = (x - y).square().mean((-1, -2))
    psnr = 10 * torch.log10(span**2 / mse.clamp_min(1e-20))
    ssim = [
        structural_similarity(
            a,
            b,
            data_range=span,
            gaussian_weights=True,
            sigma=1.5,
            use_sample_covariance=False,
        )
        for a, b in zip(x.cpu().numpy(), y.cpu().numpy())
    ]
    return dict(psnr=psnr.mean().item(), ssim=float(np.mean(ssim)))


@torch.no_grad()
def evaluate(args, model, device):
    c = model.c
    model.eval()
    if args.action == "eval" and args.lpips:
        import lpips

        perceptual = lpips.LPIPS(net="alex").to(device).eval()
    rows = {}
    for path in files(args.data, args.split) if args.action == "eval" else [args.input]:
        images, geo, ref = read(path, c, args.action)
        images, geo = images.to(device), geo.to(device)
        synth, g = model.sample(images[None, :2], geo[None, :5])
        g = g[0]
        proj = render(g, geo, c)
        vol = (
            volume(g, ref.size(0) if ref is not None else args.grid, c.cutoff)
            if ref is not None or args.grid
            else None
        )
        out = dict(
            gaussians=g.cpu().numpy(),
            synthesized=synth[0].cpu().numpy(),
            projections=proj.cpu().numpy(),
            geometry=geo.cpu().numpy(),
        )
        if vol is not None:
            out["volume"] = vol.cpu().numpy()
        dest = args.out / (path.stem + "_result.npz")
        if dest.resolve() == path.resolve():
            raise ValueError("Choose another output directory")
        np.savez_compressed(dest, **out)
        if args.action == "infer":
            print(dest)
            return
        x, y = proj[5:], images[5:]
        row = quality(x, y, args.span)
        row["measured_mae"] = (proj[:2] - images[:2]).abs().mean().item()
        if args.action == "eval" and args.lpips:

            def rgb(z):
                return (2 * z / args.span - 1)[:, None].expand(-1, 3, -1, -1)

            row["lpips"] = perceptual(rgb(x), rgb(y)).mean().item()
        if ref is not None:
            if vol.shape != ref.shape:
                raise ValueError("Expected cubic reference volume")
            vol = vol.cpu()
            row.update(
                {
                    "volume_" + k: v
                    for k, v in quality(vol, ref, args.volume_span).items()
                    if k == "ssim"
                }
            )
            row["volume_psnr"] = float(
                10
                * torch.log10(
                    args.volume_span**2 / (vol - ref).square().mean().clamp_min(1e-20)
                )
            )
            row["nrmse"] = float((vol - ref).norm() / ref.norm().clamp_min(1e-12))
        rows[path.stem] = row
    mean = {
        k: float(np.mean([r[k] for r in rows.values() if k in r]))
        for k in sorted(set().union(*rows.values()))
    }
    report = json.dumps(dict(objects=rows, mean=mean), indent=2, allow_nan=False)
    print(report)
    (args.out / "metrics.json").write_text(report)
    return mean
