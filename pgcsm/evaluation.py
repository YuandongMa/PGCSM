"""Object-level volume and reprojection metrics (Table II)."""

import json

import numpy as np
import torch
from skimage.metrics import structural_similarity

from .data import files, read
from .model import use_bf16
from .physics import render, volume


def slice_ssim(x, y, span):
    scores = [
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
    return float(np.mean(scores))


def slice_lpips(x, y, span, perceptual, batch_size, device):
    # AlexNet needs at least 31 pixels per side to reach its last feature map.
    if min(x.shape[-2:]) < 31:
        raise ValueError("AlexNet LPIPS needs slices of at least 31 x 31 pixels")

    def rgb(z):
        return (2 * z.to(device) / span - 1)[:, None].expand(-1, 3, -1, -1)

    # Weight every slice equally, including those in a short last batch.
    scores = []
    for a, b in zip(x.split(batch_size), y.split(batch_size)):
        scores.append(perceptual(rgb(a), rgb(b)).flatten())
    return torch.cat(scores).mean().item()


@torch.no_grad()
def volume_metrics(vol, ref, span, perceptual=None, batch_size=16, device="cpu"):
    """Compute one PSNR per volume and average 2D scores over all three planes."""
    if vol.ndim != 3 or vol.shape != ref.shape:
        raise ValueError("Expected aligned [z, y, x] volumes of the same shape")
    vol, ref = vol.cpu(), ref.cpu()
    error = vol - ref
    mse = error.square().mean().clamp_min(1e-20)
    scores = {
        "volume_psnr": (10 * torch.log10(span**2 / mse)).item(),
        "nrmse": (error.norm() / ref.norm().clamp_min(1e-12)).item(),
    }
    ssim, lpips = [], []
    for axis in range(3):  # axial, coronal, sagittal
        x, y = vol.movedim(axis, 0), ref.movedim(axis, 0)
        ssim.append(slice_ssim(x, y, span))
        if perceptual is not None:
            lpips.append(slice_lpips(x, y, span, perceptual, batch_size, device))
    scores["volume_ssim"] = float(np.mean(ssim))
    if lpips:
        scores["volume_lpips"] = float(np.mean(lpips))
    return scores


@torch.no_grad()
def evaluate(args, model, device):
    c = model.c
    model.eval()
    perceptual = None
    if args.action == "eval" and args.lpips:
        import lpips

        with torch.random.fork_rng(devices=[]):
            perceptual = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    # Loading LPIPS and constructing a variant can consume random numbers.
    # Keep the initial DDIM noise identical across runs on the same split.
    generator = torch.Generator(device=device).manual_seed(args.seed)
    rows = {}
    for path in files(args.data, args.split) if args.action == "eval" else [args.input]:
        images, geo, ref = read(path, c, args.action)
        images, geo = images.to(device), geo.to(device)
        synth, g = model.sample(images[None, :2], geo[None, :5], generator=generator)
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

        # C = measured pair, T = three targets, U = held-out angles.
        x, y = proj[5:], images[5:]
        mse = (x - y).square().mean((-1, -2)).clamp_min(1e-20)
        row = {
            "measured_mae": (proj[:2] - images[:2]).abs().mean().item(),
            "heldout_psnr": (10 * torch.log10(args.span**2 / mse)).mean().item(),
            "heldout_ssim": slice_ssim(x, y, args.span),
        }
        if perceptual is not None:
            row["heldout_lpips"] = slice_lpips(
                x, y, args.span, perceptual, args.lpips_batch, device
            )
        if ref is not None:
            row.update(
                volume_metrics(
                    vol, ref, args.volume_span, perceptual, args.lpips_batch, device
                )
            )
        rows[path.stem] = row

    columns = {
        k: [r[k] for r in rows.values() if k in r]
        for k in sorted(set().union(*rows.values()))
    }
    mean = {k: float(np.mean(v)) for k, v in columns.items()}
    report = json.dumps(
        dict(
            schema_version=2,
            parameters=model.parameter_counts(),
            settings=dict(
                split=args.split,
                seed=args.seed,
                span=args.span,
                volume_span=args.volume_span,
                lpips="alex" if perceptual is not None else None,
                precision="bf16-mixed" if use_bf16(device) else "fp32",
            ),
            objects=rows,
            counts={k: len(v) for k, v in columns.items()},
            mean=mean,
        ),
        indent=2,
        allow_nan=False,
    )
    print(report)
    (args.out / "metrics.json").write_text(report)
    return mean
