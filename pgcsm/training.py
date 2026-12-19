"""Joint denoising and reprojection objective."""

import json
from contextlib import contextmanager
from dataclasses import asdict

import torch
from torch.utils.data import DataLoader

from .data import Objects, files, read
from .memory import memory_weights
from .model import network_precision
from .physics import render


@contextmanager
def selection_rng(device, seed):
    """Keep the random-ranking control from shifting subsequent diffusion draws."""
    if seed is None:
        yield
        return
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        if device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        else:
            torch.random.default_generator.manual_seed(seed)
        yield


def loss(model, images, geo, *, selection_seed=None):
    c = model.c
    b = len(images)
    pair, clean = images[:, :2], images[:, 2:5]
    t = torch.randint(1, c.steps + 1, (b,), device=images.device)
    a = model.ab[t, None, None, None]
    noise = torch.randn_like(clean)
    xt = a.sqrt() * clean + (1 - a).sqrt() * noise
    weights = memory_weights(pair, c)
    with selection_rng(images.device, selection_seed), network_precision(images.device):
        pred, eps = model.predict(pair, xt, geo, t, weights)
        g = model.decoder(torch.cat([pair, pred], 1), geo[:, :5])
    idx = [0, 1, *range(5, images.size(1))]
    proj = torch.stack([render(field, views[idx], c) for field, views in zip(g, geo)])
    err = (proj - images[:, idx]).abs().mean((-1, -2))
    measured = err[:, :2].mean(1)
    extra = err[:, 2:].mean(1)
    mse = (noise - eps).square().mean()
    total = mse + (a.flatten() * (c.lc * measured + c.lb * extra)).mean()
    return total, dict(
        mse=mse.item(), measured=measured.mean().item(), extra=extra.mean().item()
    )


@torch.no_grad()
def validate(model, paths, device, seed):
    """Measure held-out MAE with fixed noise without consuming training RNG."""
    model.eval()
    errors = []
    with selection_rng(device, seed):
        generator = torch.Generator(device=device).manual_seed(seed)
        for path in paths:
            im, geo, _ = read(path, model.c, "val")
            geo = geo.to(device)
            _, field = model.sample(
                im[None, :2].to(device), geo[None, :5], generator=generator
            )
            pred = render(field[0], geo[5:], model.c)
            errors.append((pred - im[5:].to(device)).abs().mean())
    return torch.stack(errors).mean().item()


def save(path, payload):
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def train(args, model, device, state):
    config = asdict(model.c)
    small = model.c.size == 32
    batch = args.batch or state.get("batch", 1 if small else 8)
    extra = args.extra or state.get("extra", 1)
    epochs = args.epochs or (1 if small else 300)
    start = state.get("epoch", 0)
    if epochs <= start:
        raise ValueError(f"--epochs must exceed completed epoch {start}")
    loader = DataLoader(
        Objects(args.data, model.c, extra),
        batch_size=batch,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=False,
    )
    val = files(args.data, "val") if args.validate_every else []
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr or 1e-4, weight_decay=0.01)
    best = state.get("best_mae", float("inf"))
    if state:
        if "opt" not in state:
            raise ValueError("Use last.pt to resume training")
        opt.load_state_dict(state.pop("opt"))
        if args.lr:
            for group in opt.param_groups:
                group["lr"] = args.lr
        torch.set_rng_state(state["rng"])
        if device.type == "cuda" and state["gpu"] is not None:
            torch.cuda.set_rng_state(state["gpu"], device)
    settings = dict(
        config=config,
        parameters=model.parameter_counts(),
        seed=args.seed,
        batch=batch,
        extra=extra,
        epochs=epochs,
        lr=opt.param_groups[0]["lr"],
        validate_every=args.validate_every,
        workers=args.workers,
        device=str(device),
        torch=str(torch.__version__),
        resume_epoch=start,
    )
    (args.out / "run.json").write_text(json.dumps(settings, indent=2) + "\n")
    with (args.out / "history.jsonl").open("a" if start else "w") as history:
        for epoch in range(start + 1, epochs + 1):
            model.train()
            sums = {}
            seen = 0
            for step, (im, geo) in enumerate(loader):
                opt.zero_grad(set_to_none=True)
                selection_seed = None
                if model.c.mode == "random":
                    selection_seed = (args.seed + epoch * len(loader) + step) % 2**63
                total, stats = loss(
                    model,
                    im.to(device, non_blocking=True),
                    geo.to(device, non_blocking=True),
                    selection_seed=selection_seed,
                )
                total.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float("inf"), error_if_nonfinite=True
                )
                opt.step()
                seen += len(im)
                for k, v in dict(
                    loss=total.item(), grad_norm=norm.item(), **stats
                ).items():
                    sums[k] = sums.get(k, 0.0) + len(im) * v
            row = {k: v / seen for k, v in sums.items()}
            row["epoch"] = epoch
            weights = dict(
                config=config, model=model.state_dict(), epoch=epoch, seed=args.seed
            )
            if val and (epoch % args.validate_every == 0 or epoch == epochs):
                score = validate(model, val, device, args.seed)
                row["val_mae"] = score
                if score < best:
                    best = score
                    save(args.out / "best.pt", dict(**weights, best_mae=best))
            save(
                args.out / "last.pt",
                dict(
                    **weights,
                    opt=opt.state_dict(),
                    batch=batch,
                    extra=extra,
                    best_mae=best,
                    rng=torch.get_rng_state(),
                    gpu=torch.cuda.get_rng_state(device)
                    if device.type == "cuda"
                    else None,
                ),
            )
            line = json.dumps(row, allow_nan=False)
            print(line, flush=True)
            print(line, file=history, flush=True)
