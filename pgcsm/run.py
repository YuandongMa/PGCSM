"""Command-line entry points for PGCSM."""

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch

from .data import demo
from .model import PGCSM, Config, tiny


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def scale(value):
    n = float(value)
    if not math.isfinite(n) or n <= 0:
        raise argparse.ArgumentTypeError("expected a positive finite number")
    return n


def parser():
    root = argparse.ArgumentParser(
        prog="pgcsm", description="Dual-view X-ray reconstruction"
    )
    commands = root.add_subparsers(dest="action", required=True)
    for name, description in [
        ("demo", "Generate a small synthetic dataset"),
        ("train", "Fit the denoiser and Gaussian decoder"),
        ("infer", "Reconstruct one object from two projections"),
        ("eval", "Score held-out projections and optional volumes"),
    ]:
        p = commands.add_parser(name, help=description, description=description)
        if name != "infer":
            p.add_argument("--data", type=Path, default=Path("data"))
        if name == "demo":
            p.add_argument("--config", type=Path)
            continue
        p.add_argument("--out", type=Path, default=Path("runs"))
        p.add_argument("--seed", type=int)
        p.add_argument(
            "--device", default="cuda" if torch.cuda.is_available() else "cpu"
        )
        if name == "train":
            group = p.add_mutually_exclusive_group()
            group.add_argument(
                "--config", type=Path, help="Model JSON, defaults to the tiny preset"
            )
            group.add_argument("--resume", type=Path, help="Resume from last.pt")
            p.add_argument(
                "--epochs",
                type=positive,
                help="Total epochs including completed epochs",
            )
            p.add_argument("--batch", type=positive)
            p.add_argument(
                "--extra", type=positive, help="Additional supervision views per object"
            )
            p.add_argument("--lr", type=scale)
            p.add_argument(
                "--workers",
                type=positive,
                default=0,
                help="Data loader processes (default: in-process)",
            )
            p.add_argument(
                "--validate-every",
                type=positive,
                help="Select best.pt by validation MAE every N epochs",
            )
        else:
            p.add_argument("--ckpt", type=Path, required=True)
            p.add_argument(
                "--grid",
                type=positive,
                default=0,
                help="Export a cubic volume of this side length",
            )
            if name == "infer":
                p.add_argument("--input", type=Path, required=True)
            else:
                p.add_argument("--split", choices=["val", "test"], default="test")
                p.add_argument("--span", type=scale, default=1.0)
                p.add_argument("--volume-span", type=scale, default=1.0)
                p.add_argument(
                    "--lpips",
                    action="store_true",
                    help="Compute three-plane volume LPIPS and separate held-out LPIPS",
                )
                p.add_argument(
                    "--lpips-batch",
                    type=positive,
                    default=16,
                    help="Maximum number of slices per LPIPS forward pass",
                )
    return root


def main():
    args = parser().parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    path = getattr(args, "resume", None) or getattr(args, "ckpt", None)
    state = torch.load(path, map_location="cpu", weights_only=True) if path else {}
    if state:
        config = Config(**state["config"])
    else:
        config = (
            Config(**json.loads(args.config.read_text())) if args.config else tiny()
        )
    if args.action == "demo":
        return demo(args.data, config)
    if args.seed is None:
        args.seed = state.get("seed", 42)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed % 2**32)
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    model = PGCSM(config)
    if state:
        model.load_state_dict(state.pop("model"))
    model.to(device)
    if args.action == "train":
        from .training import train

        train(args, model, device, state)
    else:
        del state
        from .evaluation import evaluate

        evaluate(args, model, device)


if __name__ == "__main__":
    main()
