"""Count actual model parameters and optionally time Table IX inference."""

import argparse
import json
import statistics
import time
from dataclasses import asdict
from pathlib import Path

import torch

from .data import read
from .model import PGCSM, Config, network_precision, use_bf16
from .run import positive


def measure(fn, device, warmup, repeats):
    for _ in range(warmup):
        fn()
    elapsed, peaks = [], []
    for _ in range(repeats):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        fn()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed.append(time.perf_counter() - start)
        if device.type == "cuda":
            peaks.append(torch.cuda.max_memory_allocated(device))
    return statistics.mean(elapsed), max(peaks, default=None)


@torch.inference_mode()
def benchmark(model, pair, geo, warmup, repeats, seed):
    """Time device-resident inputs through decoding, excluding rendering and I/O."""
    device = pair.device
    generator = torch.Generator(device=device).manual_seed(seed)

    def sample():
        model.sample(pair, geo, generator=generator)

    total, peak = measure(sample, device, warmup, repeats)

    # Capture a real block input outside the timed end-to-end region.
    index = len(model.blocks) // 2
    block = model.blocks[index]
    inputs = None

    def capture(module, args):
        nonlocal inputs
        inputs = args

    handle = block.register_forward_pre_hook(capture)
    try:
        sample()
    finally:
        handle.remove()
    with network_precision(device):
        seconds, _ = measure(lambda: block(*inputs), device, warmup, repeats)
    return dict(
        batch=1,
        warmup=warmup,
        repeats=repeats,
        device=str(device),
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        precision="bf16-mixed" if use_bf16(device) else "fp32",
        block_index=index,
        block_ms=1000 * seconds,
        total_s=total,
        peak_allocated_bytes=peak,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path, help="JSON preset for a fresh model")
    source.add_argument("--ckpt", type=Path, help="Existing checkpoint with config")
    parser.add_argument("--mode", help="Override interaction for a fresh model")
    parser.add_argument(
        "--input", type=Path, help="Inference pair NPZ to enable timing"
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--warmup", type=positive, default=3)
    parser.add_argument("--repeats", type=positive, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.ckpt:
        if args.mode is not None:
            parser.error("--mode requires --config")
        state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
        model = PGCSM(Config(**state["config"]))
        model.load_state_dict(state["model"])
        del state
    else:
        options = json.loads(args.config.read_text())
        if args.mode is not None:
            options["mode"] = args.mode
        model = PGCSM(Config(**options))
    report = dict(
        config=asdict(model.c),
        parameters=model.parameter_counts(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        seed=args.seed,
        checkpoint=str(args.ckpt) if args.ckpt else None,
    )
    if args.input:
        images, geo, _ = read(args.input, model.c, "infer")
        report["timing"] = benchmark(
            model.eval().to(args.device),
            images[None].to(args.device),
            geo[None, :5].to(args.device),
            args.warmup,
            args.repeats,
            args.seed,
        )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
