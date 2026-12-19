# PGCSM

**Physics-Guided Cross-View Structural Memory for Dual-View X-Ray 3D Reconstruction**

PGCSM reconstructs a 3D attenuation field from two calibrated cone-beam projections. A conditional diffusion transformer synthesizes three intermediate views. A ray-conditioned U-Net decodes the five views into anisotropic Gaussians. A differentiable projector integrates each Gaussian over finite ray segments.

[Data format](docs/data.md) · [Model and experiments](docs/experiments.md) · [Tests](tests/)


## Installation

Use Python 3.10–3.12. Run these commands from the repository root in a fresh virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -e .
pgcsm --help
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. For a CPU installation, replace `cu124` with `cpu`. Install the optional perceptual metric with `python -m pip install -e ".[lpips]"`.

## Quick start

```bash
pgcsm demo --data demo_data
pgcsm train --data demo_data --out demo_run --validate-every 1
pgcsm infer --input demo_data/pair.npz --ckpt demo_run/best.pt --out demo_run --grid 32
pgcsm eval --data demo_data --ckpt demo_run/best.pt --out demo_run
```

These commands run the 32 × 32 preset on four synthetic objects. The single training epoch checks the pipeline. Its scores do not estimate reconstruction quality on real scans. Run `sh scripts/smoke.sh` for the same sequence without installing console entry points.

## Training

Prepare [calibrated scans](docs/data.md) before starting a full run.

```bash
pgcsm train --config configs/paper.json --data data --out runs/paper \
  --epochs 300 --batch 8 --extra 1 --validate-every 10 --seed 42

pgcsm train --resume runs/paper/last.pt --data data --out runs/paper \
  --epochs 300 --validate-every 10
```

Use a separate output directory per experiment. The trainer records resolved settings in `run.json` and appends one line per epoch to `history.jsonl`. It saves `last.pt` after each epoch. With validation enabled, the lowest mean validation projection MAE determines `best.pt`. Only `last.pt` includes optimizer and RNG state. The epoch argument includes completed epochs.

## Reconstruction and evaluation

```bash
pgcsm infer --ckpt runs/paper/best.pt --input pair.npz --grid 256 --out runs/recon
pgcsm eval --ckpt runs/paper/best.pt --data data --split test \
  --span 1 --volume-span 1 --out runs/test
```

Each `*_result.npz` contains the Gaussian parameters, synthesized views, calibrated geometry and rendered projections. Specify `--grid` to export a volume. Evaluation uses the reference grid when available and writes per-object scores, valid object counts and means to `metrics.json`.

For all four Table II metrics, install the LPIPS extra and supply reference volumes. Keep both intensity ranges fixed within a dataset. The commands below assume unit ranges.

```bash
python -m pip install -e ".[lpips]"
pgcsm eval --ckpt runs/paper/best.pt --data data --split test --seed 42 \
  --span 1 --volume-span 1 --lpips --lpips-batch 16 --out runs/test_v2
```

Read `volume_psnr`, `volume_ssim`, `volume_lpips` and `measured_mae` from `mean`. SSIM and LPIPS cover axial, coronal and sagittal slices. Scores named `heldout_*` evaluate projections at other angles. **Re-evaluate older results** before using them for Table II. See [metric definitions and migration](docs/experiments.md#evaluation).

To inspect a configuration or time a checkpoint on a calibrated pair, use the [benchmark](docs/experiments.md#model-size-and-timing).

```bash
python -m pgcsm.benchmark --config configs/paper.json
python -m pgcsm.benchmark --ckpt runs/paper/best.pt --input pair.npz
```

The following example reads a central slice from the demo output.

```python
import numpy as np

with np.load("demo_run/pair_result.npz") as result:
    attenuation = result["volume"]  # [z, y, x]
    central_slice = attenuation[attenuation.shape[0] // 2]
    print(central_slice.shape, result["gaussians"].shape)
```

## Development

```bash
python -m pip install -e ".[dev]"
ruff check .
ruff format --check .
python -m unittest discover -v
```

The test suite covers the analytic integral, memory gain, geometry, split isolation, validation RNG state, differentiability, and a 256 × 256 forward pass. The GitHub Actions workflow also runs the synthetic training and inference pipeline.
