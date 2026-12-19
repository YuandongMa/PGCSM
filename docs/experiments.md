# Model and experiments

| Parameter | tiny | paper |
| --- | ---: | ---: |
| Detector side | 32 | 256 |
| Patch side | 4 | 16 |
| Blocks / width / heads | 2 / 48 / 3 | 12 / 384 / 6 |
| Query count per head | 320 | 1,280 |
| Selected pairs per head | 80 | 320 |
| Forward / reverse steps | 32 / 5 | 1,000 / 50 |
| Gaussian slots | 1,280 | 81,920 |

## Reconstruction

1. **Sensitivity** — `pgcsm/memory.py` smooths measured images with a 5 × 5 Gaussian, computes normalized Sobel gradients and estimates noise from a diagonal difference filter with 7 × 7 local MAD. Both views share one normalization maximum. Zero response produces uniform patch weights.
2. **Structural memory** — Each head builds M0 and Hs from measured tokens. With reliability R, residual energy E and interference h, the rank score is R²E / (R + λh + μ). The same indices select keys and residuals. The write coefficient is R / (R + λh + μ). All queries read the updated matrix.
3. **View synthesis** — `pgcsm/model.py` keeps convolutional neighborhoods within a detector grid. The memory gates the local branch. Deterministic DDIM updates the three target grids and preserves the input pair.
4. **Projection** — `pgcsm/physics.py` places each center between ray entry and exit. Each Gaussian row stores x, y, z, three scales, quaternion w, x, y, z and peak attenuation. Rays missing the box receive zero weight. Projection integrates the anisotropic field over each finite segment.
5. **Training** — `pgcsm/training.py` combines noise MSE with signal-weighted measured and additional projection MAE. AdamW defaults to learning rate 0.0001 and weight decay 0.01. Supported CUDA devices use BF16 autocast for the network and FP32 for memory statistics and rendering.

## Controlled changes

Copy a JSON preset and train each variant in its own directory. Use matching seeds, splits, timesteps and evaluation ranges.

| Field | Values |
| --- | --- |
| mode | `gain` (PGCSM), `dense`, `attention`, `linear`, `diagonal`, or a Table VI rule below |
| sensitivity | Weights for M0 in Eq. (7). Choose `tss`, `uniform` or `gradient` |
| protection_sensitivity | Weights for Hs in Eq. (8). Same choices. Omit or set to `null` to reuse the M0 weights |
| ratio | Fraction of pairs retained, rounded up |
| protection, mu | Interference penalty and regularizer |
| eta0, eta | Initialization and aggregate update scales |
| lc, lb | Measured and additional projection loss weights |
| cutoff | Gaussian tail cutoff in standard deviations. Zero disables culling |

For Table V, set `protection` to zero to disable the penalty. A uniform Hs still penalizes drift when `protection` is positive. For example, set `"sensitivity": "tss"`, `"protection_sensitivity": "uniform"` and `"protection": 2` for TSS initialization with uniform protection. Existing configurations keep their shared weights.

For Table VI the following modes select the same number of pairs per head. All positions read the memory.

| Mode | Ranking | Weight |
| --- | --- | --- |
| `random` | Uniform random scores | R |
| `value` | Value norm | R |
| `residual` | E | R |
| `reliable` | R E | R |
| `gain_reliable` | G | R |
| `gain` | G | R / (R + λh + μ) |

With identical features and reliability, the last two modes select the same indices. For a fixed-input diagnostic, `write(..., inspect=True)` returns indices, coefficients and the per-object, per-head drift in Eq. (8) for the **aggregate** update.

## Evaluation

Use validation for selection and reserve the test split for final reporting. Fix the seed and noise schedule across variants. Validation samples with an isolated RNG and averages held-out MAE equally across objects. Parallel reductions can introduce floating-point variation. For stricter CPU comparisons set OMP_NUM_THREADS=1 and MKL_NUM_THREADS=1.

The evaluator stores per-object values in `objects`, valid object counts in `counts` and unweighted object averages in `mean`. The Table II columns map to these keys.

| Key | Definition |
| --- | --- |
| `volume_psnr` | A single MSE over all voxels of each aligned 3D volume, converted to dB before averaging objects |
| `volume_ssim` | Mean 2D SSIM over axial, coronal and sagittal slices, using Gaussian weights with σ = 1.5 |
| `volume_lpips` | Mean AlexNet LPIPS over the same three stacks with replicated grayscale channels, enabled by `--lpips` |
| `measured_mae` | Mean absolute difference between the rendered Gaussian field and the two input projections C |

Volume arrays follow [z, y, x] order. Each of the three planes has equal weight. Only objects with a reference volume contribute to the volume scores and to `nrmse`. Exporting an unreferenced grid does not add a score. `heldout_psnr`, `heldout_ssim` and optional `heldout_lpips` use only angles U after the two inputs and three synthesis targets. Each object contributes one average across its held-out angles.

Set `--volume-span` and `--span` to the fixed volume and projection ranges respectively. LPIPS maps intensities in [0, range] to [-1, 1] without per-slice rescaling. AlexNet needs at least 31 pixels per side and may download weights on first use. Lower `--lpips-batch` to reduce memory. Each slice retains the same weight in a partial final batch.

### Migrating to metrics schema 2

The old `psnr`, `ssim` and `lpips` fields referred to held-out projections. Their new names start with `heldout_`. Earlier `volume_ssim` used axial slices alone. Re-run evaluation for every variant on the same split with reference volumes and `--lpips`. Earlier JSON summaries cannot supply the missing planes or volume LPIPS. Checkpoints keep their tensor names and shapes. Evaluation uses a dedicated generator for initial DDIM noise, so enabling LPIPS no longer changes the noise draws. Inference and validation now use the training precision policy on supported CUDA devices.

## Model size and timing

```bash
python -m pgcsm.benchmark --config configs/paper.json
python -m pgcsm.benchmark --config configs/paper.json --mode attention
python -m pgcsm.benchmark --ckpt runs/paper/best.pt --input pair.npz \
  --device cuda --seed 42 --warmup 3 --repeats 10
```

The command counts the instantiated model including the decoder. `registered` includes every parameter saved with the architecture. `active` excludes the unused reliability modules in full and linear attention. Both counts and a component breakdown are also recorded in `run.json` and `metrics.json`.

| Interaction in this release | Registered | Active |
| --- | ---: | ---: |
| `gain`, `diagonal`, `dense` | 51,088,405 | 51,088,405 |
| `attention`, `linear` | 51,088,405 | 50,691,337 |

These counts apply to the public `configs/paper.json` architecture with full-channel 3 × 3 local convolutions and 4× FFNs. They differ from the parameter totals in Table IX. Use the counts from the actual checkpoint for comparisons. `diagonal` uses only the diagonal of Hs. The linear baseline uses the normalized ELU + 1 kernel. `--mode` applies only to fresh models built from a configuration.

Timing requires an inference pair. Use one trained checkpoint per mode and identical inputs, hardware and settings. Batch size is one. `total_s` covers device-resident input preprocessing through the final Gaussian set, excluding file I/O, voxel sampling and projection. `block_ms` measures the full block at zero-based index layers // 2 using its last DDIM step inputs. The benchmark averages synchronized measurements after warmup and reports the maximum CUDA peak allocation in bytes across full runs. CPU runs report a null peak. The output records precision and the configured DDIM step count.

## Implementation choices

The intermediate angles, shared U-Net channel widths, scale factor 8/H, linear direction embedding, learned patch positions, reliability MLP, cosine offset 0.008, final beta cap 0.999 and one additional supervision view are implementation choices. The reference renderer uses 4 × 4 tiles, conservative candidate selection and backward recomputation for large fields. The default five-sigma cutoff approximates far tails. Full enumeration is expensive. Hardware requirements and benchmark accuracy must be measured on the intended scanner data and hardware.
