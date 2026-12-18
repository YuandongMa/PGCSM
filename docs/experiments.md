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

Copy a JSON preset, change one parameter and train each variant in its own directory. Use matching seeds, splits, timesteps and evaluation ranges.

| Field | Values |
| --- | --- |
| mode | gain, dense, residual, reliable, attention |
| sensitivity | tss, uniform, gradient |
| ratio | Fraction of pairs retained, rounded up |
| protection, mu | Interference penalty and regularizer |
| eta0, eta | Initialization and aggregate update scales |
| lc, lb | Measured and additional projection loss weights |
| cutoff | Gaussian tail cutoff in standard deviations. Zero disables culling |

## Evaluation

Use validation for selection and reserve the test split for final reporting. Fix the seed and noise schedule across variants. Validation samples with an isolated RNG and averages held-out MAE equally across objects. Parallel reductions can introduce floating-point variation. For stricter CPU comparisons set OMP_NUM_THREADS=1 and MKL_NUM_THREADS=1.

Projection PSNR and SSIM average over held-out directions within each object, then over objects. Measured MAE compares reprojected images with the original pair. Volume PSNR uses all voxels, SSIM averages axial slices, and NRMSE divides the error norm by the reference norm. Only objects with reference volumes contribute to volume scores. Specify fixed dynamic ranges with --span and --volume-span. Optional --lpips uses AlexNet with replicated grayscale channels and expects images in [0, span]. The first use may require downloading weights.

## Implementation choices

The intermediate angles, shared U-Net channel widths, scale factor 8/H, linear direction embedding, learned patch positions, reliability MLP, cosine offset 0.008, final beta cap 0.999 and one additional supervision view are implementation choices. The reference renderer uses 4 × 4 tiles, conservative candidate selection and backward recomputation for large fields. The default five-sigma cutoff approximates far tails. Full enumeration is expensive. Hardware requirements and benchmark accuracy must be measured on the intended scanner data and hardware.
