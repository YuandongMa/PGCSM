# Calibrated projections

## Split objects first

Store one NumPy archive per object in `data/train`, `data/val` or `data/test`. Use a unique file stem across all splits. Keep all scans, crops and renderings derived from one source volume together. The loader detects duplicate stems but cannot identify renamed derivatives.

Reserve one fifth of DuaVXR objects for testing and draw the validation subset from the remainder. Keep all scans from one LIDC-IDRI patient together. Train separately on Walnut with a fixed source trajectory and group the data by walnut. Record the actual split IDs, exclusions and acquisition geometry alongside each experiment.

## Archive schema

| Key | Shape | Interpretation |
| --- | --- | --- |
| images | [M,H,W] | Float32 grayscale projections, common dataset intensity mapping |
| geometry | [V,4,3] | Source, detector center, column step and row step per view |
| angles | [V] | Degrees in acquisition order, required only by the preparation command |
| volume | [D,D,D] | Optional finite attenuation reference sampled at voxel centers in z,y,x order, D >= 11 |

The model consumes square images with the configured side length. For training and scoring, M = V >= 6. The first two views are the measured pair. The next three provide target geometry and training targets. Remaining views supply additional training supervision or held-out scores. Only the measured images and first five geometries enter the reverse process at evaluation.

For inference, M = 2 and V >= 5. Any geometry after the fifth describes an additional output projection. Full scans are rejected by the inference command to make accidental use of target images easy to detect.

## Coordinate system

The reconstruction box spans [-1,1] on each axis. Subtract the physical box center from each position and divide by the half-side length L. Divide detector step vectors by L and multiply physical attenuation coefficients by L to preserve line integrals. For zero-based row i and column j, the detector point is

```text
center + (j - (W-1)/2) * column_step + (i - (H-1)/2) * row_step
```

Encode principal-point offsets in the detector center. The projector assumes point sources and planar detectors. Use measured scanner calibration for acquired data.

## Conversion

Save a scan with images, geometry and angles in the same acquisition order. The converter chooses the nearest distinct views to offsets 0, 90, 22.5, 45 and 67.5 degrees, with a default tolerance of 3 degrees. It preserves the measured directions, resizes the detector and adjusts both pixel step vectors. It refuses to overwrite existing archives.

```bash
pgcsm-prepare scans/A.npz data/train/A.npz --size 256 --reference 0
pgcsm-prepare scans/B.npz data/test/B.npz --size 256 --reference 0
pgcsm-prepare scans/B.npz pair.npz --size 256 --reference 0 --pair
```

For preselected input pairs, directly write the archive. This example assumes a simulated circular trajectory and an existing file containing two float32 images.

```python
import numpy as np
from pgcsm import orbit

images = np.load("two_projections.npy")
assert images.shape == (2, 256, 256)
geometry = orbit([0, 90, 22.5, 45, 67.5, 135], 256).numpy()
np.savez("pair.npz", images=images, geometry=geometry)
```

## Intensities

Apply dark and flat field corrections to detector counts first. For line integral p the available rendering conventions are `linear` (p / scale), `transmission` (exp(-p)) and `inverted` (1 - exp(-p)). Use one mapping for the entire dataset. Unknown image postprocessing requires calibration before quantitative comparison.
