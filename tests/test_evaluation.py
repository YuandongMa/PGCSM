import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from skimage.metrics import structural_similarity

from pgcsm import PGCSM, orbit, tiny
from pgcsm.evaluation import evaluate, volume_metrics
from pgcsm.run import parser


class EvaluationTests(unittest.TestCase):
    def test_volume_metrics_all_planes(self):
        torch.manual_seed(19)
        ref = torch.rand(32, 32, 32) * 2
        vol = ref.clone()
        vol[:8] *= 0.2
        vol[:, :4] *= 0.7
        seen = []

        def perceptual(x, y):
            self.assertEqual(x.shape[1], 3)
            self.assertLessEqual(len(x), 7)
            torch.testing.assert_close(x[:, 0], x[:, 2])
            torch.testing.assert_close(y[:, 0], y[:, 1])
            seen.append(x[:, 0])
            return (x - y).abs().mean((1, 2, 3), keepdim=True)

        scores = volume_metrics(vol, ref, 2.0, perceptual, batch_size=7)
        planes = [
            (s, t) for i in range(3) for s, t in zip(vol.unbind(i), ref.unbind(i))
        ]
        expected = [
            structural_similarity(
                s.numpy(),
                t.numpy(),
                data_range=2.0,
                gaussian_weights=True,
                sigma=1.5,
                use_sample_covariance=False,
            )
            for s, t in planes
        ]
        # The fixture must distinguish the new score from an axial-only result.
        self.assertGreater(abs(np.mean(expected[:32]) - np.mean(expected)), 1e-3)
        self.assertAlmostEqual(scores["volume_ssim"], np.mean(expected))
        torch.testing.assert_close(
            torch.cat(seen), torch.stack([s - 1 for s, _ in planes])
        )
        self.assertAlmostEqual(scores["volume_lpips"], (vol - ref).abs().mean().item())
        self.assertAlmostEqual(
            scores["volume_psnr"],
            10 * np.log10(4 / (vol - ref).square().mean().item()),
            places=5,
        )

    def test_evaluation_domains_and_counts(self):
        # No pretrained weights or network access required by the test suite.
        class Distance(torch.nn.Module):
            def forward(self, x, y):
                return (x - y).abs().mean((1, 2, 3))

        with TemporaryDirectory() as root:
            root = Path(root)
            (root / "test").mkdir()
            geometry = orbit([0, 90, 22.5, 45, 67.5, 110, 135], 32).numpy()
            images = np.zeros((7, 32, 32), dtype=np.float32)
            images[:2], images[2:5], images[5:] = 0.1, 1.0, 0.5
            for name in ("a", "b"):
                extra = (
                    {"volume": np.ones((32,) * 3, dtype=np.float32)}
                    if name == "a"
                    else {}
                )
                np.savez(
                    root / "test" / f"{name}.npz",
                    images=images,
                    geometry=geometry,
                    **extra,
                )
            args = parser().parse_args(
                [
                    "eval",
                    "--data",
                    str(root),
                    "--ckpt",
                    "unused.pt",
                    "--out",
                    str(root),
                    "--lpips",
                    "--span",
                    "2",
                    "--volume-span",
                    "5",
                    "--seed",
                    "19",
                ]
            )
            model = PGCSM(tiny())
            fake = SimpleNamespace(LPIPS=lambda **kwargs: Distance())
            with (
                patch.dict(sys.modules, {"lpips": fake}),
                patch(
                    "pgcsm.evaluation.render",
                    return_value=torch.zeros_like(torch.from_numpy(images)),
                ),
                patch("pgcsm.evaluation.volume", return_value=torch.zeros(32, 32, 32)),
                redirect_stdout(io.StringIO()),
            ):
                evaluate(args, model, torch.device("cpu"))
            report = json.loads((root / "metrics.json").read_text())
            self.assertEqual(report["counts"]["measured_mae"], 2)
            self.assertEqual(report["counts"]["volume_lpips"], 1)
            self.assertNotIn("volume_ssim", report["objects"]["b"])
            self.assertNotIn("volume_psnr", report["objects"]["b"])
            self.assertNotIn("volume_lpips", report["objects"]["b"])
            self.assertAlmostEqual(report["mean"]["measured_mae"], 0.1)
            self.assertAlmostEqual(report["mean"]["heldout_lpips"], 0.5)
            self.assertAlmostEqual(report["mean"]["volume_lpips"], 0.4, places=6)
            self.assertNotIn("lpips", report["mean"])
