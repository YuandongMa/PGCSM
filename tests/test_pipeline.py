import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from pgcsm import PGCSM, Config, tiny
from pgcsm.data import demo, files, read
from pgcsm.prepare import order
from pgcsm.training import validate


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.tmp = TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.c = tiny()
        demo(cls.root, cls.c)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_invalid_configuration(self):
        for bad in (
            dict(patch=3),
            dict(ratio=0),
            dict(mu=0),
            dict(base=7),
            dict(scale=float("nan")),
        ):
            with self.subTest(**bad), self.assertRaises(ValueError):
                Config(**bad)

    def test_view_order(self):
        angles = np.array([20, 350, 80, 12, 35, 58])
        np.testing.assert_array_equal(order(angles, 350, 3), [1, 2, 3, 4, 5, 0])
        with self.assertRaises(ValueError):
            order(angles, 350, 0.1)

    def test_split_overlap(self):
        with TemporaryDirectory() as root:
            for name in ("train", "test"):
                folder = Path(root) / name
                folder.mkdir()
                (folder / "duplicated.npz").touch()
            with self.assertRaisesRegex(ValueError, "overlap"):
                files(root, "train")

    def test_pair_only(self):
        im, geo, _ = read(self.root / "pair.npz", self.c, "infer")
        path = files(self.root, "test")[0]
        test, full_geo, _ = read(path, self.c, "eval")
        torch.testing.assert_close(test[:2], im)
        torch.testing.assert_close(full_geo, geo)
        with self.assertRaises(ValueError):
            read(path, self.c, "infer")

    def test_validation_rng(self):
        model = PGCSM(self.c)
        before = torch.get_rng_state()
        score = validate(model, files(self.root, "val"), torch.device("cpu"), 17)
        self.assertTrue(np.isfinite(score))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_memory_variants(self):
        im, geo, _ = read(self.root / "pair.npz", self.c, "infer")
        for mode in ("gain", "attention", "residual", "dense", "reliable"):
            cfg = tiny()
            cfg.mode = mode
            cfg.ddim = 1
            target, field = PGCSM(cfg).sample(im[None], geo[None, :5])
            self.assertTrue(
                torch.isfinite(target).all() and torch.isfinite(field).all()
            )
