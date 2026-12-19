import json
import unittest
from dataclasses import asdict, replace
from pathlib import Path

import torch
from torch.nn.functional import normalize

from pgcsm import PGCSM, Config, orbit, tiny
from pgcsm.benchmark import benchmark
from pgcsm.memory import memory_weights, tss, write
from pgcsm.training import selection_rng


class PaperTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        self.c = tiny()
        self.pair = torch.rand(1, 2, 32, 32)
        self.geo = orbit([0, 90, 22.5, 45, 67.5], 32)[None]

    def test_independent_weights(self):
        self.pair[:, 1] = 0
        c = replace(self.c, sensitivity="uniform", protection_sensitivity="tss")
        w0, wh = memory_weights(self.pair, c)
        torch.testing.assert_close(w0, torch.ones_like(w0) / 128)
        torch.testing.assert_close(wh, tss(self.pair, self.c))
        self.assertEqual(wh[:, 64:].sum(), 0)
        q, k, v = torch.randn(3, 1, 2, 320, 8)
        k = normalize(k, dim=-1)
        r = torch.rand(1, 2, 320)
        _, info = write(q, k, v, r, (w0, wh), c, True)
        kc = k[:, :, :128]
        expected = kc.transpose(-1, -2) @ v[:, :, :128] / 128
        torch.testing.assert_close(info["m0"], expected)
        weights = wh[:, None, None, :]
        h = ((k @ kc.transpose(-1, -2)).square() * weights).sum(-1)
        torch.testing.assert_close(info["h"], h)
        change = kc @ info["m"] - kc @ info["m0"]
        drift = 0.5 * (wh[:, None, :, None] * change.square()).sum((-1, -2))
        torch.testing.assert_close(info["drift"], drift)
        with self.assertRaises(ValueError):
            replace(c, protection_sensitivity="invalid")

    def test_ranking_and_weight(self):
        q, k, v = torch.randn(3, 1, 2, 10, 8)
        k = normalize(k, dim=-1)
        r, w = torch.rand(1, 2, 10), torch.rand(1, 4).softmax(-1)

        def inspect(mode):
            return write(q, k, v, r, w, replace(self.c, mode=mode), True)[1]

        gain = inspect("gain")
        fixed = inspect("gain_reliable")
        torch.testing.assert_close(fixed["idx"], gain["idx"])
        torch.testing.assert_close(fixed["score"], gain["score"])
        torch.testing.assert_close(fixed["a"], r)
        torch.testing.assert_close(inspect("value")["score"], v.norm(dim=-1))
        diag = (w[:, None, :, None] * k[:, :, :4].square()).sum(2, keepdim=True)
        torch.testing.assert_close(
            inspect("diagonal")["h"], (k.square() * diag).sum(-1)
        )
        dense = write(q, k, v, r, w, replace(self.c, mode="dense"))
        torch.testing.assert_close(dense, q @ inspect("dense")["m"])

    def test_paper_parameters(self):
        path = Path(__file__).resolve().parents[1] / "configs" / "paper.json"
        model = PGCSM(Config(**json.loads(path.read_text())))
        counts = model.parameter_counts()
        self.assertEqual(
            counts["registered"], sum(p.numel() for p in model.parameters())
        )
        self.assertEqual(counts["active"], 51_088_405)
        self.assertEqual(
            sum(counts["registered_by_component"].values()), counts["registered"]
        )
        model.c.mode = "attention"
        self.assertEqual(model.parameter_counts()["active"], 50_691_337)

    def test_active_parameters(self):
        for mode in (
            "gain",
            "attention",
            "linear",
            "dense",
            "diagonal",
            "random",
            "value",
            "gain_reliable",
        ):
            with self.subTest(mode=mode):
                c = replace(self.c, mode=mode)
                model = PGCSM(c)
                images = torch.rand(1, 5, 32, 32)
                eps = model.noise(
                    images, self.geo, torch.tensor([5]), memory_weights(self.pair, c)
                )
                gaussians = model.decoder(images, self.geo)
                (eps.sum() + gaussians.sum()).backward()
                reached = sum(
                    p.numel() for p in model.parameters() if p.grad is not None
                )
                self.assertEqual(model.parameter_counts()["active"], reached)

    def test_legacy_config_and_sampling_rng(self):
        legacy = asdict(self.c)
        del legacy["protection_sensitivity"]
        model = PGCSM(Config(**legacy)).eval()
        copy = PGCSM(self.c).eval()
        copy.load_state_dict(model.state_dict(), strict=True)
        first = model.sample(
            self.pair, self.geo, generator=torch.Generator().manual_seed(7)
        )
        torch.rand(90)
        second = copy.sample(
            self.pair, self.geo, generator=torch.Generator().manual_seed(7)
        )
        torch.testing.assert_close(first, second)

    def test_cpu_benchmark(self):
        model = PGCSM(self.c).eval()
        report = benchmark(model, self.pair, self.geo, 1, 1, 19)
        self.assertIsNone(report["peak_allocated_bytes"])
        self.assertEqual(report["precision"], "fp32")
        self.assertGreater(report["block_ms"], 0)
        self.assertGreater(report["total_s"], 0)

    def test_random_ranking_does_not_advance_diffusion_rng(self):
        q, k, v = torch.randn(3, 1, 2, 10, 8)
        k = normalize(k, dim=-1)
        r, w = torch.rand(1, 2, 10), torch.rand(1, 4).softmax(-1)
        cfg = replace(self.c, mode="random")
        before = torch.get_rng_state()
        with selection_rng(q.device, 33):
            first = write(q, k, v, r, w, cfg, True)[1]
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        with selection_rng(q.device, 33):
            second = write(q, k, v, r, w, cfg, True)[1]
        torch.testing.assert_close(first["idx"], second["idx"])
