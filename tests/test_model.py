import unittest

import torch
from torch.nn.functional import normalize

from pgcsm.memory import tss, write
from pgcsm.model import PGCSM, Config, tiny
from pgcsm.physics import integral, orbit, rays, render, unpack, volume
from pgcsm.training import loss

torch.set_num_threads(4)


class Checks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        self.c = tiny()
        self.geo = orbit([0, 90, 22.5, 45, 67.5, 120], 32)
        self.g = torch.tensor(
            [[0.1, 0.05, -0.05, 0.15, 0.2, 0.35, 0.7, 0.4, 0.5, 0.1, 0.8]]
        )

    def test_tss(self):
        pair = torch.zeros(2, 2, 32, 32)
        pair[0, 0, :, 16:] = 1
        w = tss(pair, self.c)
        torch.testing.assert_close(w.sum(1), torch.ones(2))
        self.assertEqual(w[0, 64:].sum(), 0)
        torch.testing.assert_close(w[1], torch.full((128,), 1 / 128))

    def test_memory(self):
        q, k, v = torch.randn(3, 2, 3, 20, 8)
        k[:, :, 0] = 0
        k = normalize(k, dim=-1)
        w = torch.rand(2, 8).softmax(-1)
        r = torch.rand(2, 3, 20)
        out, info = write(q, k, v, r, w, self.c, True)
        h = ((k @ k[:, :, :8].transpose(-1, -2)).square() * w[:, None, None]).sum(-1)
        torch.testing.assert_close(info["h"], h)
        self.assertFalse((info["idx"] == 0).any())
        for i in info["idx"][0, 0]:
            e = v[0, 0, i] - k[0, 0, i] @ info["m0"][0, 0]
            a = info["a"][0, 0, i]
            ri = r[0, 0, i]
            gain = e.square().sum() * (
                ri - ri * (1 - a) ** 2 - a * a * (2 * h[0, 0, i] + 0.1)
            )
            torch.testing.assert_close(gain, info["score"][0, 0, i])
        self.assertEqual(out.shape, q.shape)
        self.assertTrue(torch.isfinite(out).all())

    def test_integral(self):
        o, d, lo, hi = [x[0, 15:16, 16:17] for x in rays(self.geo, 32)]
        actual = integral(self.g, o, d, lo, hi).squeeze()
        m, w, b = unpack(self.g)
        t = torch.linspace(lo.item(), hi.item(), 10001)
        r = (o + d * t[None, :, None] - m) @ w
        ref = torch.trapezoid(b * torch.exp(-0.5 * r.square().sum(-1)), t)
        torch.testing.assert_close(actual, ref.squeeze(), atol=1e-6, rtol=1e-5)

    def test_culling(self):
        g = self.g.clone().requires_grad_()
        g.data[:, 3:6] *= 0.3
        x = render(g, self.geo, self.c)
        v = volume(g, 16)
        self.c.cutoff = 0
        torch.testing.assert_close(x, render(g, self.geo, self.c), atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(v, volume(g, 16, 0), atol=1e-5, rtol=1e-5)
        x.sum().backward()
        self.assertTrue(torch.isfinite(g.grad).all())

    def test_training(self):
        model = PGCSM(self.c)
        total, _ = loss(model, torch.rand(2, 6, 32, 32), self.geo.repeat(2, 1, 1, 1))
        total.backward()
        for param in [
            model.blocks[0].mem.g[1].weight,
            model.decoder.end[-1].weight,
            model.head[-1].weight,
        ]:
            self.assertTrue(torch.isfinite(param.grad).all() and param.grad.norm() > 0)

    @torch.no_grad()
    def test_paper_shapes(self):
        c = Config()
        model = PGCSM(c).eval()
        geo = orbit([0, 90, 22.5, 45, 67.5], 256)[None]
        images = torch.rand(1, 5, 256, 256)
        eps = model.noise(images, geo, torch.tensor([500]), tss(images[:, :2], c))
        self.assertEqual(eps.shape, (1, 3, 256, 256))
        g = model.decoder(images, geo)
        self.assertEqual(g.shape, (1, 81920, 11))
        self.assertTrue(torch.isfinite(g).all())
        self.assertTrue((g[g[..., 10] > 0][:, :3].abs() <= 1.00001).all())
        proj = render(g[0], geo[0, :1], c)
        self.assertTrue(torch.isfinite(proj).all())


if __name__ == "__main__":
    unittest.main()
