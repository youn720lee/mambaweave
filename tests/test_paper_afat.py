"""Direct checks of MambaWeave Eqs. (1)–(8) and the Table 3 stages."""

import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from mambaweave.models.paper_afat import AFAT, Wavelet


class AFATTests(unittest.TestCase):
    def test_haar_stride_two_and_tied_adjoint(self):
        wavelet = Wavelet(3).double()
        low, high = torch.tensor([[1., 1.], [1., -1.]], dtype=torch.double)
        haar = torch.stack([torch.outer(a, b) for a in (low, high) for b in (low, high)])
        expected = F.interpolate(haar[None] / 2, scale_factor=2, mode="bilinear",
                                 align_corners=False)
        torch.testing.assert_close(wavelet.filters, expected.expand(3, -1, -1, -1))

        # Verify channel and band ordering after the initially identical channels diverge.
        with torch.no_grad():
            wavelet.filters.normal_()
        for h, w in [(8, 10), (7, 8), (5, 9), (1, 1)]:
            x = torch.randn(2, 3, h, w, dtype=torch.double, requires_grad=True)
            bands = wavelet(x)
            padded = F.pad(x, (1, 1 + w % 2, 1, 1 + h % 2))
            for i in range(3):
                dense = F.conv2d(padded[:, i:i+1], wavelet.filters[i, :, None])
                torch.testing.assert_close(bands[:, :, i], dense[:, :, ::2, ::2])
            v = torch.randn_like(bands)
            adjoint, = torch.autograd.grad(bands, x, grad_outputs=v)
            torch.testing.assert_close(wavelet.inverse(v, (h, w)), adjoint)
            # Synthesis must backpropagate into the analysis weights even with fixed bands.
            wavelet.inverse(v, (h, w)).square().mean().backward()
            self.assertGreater(wavelet.filters.grad.norm(), 0)
            wavelet.zero_grad()

    def test_training_objectives_and_gradients(self):
        model = AFAT([4, 8])
        features = [torch.randn(2, 4, 9, 7), torch.randn(2, 8, 4, 4)]
        with torch.no_grad():
            model.levels[0].wavelet.filters[0].normal_()
        outputs, aux = model(features)
        ortho, recon = [], []
        for level, x, y in zip(model.levels, features, outputs):
            self.assertEqual(x.shape, y.shape)
            filters = level.wavelet.filters.flatten(2)
            errors = [torch.linalg.matrix_norm(f @ f.T - torch.eye(4)) ** 2 for f in filters]
            ortho.append(torch.stack(errors).mean())
            raw = level.wavelet.inverse(level.wavelet(x), x.shape[-2:])
            recon.append((raw - x).abs().mean())
        self.assertEqual(set(aux), {"loss_ortho", "loss_recon"})
        torch.testing.assert_close(aux["loss_ortho"], torch.stack(ortho).mean())
        torch.testing.assert_close(aux["loss_recon"], torch.stack(recon).mean())
        (sum(y.square().mean() for y in outputs) + sum(aux.values())).backward()
        for name, param in model.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(torch.isfinite(param.grad).all(), name)

    @torch.no_grad()
    def test_refinement_and_gated_fusion(self):
        model = AFAT([8]).eval()
        level = model.levels[0]
        x = torch.randn(2, 8, 5, 7)
        raw = level.wavelet(x)
        pooled = raw.flatten(1, 2).mean((-2, -1), keepdim=True)
        gated = raw.flatten(1, 2) * level.band_gate(pooled)
        gated = gated * level.cross_gate(gated.mean((-2, -1), keepdim=True))
        # Running each band by itself gives the same result as the packed block.
        bands = torch.cat([level.transformer(b[:, None]) for b in gated.chunk(4, 1)], 1)
        ref = level.refine
        self.assertEqual(ref.horizontal.weight.shape, (8, 1, 1, 7))
        self.assertEqual(ref.vertical.weight.shape, (8, 1, 7, 1))
        self.assertEqual(ref.fusion[0].kernel_size, (1, 1))
        ll, lh, hl, hh = bands.unbind(1)
        lh, hl = ref.horizontal(lh), ref.vertical(hl)
        f = ref.fusion(torch.cat((lh, hl), 1))
        c = f * ref.continuity(f)
        refined = torch.stack((ll, lh + 0.2*c, hl + 0.2*c, hh * ref.edge(hh).sigmoid()), 1)
        freq = level.wavelet.inverse(refined, x.shape[-2:])
        gamma = level.fusion_gate(torch.cat((F.adaptive_avg_pool2d(freq, 1),
                                             F.adaptive_max_pool2d(freq, 1)), 1))
        with patch.object(level.wavelet, "inverse", wraps=level.wavelet.inverse) as inverse:
            outputs, aux = model([x])
            self.assertEqual(aux, {})
            self.assertEqual(inverse.call_count, 1)
        torch.testing.assert_close(outputs[0], gamma * freq + (1 - gamma) * x)

        for stage, expected_bands in [("wavelet", raw), ("channel", bands), ("line", refined)]:
            ablation = AFAT([8], stage=stage).eval()
            ablation.load_state_dict(model.state_dict(), strict=False)
            expected = level.wavelet.inverse(expected_bands, x.shape[-2:])
            torch.testing.assert_close(ablation([x])[0][0], expected)


if __name__ == "__main__":
    unittest.main()
