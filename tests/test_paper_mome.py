"""Numerical and dispatch checks for MambaWeave §3.3 (no pretrained weights)."""

import math
import unittest

import torch
import torch.nn.functional as F

from mambaweave.models.paper_mome import DeformableLineAttention, MoMELayer, _affine_scan


class TestMoME(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.tgt = torch.randn(5, 2, 8)
        self.tgt[:, :, 0] = torch.tensor([[1., -1.], [-2., 1.], [3., 1.], [-4., 1.], [-5., 1.]])
        self.inputs = dict(
            tgt=self.tgt,
            tgt_query_pos=torch.randn_like(self.tgt),
            tgt_reference_points=torch.rand(5, 2, 1, 4),
            memory=[torch.randn(4, 4, n) for n in (12, 4, 1)],
            memory_spatial_shapes=[(3, 4), (2, 2), (1, 1)],
        )

    def layer(self, mode="mome"):
        layer = MoMELayer(8, 2, 16, 0., "relu", 3, [4, 1, 1], mode)
        if layer.gate is not None:
            # Positive feature 0 -> Local, negative -> Global.
            with torch.no_grad():
                layer.gate[0].weight.zero_()
                layer.gate[0].weight[0, 0] = 1
                layer.gate[0].weight[1, 0] = -1
                layer.gate[2].weight.zero_()
                layer.gate[2].weight[:, :2].copy_(torch.eye(2))
        return layer

    def test_dispatch_order_shared_attention_ste_and_kl(self):
        layer = self.layer()
        calls, lines = [], []
        for i, expert in enumerate(layer.experts):
            expert.register_forward_pre_hook(
                lambda _, args, i=i: calls.append((i, args[0][0, :, 0].tolist()))
            )
        layer.cross_attn.register_forward_pre_hook(lambda _, args: lines.append(args[0].size(1)))
        output, loss, gates = layer(**self.inputs)
        self.assertEqual(calls, [(0, [1., 3.]), (1, [-2., -4., -5.]), (0, [1.] * 4), (1, [-1.])])
        self.assertEqual(lines, [2, 3, 4, 1])
        self.assertEqual(gates.shape, (2, 5, 2))
        expected = F.kl_div(torch.full((2, 2), -math.log(2)), gates.mean(1), reduction="batchmean")
        torch.testing.assert_close(loss, expected)

        # Algorithm 1 line 10. No KL term is included in this gradient.
        gates.retain_grad()
        grad = torch.randn_like(output)
        output.backward(grad)
        selected = F.one_hot(gates.argmax(-1), 2)
        scale = (grad * output.detach()).sum(-1).T
        torch.testing.assert_close(gates.grad, selected * scale[..., None])
        self.assertGreater(layer.gate[2].weight.grad.abs().sum().item(), 0)
        for direction in (layer.experts[1].interaction.forward_scan, layer.experts[1].interaction.reverse_scan):
            self.assertGreater(direction.x_proj.weight.grad.abs().sum().item(), 0)

    def test_empty_expert_and_endpoint_conditioning(self):
        layer = self.layer().eval()
        with torch.no_grad():
            layer.gate[0].weight.zero_()
            layer.gate[0].weight[1, -1] = 1.
            self.inputs["tgt_reference_points"][..., -1] = 1.
        calls = []
        layer.experts[0].register_forward_pre_hook(lambda *_: calls.append(0))
        output, _, gates = layer(**self.inputs)
        self.assertEqual(calls, [])
        self.assertTrue((gates.argmax(-1) == 1).all())
        # The hard forward value is identical to running the global expert only.
        single = self.layer("mamba").eval()
        single.experts[0].load_state_dict(layer.experts[1].state_dict())
        single.cross_attn.load_state_dict(layer.cross_attn.state_dict())
        reference, _, _ = single(**self.inputs)
        torch.testing.assert_close(output, reference)

    def test_masks_and_batch_isolation(self):
        mask = torch.zeros(5, 5, dtype=torch.bool)
        mask[2:, :2] = True
        padding = torch.zeros(2, 5, dtype=torch.bool)
        padding[1, 4] = True
        for mode in ("mamba", "transformer", "moe"):
            with self.subTest(mode=mode), torch.no_grad():
                layer = self.layer(mode).eval()
                inputs = dict(self.inputs, self_attn_mask=mask, tgt_key_padding_mask=padding)
                original, _, _ = layer(**inputs)
                inputs["tgt"] = self.tgt.clone()
                inputs["tgt"][:2, 0] += 20.
                inputs["tgt"][4, 1] -= 50.
                modified, _, _ = layer(**inputs)
                torch.testing.assert_close(original[2:, 0], modified[2:, 0])
                torch.testing.assert_close(original[:, 1], modified[:, 1])
                self.assertEqual(original[4, 1].abs().sum().item(), 0.)

    def test_bilinear_sampling_and_joint_softmax(self):
        layer = DeformableLineAttention(1, 1, 2, [2, 1])
        with torch.no_grad():
            layer.sampling_offsets.bias.copy_(torch.tensor([.25, .5, 0., .25, 0., 0.]))
            layer.attention_weights.bias.copy_(torch.tensor([1., 2., 3.]).log())
        query = torch.ones(1, 1, 1)
        endpoints = torch.tensor([[[.125, .25, .875, .25]]])
        memory = [torch.arange(8.).reshape(1, 1, 8), torch.full((1, 1, 4), 20.)]
        y = layer(query, endpoints, memory, [(2, 4), (2, 2)])
        # F0(x,y) = x + 4y. Ratios .25/.75, plus offsets, yield (1,.5),(2.25,.25).
        expected = (3 + 2 * 3.25 + 3 * 20) / 6
        torch.testing.assert_close(y, torch.full_like(y, expected))
        y.sum().backward()
        for projection in (layer.sampling_offsets, layer.sampling_ratios, layer.attention_weights):
            self.assertGreater(projection.weight.grad.abs().sum().item(), 0)

    def test_parallel_scan_matches_recurrence_and_gradients(self):
        for length in (2, 3, 16, 31, 1100):
            a = torch.rand(1, length, 2, 3, dtype=torch.double, requires_grad=True)
            b = torch.randn_like(a, requires_grad=True)
            previous = torch.zeros_like(b[:, 0])
            reference = []
            for decay, drive in zip(a.unbind(1), b.unbind(1)):
                previous = decay * previous + drive
                reference.append(previous)
            reference = torch.stack(reference, 1)
            actual = _affine_scan(a, b)
            torch.testing.assert_close(actual, reference)
            torch.testing.assert_close(
                torch.autograd.grad(actual.sum(), (a, b)),
                torch.autograd.grad(reference.sum(), (a, b)),
            )

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_amp(self):
        layer = self.layer().cuda()
        inputs = dict(self.inputs)
        for k in ("tgt", "tgt_query_pos", "tgt_reference_points"):
            inputs[k] = inputs[k].cuda()
        inputs["memory"] = [level.cuda() for level in inputs["memory"]]
        with torch.autocast("cuda", dtype=torch.float16):
            output, loss, _ = layer(**inputs)
            total = output[..., 0].sum() + loss
        total.backward()
        self.assertTrue(torch.isfinite(total))
        self.assertTrue(torch.isfinite(layer.gate[2].weight.grad).all())


if __name__ == "__main__":
    unittest.main()
