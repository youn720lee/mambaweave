"""End-to-end checks with synthetic inputs and no network or dataset dependency."""
import unittest
from pathlib import Path

import torch
from torchvision.ops import sigmoid_focal_loss

from mambaweave.models.criterion import build_criterion
from mambaweave.models.linea import build_linea
from mambaweave.api import config_path
from mambaweave.util.slconfig import SLConfig


def config(size="n"):
    cfg = SLConfig.fromfile(config_path(size))
    cfg.pretrained = False
    return cfg


class MambaWeaveTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)

    def test_section_4_variants(self):
        for size, backbone, width, depth, ffn, c in [
            ("n", "B0", 128, 3, 512, 256), ("s", "B1", 256, 3, 512, 256),
            ("m", "B2", 256, 4, 512, 384), ("l", "B4", 256, 6, 1024, 512),
        ]:
            with self.subTest(size=size):
                cfg = config(size)
                self.assertEqual(cfg.backbone, "HGNetv2_" + backbone)
                self.assertEqual(cfg.in_channels_encoder, [c, 2*c, 4*c])
                self.assertEqual((cfg.hidden_dim, cfg.dec_layers, cfg.eval_idx, cfg.dim_feedforward),
                                 (width, depth, depth-1, ffn))
                self.assertEqual((cfg.nheads, cfg.dec_n_points), (8, [4, 1, 1]))
                self.assertEqual((cfg.num_queries, cfg.dn_number), (1100, 0))
                self.assertEqual((cfg.single_scale, cfg.eval_spatial_size), (True, (640, 640)))
                self.assertEqual((cfg.afat_stage, cfg.paper_decoder), ("full", "mome"))
                self.assertEqual(cfg.weight_dict, dict(loss_logits=2, loss_line=5,
                                                       loss_ortho=.05, loss_recon=.01, loss_balance=.01))

    def test_baseline_no_annotations_on_cpu(self):
        cfg = SLConfig.fromfile(Path(config_path("n")).with_name("linea_n.py"))
        cfg.pretrained = False
        cfg.num_queries = 16
        cfg.eval_spatial_size = (64, 96)
        model, _ = build_linea(cfg)
        targets = [dict(labels=torch.empty(0, dtype=torch.long), lines=torch.empty(0, 4))
                   for _ in range(2)]
        outputs = model(torch.randn(2, 3, 64, 96), targets)
        loss = sum(build_criterion(cfg)(outputs, targets).values())
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

    def test_equation_14_with_known_match_and_no_deep_supervision(self):
        cfg = config()
        criterion = build_criterion(cfg)
        logits = torch.tensor([[[-2., -2.], [1., -3.]]])
        lines = torch.tensor([[[.8, .8, .9, .9], [.1, .2, .3, .4]]])
        targets = [dict(labels=torch.tensor([0]), lines=torch.tensor([[.1, .2, .3, .5]]))]
        out = dict(pred_logits=logits, pred_lines=lines, loss_ortho=torch.tensor(3.),
                   loss_recon=torch.tensor(2.), loss_balance=torch.tensor(.2))
        scores = torch.tensor([[[0., 0.], [1., 0.]]])
        focal = sigmoid_focal_loss(logits, scores, alpha=cfg.focal_alpha, gamma=2, reduction="sum")
        expected = 2*focal + 5*.1 + .05*3 + .01*2 + .01*.2
        losses = criterion(out, targets)
        torch.testing.assert_close(sum(losses.values()), expected)

    @torch.no_grad()
    def test_table_2_and_3_ablation_switches(self):
        cfg = config()
        cfg.num_queries = 16
        cfg.eval_spatial_size = (64, 64)
        batch = torch.randn(1, 3, 64, 64)
        variants = [(None, mode) for mode in ("transformer", "mamba", "moe", "mome")]
        variants += [(stage, "transformer") for stage in ("wavelet", "channel", "line", "full")]
        for stage, mode in variants:
            with self.subTest(stage=stage, mode=mode):
                cfg.merge_from_dict(dict(afat_stage=stage, paper_decoder=mode))
                model, _ = build_linea(cfg)
                self.assertEqual(model.afat is not None, stage is not None)
                out = model(batch)
                self.assertEqual("loss_balance" in out, mode in ("moe", "mome"))
                for name in ("loss_ortho", "loss_recon"):
                    self.assertEqual(name in out, stage is not None)
                pred = model.eval()(batch)
                self.assertEqual("routing" in pred, mode == "mome")
                self.assertTrue(torch.isfinite(pred["pred_lines"]).all())

    def test_train_then_infer(self):
        cfg = config()
        cfg.num_queries = 32
        cfg.eval_spatial_size = (64, 64)
        model, post = build_linea(cfg)
        batch = torch.randn(2, 3, 64, 64)
        targets = [dict(labels=torch.tensor([0]), lines=torch.rand(1, 4)),
                   dict(labels=torch.empty(0, dtype=torch.long), lines=torch.empty(0, 4))]
        outputs = model(batch, targets)
        self.assertIsNone(outputs["dn_meta"])
        self.assertEqual(len(outputs["aux_outputs"]), cfg.dec_layers - 1)
        scores = outputs["aux_interm_outputs"]["pred_logits"][..., 0]
        self.assertTrue((scores[:, :-1] >= scores[:, 1:] - 1e-5).all())
        losses = build_criterion(cfg)(outputs, targets)
        expected = {k for k in losses if k.startswith(("loss_logits", "loss_line"))}
        for name, weight in [("loss_ortho", .05), ("loss_recon", .01), ("loss_balance", .01)]:
            torch.testing.assert_close(losses[name], weight * outputs[name])
            expected.add(name)
        self.assertEqual(set(losses), expected)
        sum(losses.values()).backward()
        for parameter in [model.afat.levels[0].wavelet.filters, model.decoder.enc_out_class_embed.weight,
                          model.decoder.enc_out_bbox_embed.layers[-1].weight,
                          *(layer.gate[0].weight for layer in model.decoder.decoder.layers)]:
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0.)
        model.eval()
        with torch.no_grad():
            out = model(batch)
            self.assertEqual(out["routing"].shape, (2, 32, 2))
            self.assertFalse(any(k.startswith(("loss_", "aux_")) for k in out))
            self.assertTrue(((out["pred_lines"] >= 0) & (out["pred_lines"] <= 1)).all())
            result = post(out, torch.full((2, 2), 64))
            self.assertEqual(result[0]["lines"].shape, (32, 4))
            self.assertTrue(torch.isfinite(result[0]["scores"]).all())


if __name__ == "__main__":
    unittest.main()
