import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from mambaweave.data.line_eval import LineEvaluator
from mambaweave.tools.corruption import CORRUPTIONS, CorruptImage, add_corruption
from mambaweave.tools.summarize_robustness import mean_corrupted_sap10, summarize_model


def evaluate(pred, gt, logits, routing=None):
    evaluator = LineEvaluator()
    outputs = {
        "pred_lines": torch.tensor(pred, dtype=torch.float32).reshape(1, -1, 4) / 128,
        "pred_logits": torch.tensor(logits, dtype=torch.float32).reshape(1, -1, 1),
    }
    if routing is not None:
        outputs["routing"] = torch.tensor([routing])
    evaluator.update(outputs, [{"lines": torch.tensor(gt).reshape(-1, 4) / 128,
                                "size": torch.tensor([640, 640])}])
    evaluator.accumulate()
    return evaluator.get_results_dict()


class TestLineEvaluator(unittest.TestCase):
    def test_reversal_duplicate_and_precision_envelope(self):
        a, b = [0, 0, 16, 0], [0, 64, 40, 64]
        # Score order: reversed a, duplicate a, b.
        scores = evaluate([b, a, [16, 0, 0, 0]], [a, b], [1, 2, 3],
                          [[0.2, 0.8], [0.3, 0.7], [0.6, 0.4]])
        self.assertAlmostEqual(scores["sap10"], 100 * (1 / 2 + 1 / 3), places=4)
        self.assertAlmostEqual(scores["sf10"], 80., places=4)
        self.assertEqual(scores["mamba_medium"], 0.)
        self.assertEqual(scores["mamba_long"], 1.)
        self.assertEqual(scores["sap10_long"], 100.)

    def test_strict_sum_of_squared_endpoint_distances(self):
        scores = evaluate([[3, 0, 50, 1]], [[0, 0, 50, 0]], [1])
        self.assertEqual(scores["sap10"], 0.)
        self.assertEqual(scores["sap15"], 100.)
        self.assertEqual(scores["sf15"], 100.)

    def test_empty_gt_and_empty_predictions(self):
        a = [10, 20, 42, 20]
        self.assertEqual(evaluate([a], [], [1])["sap10"], 0.)
        scores = evaluate([], [a], [])
        self.assertEqual(scores["sf10"], 0.)
        self.assertEqual(scores["sap10_medium"], 0.)  # 160 px is medium
        self.assertNotIn("mamba_medium", scores)

    def test_more_gt_than_queries(self):
        gt = [[0, 0, 40, 0], [0, 0, 30, 0], [0, 0, 10, 0]]
        scores = evaluate([gt[2]], gt, [1])
        self.assertAlmostEqual(scores["sap10"], 100 / 3, places=4)
        self.assertEqual(scores["sap10_short"], 100.)


class TestCorruptions(unittest.TestCase):
    def test_severity_three_kernels(self):
        image = np.zeros((15, 15, 3), dtype=np.uint8)
        image[7, 7] = 252
        motion = add_corruption(image, 'motion_blur', 3)
        self.assertEqual(np.count_nonzero(motion), 7 * 3)
        np.testing.assert_array_equal(motion[7, 4:11], 36)
        defocus = add_corruption(image, 'defocus_blur', 3)
        self.assertFalse(defocus[:4].any() or defocus[:, :4].any())
        np.testing.assert_array_equal(defocus, defocus.transpose(1, 0, 2))
        self.assertGreater(defocus[4, 7, 0], 0)

    def test_per_image_rng_and_pil_channel_order(self):
        image = Image.new("RGB", (128, 127), color=(180, 80, 60))
        target = {"image_id": torch.tensor([24])}
        self.assertEqual(len(CORRUPTIONS), 5)
        for kind in CORRUPTIONS:
            transform = CorruptImage(kind, severity=3)
            result, gt = transform(image, target)
            self.assertIs(gt, target)
            self.assertEqual(result.size, image.size)
            self.assertGreater(np.asarray(result)[..., 0].mean(), 150)
            np.testing.assert_array_equal(result, transform(image, target)[0])
            if kind in ("snow", "gaussian_noise"):
                other = transform(image, {"image_id": torch.tensor([25])})[0]
                self.assertFalse(np.array_equal(result, other))
            if kind == "gaussian_noise":
                self.assertAlmostEqual(np.asarray(result)[..., 0].std(), 0.12 * 255, delta=1.)

    def test_table_four_average(self):
        with tempfile.TemporaryDirectory() as tmp:
            for kind, value in zip(("clean", *CORRUPTIONS), (73.8, 68.5, 66.2, 70.3, 67.8, 65.4)):
                folder = Path(tmp) / ("clean" if kind == "clean" else f"{kind}_sev3")
                folder.mkdir()
                (folder / "results.json").write_text(json.dumps({"sap10": value}))
            scores = summarize_model(tmp)
            self.assertAlmostEqual(scores["avg_c"], 67.64)
            self.assertAlmostEqual(scores["drop"], 6.16)
            del scores["snow"]
            with self.assertRaises(ValueError):
                mean_corrupted_sap10(scores)
