"""Public inference contract, including non-square input and empty outputs."""

import unittest
from unittest.mock import patch

import torch
from PIL import Image

from mambaweave import build_model, predict
from mambaweave.api import config_path


class InferenceTest(unittest.TestCase):
    def test_invalid_variant(self):
        with self.assertRaises(ValueError):
            config_path("../untrusted")

    def test_pixel_coordinates(self):
        model = torch.nn.Linear(1, 1).eval()
        image = Image.new("L", (120, 80))
        output = {
            "pred_logits": torch.tensor([[[1., 9.], [0., 8.]]]),
            "pred_lines": torch.tensor([[[.25, .5, 1., .75], [0., 0., 1., 1.]]]),
        }
        with patch.object(model, "forward", return_value=output) as forward:
            result = predict(model, image, threshold=.5)
            self.assertEqual(forward.call_args.args[0].shape, (1, 3, 640, 640))
            torch.testing.assert_close(result["lines"], torch.tensor([[30., 40., 120., 60.]]))
            torch.testing.assert_close(result["scores"], torch.tensor([1.]).sigmoid())
            empty = predict(model, image, threshold=1)
            self.assertEqual(empty["lines"].shape, (0, 4))
            self.assertEqual(empty["scores"].shape, (0,))

    def test_offline_build(self):
        with patch("torch.hub.load_state_dict_from_url", side_effect=AssertionError):
            model = build_model("n")
        self.assertFalse(model.training)
        self.assertIsNotNone(model.afat)
        with self.assertRaises(ValueError):
            predict(model, Image.new("RGB", (8, 8)), threshold=-.1)
