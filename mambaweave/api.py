"""Inference on RGB images, with no dataset or backbone download."""

from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import functional as F


def config_path(variant: str) -> str:
    """Locate a packaged configuration from any working directory."""
    variant = variant.lower()
    if variant not in ("n", "s", "m", "l"):
        raise ValueError("variant must be one of 'n', 's', 'm', or 'l'")
    return str(Path(__file__).resolve().parent / "configs" / f"{variant}.py")


def build_model(variant: str = "n", *, checkpoint=None, device="cpu"):
    """Build an eval-mode detector. No checkpoint means random initialization."""
    from .models import build_linea
    from .util.slconfig import SLConfig

    cfg = SLConfig.fromfile(config_path(variant))
    cfg.pretrained = False
    model, _ = build_linea(cfg)
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state.get("model", state), strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def predict(model, image: Image.Image, *, threshold: float = 0.4):
    """Return CPU tensors of (x1, y1, x2, y2) in image pixels and confidence scores.

    Inputs follow the same RGB resize and normalization as validation.
    Use a trained model in evaluation mode.
    """
    if model.training:
        raise ValueError("Call model.eval() before inference.")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0, 1]")
    x = F.to_tensor(F.resize(image.convert("RGB"), [640, 640]))
    x = F.normalize(x, [0.538, 0.494, 0.453], [0.257, 0.263, 0.273])
    outputs = model(x.unsqueeze(0).to(next(model.parameters())))
    scores = outputs["pred_logits"][0, :, 0].sigmoid()
    lines = outputs["pred_lines"][0]
    keep = scores > threshold
    pixels = lines[keep] * lines.new_tensor(image.size * 2)
    return {"lines": pixels.cpu(), "scores": scores[keep].cpu()}
