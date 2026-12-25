# Adapted from LINEA for MambaWeave. See NOTICE for changes and attribution.
"""Batch fixed-size inputs or apply LINEA's optional multi-scale resizing."""

import random

import torch
from torchvision.transforms.functional import resize


def generate_scales(base_size, base_size_repeat):
    steps = (base_size - int(base_size * 0.75 / 32) * 32) // 32
    scales = [int(base_size * 0.75 / 32) * 32 + i * 32 for i in range(steps)]
    scales += [base_size] * base_size_repeat
    scales += [int(base_size * 1.25 / 32) * 32 - i * 32 for i in range(steps)]
    return sorted(scales)


class BatchImageCollateFunction:
    def __init__(self, base_size=640, base_size_repeat=None):
        self.scales = generate_scales(base_size, base_size_repeat) if base_size_repeat is not None else None

    def __call__(self, items):
        images, targets = zip(*items)
        images = torch.stack(images)
        if self.scales:
            size = random.choice(self.scales)
            images = resize(images, [size, size])
        return images, list(targets)
