# Adapted from LINEA for MambaWeave. See NOTICE for changes and attribution.
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""COCO-style line annotations for Wireframe and YorkUrban.

Adapted from LINEA and the torchvision detection references:
https://github.com/pytorch/vision/blob/13b35ff/references/detection/coco_utils.py
"""

from pathlib import Path

import torch
import torchvision

from . import transforms as T

__all__ = ['build']


class CocoDetection(torchvision.datasets.CocoDetection):
    """Load a LINEA image and convert signed endpoint offsets to coordinates."""

    def __init__(self, img_folder, ann_file, transforms=None):
        super().__init__(img_folder, ann_file)
        self._transforms = transforms

    def __getitem__(self, idx):
        image, annotations = super().__getitem__(idx)
        w, h = image.size
        lines = torch.tensor([obj['line'] for obj in annotations], dtype=torch.float32).reshape(-1, 4)
        # LINEA stores (x1, y1, x2 - x1, y2 - y1) in original image pixels.
        lines[:, 2:] += lines[:, :2]
        lines[:, 0::2].clamp_(min=0, max=w)
        lines[:, 1::2].clamp_(min=0, max=h)
        target = {
            'image_id': torch.tensor([self.ids[idx]]),
            'lines': lines,
            'labels': torch.tensor([obj['category_id'] for obj in annotations], dtype=torch.int64),
            'area': torch.tensor([obj.get('area', 1) for obj in annotations]),
            'iscrowd': torch.tensor([obj.get('iscrowd', 0) for obj in annotations]),
            'orig_size': torch.tensor([h, w]),
            'size': torch.tensor([h, w]),
        }
        if self._transforms is not None:
            image, target = self._transforms(image, target)
        return image, target


def make_coco_transforms(image_set, args):
    normalize = T.Compose([
        T.ToTensor(),
        T.Normalize([0.538, 0.494, 0.453], [0.257, 0.263, 0.273]),
    ])
    size = args.eval_spatial_size
    if isinstance(size, int):
        size = (size, size)

    if image_set == 'train':
        if getattr(args, 'single_scale', False):
            return T.Compose([
                T.RandomHorizontalFlip(),
                T.RandomVerticalFlip(),
                T.ColorJitter(),
                T.RandomResize([size]),
                normalize,
            ])
        # LINEA's multi-scale recipe for baseline comparisons.
        resize = T.RandomResize(args.data_aug_scales, max_size=args.data_aug_max_size)
        return T.Compose([
            T.RandomSelect(T.RandomHorizontalFlip(), T.RandomVerticalFlip()),
            T.RandomSelect(resize, T.Compose([
                T.RandomResize(args.data_aug_scales2_resize),
                T.RandomSizeCrop(*args.data_aug_scales2_crop),
                resize,
            ])),
            T.ColorJitter(),
            normalize,
        ])

    if image_set in ('val', 'test'):
        transforms = []
        corruption = getattr(args, 'corruption', None)
        if corruption and corruption != 'clean':
            from mambaweave.tools.corruption import CorruptImage
            transforms.append(CorruptImage(corruption, getattr(args, 'severity', 3),
                                           seed=getattr(args, 'seed', 42)))
        return T.Compose(transforms + [T.RandomResize([size]), normalize])

    raise ValueError(f'Unknown split: {image_set}')


def build(image_set, args):
    """Build only the requested split. Evaluation needs no training files."""
    if image_set not in ('train', 'val', 'test'):
        raise ValueError(f'Unknown split: {image_set}')
    root = Path(args.coco_path).expanduser()
    img_folder = root / f'{image_set}2017'
    filename = 'image_info_test-dev2017.json' if image_set == 'test' else f'lines_{image_set}2017.json'
    ann_file = root / 'annotations' / filename
    if not img_folder.is_dir():
        raise FileNotFoundError(f'Missing {image_set} image directory: {img_folder}. Check --coco_path.')
    if not ann_file.is_file():
        raise FileNotFoundError(f'Missing {image_set} annotation file: {ann_file}. Check --coco_path.')
    return CocoDetection(img_folder, ann_file, make_coco_transforms(image_set, args))
