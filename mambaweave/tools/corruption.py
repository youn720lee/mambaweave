"""MambaWeave section 4.1. Apply corruptions before resizing evaluation images."""

import io
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import convolve1d, gaussian_filter, uniform_filter1d


CORRUPTIONS = ('gaussian_noise', 'motion_blur', 'jpeg_compression', 'defocus_blur', 'snow')


def _uint8(x):
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def add_gaussian_noise(image, severity, rng=None):
    rng = np.random if rng is None else rng
    sigma = (0.04, 0.08, 0.12, 0.16, 0.20)[severity - 1]
    return _uint8(image + rng.normal(0, sigma * 255, image.shape))


def motion_blur(image, severity):
    """A horizontal line through the center of the square blur kernel."""
    return _uint8(uniform_filter1d(image.astype(np.float32), 2 * severity + 1,
                                   axis=1, mode='mirror'))


def defocus_blur(image, severity):
    if severity == 3:
        # Separable 7-tap Gaussian used by the original 7 x 7 OpenCV blur.
        kernel = np.array([2, 7, 14, 18, 14, 7, 2]) / 64.
        blurred = convolve1d(image.astype(np.float32), kernel, axis=0, mode='mirror')
        return _uint8(convolve1d(blurred, kernel, axis=1, mode='mirror'))
    sigma = 0.3 * (severity - 1) + 0.8
    return _uint8(gaussian_filter(image.astype(np.float32), sigma=(sigma, sigma, 0),
                                  radius=(severity, severity, 0), mode='mirror'))


def jpeg_compression(image, severity):
    quality = (75, 60, 45, 30, 15)[severity - 1]
    with io.BytesIO() as buf:
        Image.fromarray(image[..., ::-1]).save(buf, format='JPEG', quality=quality)
        buf.seek(0)
        with Image.open(buf) as jpeg:
            return np.asarray(jpeg.convert('RGB'))[..., ::-1].copy()


def snow(image, severity, rng=None):
    """Synthetic white flakes with horizontal motion blur and a shared RGB mask.

    The paper fixes the severity-3 blend at 0.55. Flake density and texture
    are implementation choices. Use 2 x 2 flakes with random coverage.
    """
    rng = np.random if rng is None else rng
    weight = (0.25, 0.40, 0.55, 0.70, 0.85)[severity - 1]
    h, w = image.shape[:2]
    flakes = rng.random(((h + 1) // 2, (w + 1) // 2)) < 0.15
    mask = flakes.repeat(2, axis=0).repeat(2, axis=1)[:h, :w].astype(np.float32)
    mask = uniform_filter1d(mask, 2 * severity + 1, axis=1, mode='mirror')
    return _uint8(image + weight * mask[..., None] * (255. - image))


def add_corruption(image, corruption_type, severity, rng=None):
    """Apply one corruption to a uint8 BGR image, preserving shape and dtype."""
    if severity not in range(1, 6):
        raise ValueError(f'Severity must be in 1..5, got {severity}')
    if corruption_type == 'gaussian_noise':
        return add_gaussian_noise(image, severity, rng)
    if corruption_type == 'snow':
        return snow(image, severity, rng)
    transforms = {'motion_blur': motion_blur, 'defocus_blur': defocus_blur,
                  'jpeg_compression': jpeg_compression}
    if corruption_type not in transforms:
        raise ValueError(f'Unknown corruption {corruption_type}, expected one of {CORRUPTIONS}')
    return transforms[corruption_type](image, severity)


class CorruptImage:
    """PIL transform with per-image randomness independent of worker order."""

    def __init__(self, corruption_type, severity=3, seed=42):
        self.corruption_type = corruption_type
        self.severity = severity
        self.seed = seed

    def __call__(self, image, target):
        image_id = int(target['image_id'].item())
        rng = np.random.default_rng([self.seed, image_id])
        bgr = np.asarray(image.convert('RGB'))[..., ::-1]
        result = add_corruption(bgr, self.corruption_type, self.severity, rng)
        return Image.fromarray(result[..., ::-1]), target


def generate_corrupted_dataset(image_dir, output_dir, corruption_types=CORRUPTIONS,
                               severities=(3,), image_ext=None, seed=42):
    """Save lossless PNG copies for visual inspection without a second JPEG pass.

    Use CorruptImage for evaluation with COCO IDs. Here only sorted file
    positions are available to seed the random generators.
    """
    image_dir = Path(image_dir)
    extensions = {'.' + image_ext.lower().lstrip('.')} if image_ext else {'.jpg', '.jpeg', '.png'}
    image_paths = sorted(p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in extensions)
    if not image_paths:
        raise ValueError(f'No images found in {image_dir}')
    if len({p.stem for p in image_paths}) != len(image_paths):
        raise ValueError('Duplicate image stems would overwrite previews. Select a single --image_ext.')
    for corruption_type in corruption_types:
        for severity in severities:
            out_subdir = Path(output_dir) / f'{corruption_type}_sev{severity}'
            out_subdir.mkdir(parents=True, exist_ok=True)
            print(f'Saving {len(image_paths)} previews in {out_subdir}')
            for idx, path in enumerate(image_paths):
                rng = np.random.default_rng([seed, idx])
                with Image.open(path) as img:
                    bgr = np.asarray(img.convert('RGB'))[..., ::-1]
                result = add_corruption(bgr, corruption_type, severity, rng)
                Image.fromarray(result[..., ::-1]).save(out_subdir / path.with_suffix('.png').name)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Generate corrupted dataset previews')
    parser.add_argument('--image_dir', required=True)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--corruption_types', nargs='+', choices=CORRUPTIONS, default=CORRUPTIONS)
    parser.add_argument('--severities', nargs='+', type=int, choices=range(1, 6), default=[3])
    parser.add_argument('--image_ext', help='Optional image file extension, e.g. .jpg')
    parser.add_argument('--seed', type=int, default=42)
    generate_corrupted_dataset(**vars(parser.parse_args()))
