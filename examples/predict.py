"""Draw detected line segments on one image using a trained checkpoint."""

import argparse
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from mambaweave import build_model, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--variant", choices=list("nsml"), default="n")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threshold", type=float, default=0.4)
    parser.add_argument("--output", type=Path, default=Path("output/detections.png"))
    args = parser.parse_args()
    if args.output.resolve() in {args.image.resolve(), args.checkpoint.resolve()}:
        parser.error("Use a separate output path to preserve your inputs.")

    model = build_model(args.variant, checkpoint=args.checkpoint, device=args.device)
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    result = predict(model, image, threshold=args.threshold)

    draw = ImageDraw.Draw(image)
    for line in result["lines"].tolist():
        draw.line(line, fill="#007aff", width=max(2, round(image.width / 400)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output)
    print(f"Saved {len(result['lines'])} lines to {args.output}")


if __name__ == "__main__":
    main()
