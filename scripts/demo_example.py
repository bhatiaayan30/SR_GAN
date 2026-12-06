"""Create a visual DIV2K super-resolution example for a project presentation.

Without a trained checkpoint, the generator panel is explicitly marked
UNTRAINED so it demonstrates the inference path without implying learned quality.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import tensorflow as tf
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.generator import build_generator
from utils.preprocessing import load_image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/srgan_default.yaml", help="YAML config used to build the generator")
    parser.add_argument("--image", help="Optional DIV2K HR image path; defaults to validation image 0801.png")
    parser.add_argument("--weights", help="Optional trained generator .weights.h5 checkpoint")
    parser.add_argument("--output", default="results/div2k_example.png")
    parser.add_argument("--patch-size", type=int, default=256)
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = (ROOT / config_path).resolve()
    with config_path.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    data, model = config["data"], config["model"]
    source = Path(args.image) if args.image else ROOT / data["validation_hr_dir"] / "0801.png"
    if not source.is_absolute():
        source = (ROOT / source).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"DIV2K example image not found: {source}")
    if args.patch_size < 32 or args.patch_size % data["scale_factor"]:
        raise ValueError("patch-size must be at least 32 and divisible by the scale factor")

    hr_full = load_image(source)
    shape = tf.shape(hr_full)
    patch_size = args.patch_size
    if int(shape[0]) < patch_size or int(shape[1]) < patch_size:
        raise ValueError(f"Image must be at least {patch_size}x{patch_size} pixels")
    top = (int(shape[0]) - patch_size) // 2
    left = (int(shape[1]) - patch_size) // 2
    hr = hr_full[top : top + patch_size, left : left + patch_size, :]
    scale = data["scale_factor"]
    lr_size = patch_size // scale
    lr = tf.image.resize(hr, [lr_size, lr_size], method="bicubic", antialias=True)
    bicubic = tf.image.resize(lr, [patch_size, patch_size], method="bicubic")

    generator = build_generator(
        filters=model["generator_filters"],
        num_res_blocks=model["residual_blocks"],
        scale_factor=scale,
    )
    checkpoint = Path(args.weights) if args.weights else ROOT / config["project"]["checkpoint_dir"] / "generator_best.weights.h5"
    if not checkpoint.is_absolute():
        checkpoint = (ROOT / checkpoint).resolve()
    trained = checkpoint.is_file()
    if trained:
        generator.load_weights(checkpoint)
        generator_label = "SRGAN output"
    else:
        generator_label = "Generator output (UNTRAINED)"
    sr = generator(lr[None, ...], training=False)[0]

    panels = [(lr, f"Low-resolution input ({scale}× downsampled)"), (bicubic, "Bicubic baseline"), (sr, generator_label), (hr, "DIV2K high-resolution target")]
    figure, axes = plt.subplots(1, 4, figsize=(16, 5))
    for axis, (image, title) in zip(axes, panels):
        axis.imshow(tf.clip_by_value(image, 0.0, 1.0).numpy())
        axis.set_title(title, fontsize=10)
        axis.axis("off")
    subtitle = f"DIV2K validation image {source.name} • {patch_size}×{patch_size} HR crop"
    if not trained:
        subtitle += " • no trained checkpoint found"
    figure.suptitle(subtitle, fontsize=13)
    figure.tight_layout()

    output = Path(args.output)
    if not output.is_absolute():
        output = (ROOT / output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved comparison: {output}")
    print(f"Source: {source}")
    print(f"Generator: {'trained with ' + str(checkpoint) if trained else 'UNTRAINED; output is not a quality result'}")
    print(f"Patch flow: {lr_size}x{lr_size} LR -> {patch_size}x{patch_size} output")


if __name__ == "__main__":
    main()
