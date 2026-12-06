"""Evaluate saved generator weights against DIV2K validation patches."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import tensorflow as tf
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.generator import build_generator
from utils.dataset import DIV2KDataLoader, DatasetConfig
from utils.metrics import psnr, ssim
from utils.visualization import save_comparison


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, help="Saved generator .weights.h5 file")
    parser.add_argument("--config", default="config/srgan_default.yaml")
    parser.add_argument("--batches", type=int, default=25)
    parser.add_argument("--output-dir", default="results/evaluation")
    arguments = parser.parse_args()

    with open(arguments.config, encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    data, model = config["data"], config["model"]
    loader = DIV2KDataLoader(DatasetConfig(**data, seed=config["project"]["seed"]))
    validation_data = loader.create_dataset(False)
    generator = build_generator(model["generator_filters"], model["residual_blocks"], data["scale_factor"])
    generator.load_weights(arguments.weights)

    psnr_values, ssim_values = [], []
    output = Path(arguments.output_dir)
    if arguments.batches < 1:
        parser.error("--batches must be at least 1")
    for index, (lr_images, hr_images) in enumerate(validation_data.take(arguments.batches), start=1):
        sr_images = generator(lr_images, training=False)
        psnr_values.append(float(psnr(hr_images, sr_images).numpy()))
        ssim_values.append(float(ssim(hr_images, sr_images).numpy()))
        if index == 1:
            save_comparison(lr_images[0], sr_images[0], hr_images[0], output / "comparison.png", "DIV2K validation")
    print(f"PSNR: {sum(psnr_values) / len(psnr_values):.3f} dB")
    print(f"SSIM: {sum(ssim_values) / len(ssim_values):.4f}")


if __name__ == "__main__":
    main()
