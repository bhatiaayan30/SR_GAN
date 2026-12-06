"""Apply saved SRGAN generator weights to one image or a directory of images."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.generator import build_generator
from utils.preprocessing import load_image, save_image


def image_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"Input path does not exist: {path}")
    return [item for item in sorted(path.iterdir()) if item.suffix.lower() in {".png", ".jpg", ".jpeg"}]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--input", required=True, help="LR image or directory")
    parser.add_argument("--output-dir", default="results/inference")
    parser.add_argument("--config", default="config/srgan_default.yaml")
    arguments = parser.parse_args()

    with open(arguments.config, encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    data, model = config["data"], config["model"]
    generator = build_generator(model["generator_filters"], model["residual_blocks"], data["scale_factor"])
    generator.load_weights(arguments.weights)
    destination = Path(arguments.output_dir)
    for source in image_files(Path(arguments.input)):
        sr_image = generator(load_image(source)[None, ...], training=False)[0]
        target = destination / f"{source.stem}_x{data['scale_factor']}.png"
        save_image(sr_image, target)
        print(f"Saved {target}")


if __name__ == "__main__":
    main()
