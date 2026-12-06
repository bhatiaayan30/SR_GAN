"""Validate the local DIV2K directory layout used by the training pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.dataset import DIV2KDataLoader, DatasetConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/srgan_default.yaml")
    arguments = parser.parse_args()
    with open(arguments.config, encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    dataset = DIV2KDataLoader(DatasetConfig(**config["data"], seed=config["project"]["seed"]))
    print(f"Training PNGs: {dataset.count_images(True)}")
    print(f"Validation PNGs: {dataset.count_images(False)}")
    print("Dataset is ready. LR patches are generated on the fly from HR images.")


if __name__ == "__main__":
    main()
