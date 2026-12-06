"""Train an SRGAN generator in MSE pre-training and adversarial fine-tuning stages."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import tensorflow as tf
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.discriminator import build_discriminator
from models.generator import build_generator
from models.srgan import SRGAN
from utils.callbacks import GeneratorCheckpoint, SampleImages
from utils.dataset import DIV2KDataLoader, DatasetConfig


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)


def build_datasets(config: dict) -> tuple[tf.data.Dataset, tf.data.Dataset]:
    data = config["data"]
    project = config["project"]
    dataset_config = DatasetConfig(**data, seed=project["seed"])
    loader = DIV2KDataLoader(dataset_config)
    print(f"Found {loader.count_images(True)} training and {loader.count_images(False)} validation images.")
    return loader.create_dataset(True), loader.create_dataset(False).repeat()


def callbacks(config: dict, validation_data: tf.data.Dataset, monitor: str, mode: str) -> list[tf.keras.callbacks.Callback]:
    project, training = config["project"], config["training"]
    Path(project["log_dir"]).mkdir(parents=True, exist_ok=True)
    return [
        tf.keras.callbacks.TensorBoard(log_dir=project["log_dir"], update_freq="epoch"),
        GeneratorCheckpoint(project["checkpoint_dir"], monitor=monitor, mode=mode),
        SampleImages(validation_data, project["result_dir"], training["sample_every_n_epochs"]),
        tf.keras.callbacks.CSVLogger(str(Path(project["log_dir"]) / "training.csv"), append=True),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/srgan_default.yaml")
    parser.add_argument("--mode", choices=("pretrain", "finetune"), required=True)
    parser.add_argument("--generator-weights", help="Generator .weights.h5 file to resume or fine-tune")
    parser.add_argument("--epochs", type=int, help="Override the configured number of epochs")
    arguments = parser.parse_args()

    config = load_config(arguments.config)
    tf.keras.utils.set_random_seed(config["project"]["seed"])
    train_data, validation_data = build_datasets(config)
    data, model, training = config["data"], config["model"], config["training"]
    generator = build_generator(
        filters=model["generator_filters"],
        num_res_blocks=model["residual_blocks"],
        scale_factor=data["scale_factor"],
    )
    if arguments.generator_weights:
        generator.load_weights(arguments.generator_weights)

    epochs = arguments.epochs or training[f"{arguments.mode}_epochs"]
    common_fit_args = dict(
        x=train_data,
        validation_data=validation_data,
        epochs=epochs,
        steps_per_epoch=training["steps_per_epoch"],
        validation_steps=training["validation_steps"],
        callbacks=callbacks(
            config,
            validation_data,
            "val_loss" if arguments.mode == "pretrain" else "val_psnr",
            "min" if arguments.mode == "pretrain" else "max",
        ),
    )
    if arguments.mode == "pretrain":
        generator.compile(optimizer=tf.keras.optimizers.Adam(training["generator_learning_rate"]), loss="mse", metrics=["mae"])
        generator.fit(**common_fit_args)
        generator.save_weights(str(Path(config["project"]["checkpoint_dir"]) / "generator_pretrained.weights.h5"))
        return

    discriminator = build_discriminator(filters=model["discriminator_filters"])
    srgan = SRGAN(
        generator=generator,
        discriminator=discriminator,
        perceptual_weight=training["perceptual_weight"],
        adversarial_weight=training["adversarial_weight"],
    )
    srgan.compile(
        generator_optimizer=tf.keras.optimizers.Adam(training["generator_learning_rate"], beta_1=training["beta_1"]),
        discriminator_optimizer=tf.keras.optimizers.Adam(training["discriminator_learning_rate"], beta_1=training["beta_1"]),
    )
    srgan.fit(**common_fit_args)
    generator.save_weights(str(Path(config["project"]["checkpoint_dir"]) / "generator_final.weights.h5"))


if __name__ == "__main__":
    main()
