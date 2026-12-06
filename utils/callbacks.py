"""Keras callbacks specific to SRGAN training."""

from pathlib import Path

import tensorflow as tf

from .visualization import save_comparison


class GeneratorCheckpoint(tf.keras.callbacks.Callback):
    """Save generator weights after every epoch and keep the best validation PSNR."""

    def __init__(self, directory: str, monitor: str = "val_psnr", mode: str = "max"):
        super().__init__()
        self.directory = Path(directory)
        self.monitor = monitor
        self.mode = mode
        self.best = float("-inf") if mode == "max" else float("inf")

    def on_train_begin(self, logs=None):
        self.directory.mkdir(parents=True, exist_ok=True)

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        generator = getattr(self.model, "generator", self.model)
        generator.save_weights(str(self.directory / "generator_latest.weights.h5"))
        value = logs.get(self.monitor)
        improved = value is not None and (value > self.best if self.mode == "max" else value < self.best)
        if improved:
            self.best = value
            generator.save_weights(str(self.directory / "generator_best.weights.h5"))


class SampleImages(tf.keras.callbacks.Callback):
    """Write a fixed validation comparison at a chosen epoch interval."""

    def __init__(self, validation_dataset: tf.data.Dataset, output_dir: str, every_n_epochs: int = 5):
        super().__init__()
        self.lr_images, self.hr_images = next(iter(validation_dataset.take(1)))
        self.output_dir = Path(output_dir)
        self.every_n_epochs = every_n_epochs

    def on_epoch_end(self, epoch, logs=None):
        if (epoch + 1) % self.every_n_epochs:
            return
        generator = getattr(self.model, "generator", self.model)
        sr_images = generator(self.lr_images, training=False)
        save_comparison(
            self.lr_images[0], sr_images[0], self.hr_images[0], self.output_dir / f"epoch_{epoch + 1:04d}.png", f"Epoch {epoch + 1}"
        )
