"""tf.data input pipeline for DIV2K high-resolution images."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import tensorflow as tf


@dataclass(frozen=True)
class DatasetConfig:
    train_hr_dir: str
    validation_hr_dir: str
    hr_patch_size: int = 96
    scale_factor: int = 4
    batch_size: int = 16
    augment: bool = True
    seed: int = 42

    @property
    def lr_patch_size(self) -> int:
        return self.hr_patch_size // self.scale_factor


class DIV2KDataLoader:
    """Creates random HR/LR patch pairs from DIV2K HR PNG files."""

    def __init__(self, config: DatasetConfig):
        if config.hr_patch_size % config.scale_factor:
            raise ValueError("hr_patch_size must be divisible by scale_factor")
        self.config = config

    @staticmethod
    def image_paths(directory: str) -> list[str]:
        path = Path(directory)
        if not path.is_dir():
            raise FileNotFoundError(f"Image directory does not exist: {directory}")
        paths = sorted(str(item) for item in path.glob("*.png"))
        if not paths:
            raise FileNotFoundError(f"No PNG images found in: {directory}")
        return paths

    def _decode(self, image_path: tf.Tensor) -> tf.Tensor:
        image = tf.io.decode_image(tf.io.read_file(image_path), channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        return tf.image.convert_image_dtype(image, tf.float32)

    def _crop_and_augment(self, image: tf.Tensor, training: bool) -> tf.Tensor:
        patch = self.config.hr_patch_size
        height, width = tf.shape(image)[0], tf.shape(image)[1]
        image = tf.cond(
            tf.logical_or(height < patch, width < patch),
            lambda: tf.image.resize(image, [tf.maximum(height, patch), tf.maximum(width, patch)], antialias=True),
            lambda: image,
        )
        if training:
            image = tf.image.random_crop(image, [patch, patch, 3], seed=self.config.seed)
            if self.config.augment:
                image = tf.image.random_flip_left_right(image, seed=self.config.seed)
                image = tf.image.random_flip_up_down(image, seed=self.config.seed)
                image = tf.image.rot90(image, tf.random.uniform([], 0, 4, dtype=tf.int32, seed=self.config.seed))
        else:
            image = tf.image.resize_with_crop_or_pad(image, patch, patch)
        return image

    def _make_pair(self, image_path: tf.Tensor, training: bool) -> tuple[tf.Tensor, tf.Tensor]:
        hr_image = self._crop_and_augment(self._decode(image_path), training)
        lr_image = tf.image.resize(
            hr_image,
            [self.config.lr_patch_size, self.config.lr_patch_size],
            method="bicubic",
            antialias=True,
        )
        return lr_image, hr_image

    def create_dataset(self, training: bool = True) -> tf.data.Dataset:
        directory = self.config.train_hr_dir if training else self.config.validation_hr_dir
        paths = self.image_paths(directory)
        dataset = tf.data.Dataset.from_tensor_slices(paths)
        if training:
            dataset = dataset.shuffle(len(paths), seed=self.config.seed, reshuffle_each_iteration=True).repeat()
        dataset = dataset.map(
            lambda path: self._make_pair(path, training), num_parallel_calls=tf.data.AUTOTUNE, deterministic=not training
        )
        return dataset.batch(self.config.batch_size, drop_remainder=training).prefetch(tf.data.AUTOTUNE)

    def count_images(self, training: bool = True) -> int:
        directory = self.config.train_hr_dir if training else self.config.validation_hr_dir
        return len(self.image_paths(directory))
