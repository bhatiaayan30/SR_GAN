"""Image conversion helpers for training and inference."""

from __future__ import annotations

from pathlib import Path

import tensorflow as tf


def load_image(path: str | Path) -> tf.Tensor:
    """Load an RGB image as a float tensor in [0, 1]."""
    image = tf.io.decode_image(tf.io.read_file(str(path)), channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    return tf.image.convert_image_dtype(image, tf.float32)


def save_image(image: tf.Tensor, path: str | Path) -> None:
    """Save a float RGB tensor as a PNG."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    image = tf.image.convert_image_dtype(tf.clip_by_value(image, 0.0, 1.0), tf.uint8, saturate=True)
    tf.io.write_file(str(target), tf.io.encode_png(image))


def resize_to_multiple(image: tf.Tensor, multiple: int) -> tf.Tensor:
    """Crop an image so both dimensions are divisible by `multiple`."""
    shape = tf.shape(image)
    height = shape[0] - tf.math.mod(shape[0], multiple)
    width = shape[1] - tf.math.mod(shape[1], multiple)
    return image[:height, :width, :]


def make_lr_image(hr_image: tf.Tensor, scale_factor: int = 4) -> tf.Tensor:
    """Create a bicubic low-resolution counterpart for a high-resolution image."""
    hr_image = resize_to_multiple(hr_image, scale_factor)
    shape = tf.shape(hr_image)
    return tf.image.resize(hr_image, [shape[0] // scale_factor, shape[1] // scale_factor], method="bicubic", antialias=True)
