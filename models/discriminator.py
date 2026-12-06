"""Discriminator network used by SRGAN."""

import tensorflow as tf
from tensorflow.keras import layers


def _conv_block(inputs: tf.Tensor, filters: int, strides: int, batch_norm: bool, name: str) -> tf.Tensor:
    x = layers.Conv2D(filters, 3, strides=strides, padding="same", name=f"{name}_conv")(inputs)
    if batch_norm:
        x = layers.BatchNormalization(name=f"{name}_bn")(x)
    return layers.LeakyReLU(negative_slope=0.2, name=f"{name}_lrelu")(x)


def build_discriminator(
    filters: int = 64,
    input_shape: tuple[int | None, int | None, int] = (None, None, 3),
) -> tf.keras.Model:
    """Build the convolutional discriminator described in the SRGAN paper."""
    inputs = layers.Input(shape=input_shape, name="hr_image")
    x = _conv_block(inputs, filters, 1, False, "block_1")
    for index, (multiplier, stride) in enumerate(
        ((1, 2), (2, 1), (2, 2), (4, 1), (4, 2), (8, 1), (8, 2)), start=2
    ):
        x = _conv_block(x, filters * multiplier, stride, True, f"block_{index}")
    x = layers.GlobalAveragePooling2D(name="global_pool")(x)
    x = layers.Dense(1024, name="dense")(x)
    x = layers.LeakyReLU(negative_slope=0.2, name="dense_lrelu")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="real_probability")(x)
    return tf.keras.Model(inputs, outputs, name="srgan_discriminator")
