"""Generator network used by SRGAN."""

import tensorflow as tf
from tensorflow.keras import layers


def residual_block(inputs: tf.Tensor, filters: int, name: str | None = None) -> tf.Tensor:
    """Create a residual block with batch normalization and PReLU."""
    x = layers.Conv2D(filters, 3, padding="same", name=None if name is None else f"{name}_conv1")(inputs)
    x = layers.BatchNormalization(name=None if name is None else f"{name}_bn1")(x)
    x = layers.PReLU(shared_axes=[1, 2], name=None if name is None else f"{name}_prelu")(x)
    x = layers.Conv2D(filters, 3, padding="same", name=None if name is None else f"{name}_conv2")(x)
    x = layers.BatchNormalization(name=None if name is None else f"{name}_bn2")(x)
    return layers.Add(name=None if name is None else f"{name}_add")([inputs, x])


def upsample_block(inputs: tf.Tensor, filters: int, name: str | None = None) -> tf.Tensor:
    """Upsample by 2 using sub-pixel convolution."""
    x = layers.Conv2D(filters * 4, 3, padding="same", name=None if name is None else f"{name}_conv")(inputs)
    x = layers.Lambda(lambda tensor: tf.nn.depth_to_space(tensor, 2), name=None if name is None else f"{name}_shuffle")(x)
    return layers.PReLU(shared_axes=[1, 2], name=None if name is None else f"{name}_prelu")(x)


def build_generator(
    filters: int = 64,
    num_res_blocks: int = 16,
    scale_factor: int = 4,
    input_shape: tuple[int | None, int | None, int] = (None, None, 3),
) -> tf.keras.Model:
    """Build a fully convolutional SRGAN generator.

    `scale_factor` must be a power of two because it is implemented with
    pixel-shuffle upsampling blocks. The default accepts LR images of any size.
    """
    if scale_factor < 2 or scale_factor & (scale_factor - 1):
        raise ValueError("scale_factor must be a power of two greater than one")

    inputs = layers.Input(shape=input_shape, name="lr_image")
    x = layers.Conv2D(filters, 9, padding="same", name="input_conv")(inputs)
    x = layers.PReLU(shared_axes=[1, 2], name="input_prelu")(x)
    skip = x

    for index in range(num_res_blocks):
        x = residual_block(x, filters, name=f"residual_{index + 1}")

    x = layers.Conv2D(filters, 3, padding="same", name="post_residual_conv")(x)
    x = layers.BatchNormalization(name="post_residual_bn")(x)
    x = layers.Add(name="global_residual")([skip, x])

    for index in range(scale_factor.bit_length() - 1):
        x = upsample_block(x, filters, name=f"upsample_{index + 1}")

    # Training data is normalized to [0, 1], so sigmoid keeps targets and output aligned.
    outputs = layers.Conv2D(3, 9, padding="same", activation="sigmoid", name="sr_image")(x)
    return tf.keras.Model(inputs, outputs, name="srgan_generator")
