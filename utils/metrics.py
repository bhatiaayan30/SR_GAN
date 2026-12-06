"""Quality metrics for super-resolution output."""

import tensorflow as tf


def psnr(hr_images: tf.Tensor, sr_images: tf.Tensor) -> tf.Tensor:
    return tf.reduce_mean(tf.image.psnr(hr_images, tf.clip_by_value(sr_images, 0.0, 1.0), max_val=1.0))


def ssim(hr_images: tf.Tensor, sr_images: tf.Tensor) -> tf.Tensor:
    return tf.reduce_mean(tf.image.ssim(hr_images, tf.clip_by_value(sr_images, 0.0, 1.0), max_val=1.0))


def evaluate_batch(hr_images: tf.Tensor, sr_images: tf.Tensor) -> dict[str, float]:
    return {"psnr": float(psnr(hr_images, sr_images).numpy()), "ssim": float(ssim(hr_images, sr_images).numpy())}
