"""Visualisation helpers for SRGAN experiments."""

from pathlib import Path

import matplotlib.pyplot as plt
import tensorflow as tf


def save_comparison(lr_image: tf.Tensor, sr_image: tf.Tensor, hr_image: tf.Tensor, path: str | Path, title: str = "") -> None:
    """Save a three-panel LR/SR/HR comparison image."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 3, figsize=(15, 5))
    for axis, image, label in zip(axes, (lr_image, sr_image, hr_image), ("Low resolution", "SRGAN", "Ground truth")):
        axis.imshow(tf.clip_by_value(image, 0.0, 1.0).numpy())
        axis.set_title(label)
        axis.axis("off")
    if title:
        figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(target, dpi=150, bbox_inches="tight")
    plt.close(figure)
