"""SRGAN model components."""

from .discriminator import build_discriminator
from .generator import build_generator
from .srgan import SRGAN

__all__ = ["SRGAN", "build_generator", "build_discriminator"]
