"""Architectures CycleGAN (générateurs ResNet, discriminateurs PatchGAN)."""

from aquavision.models.discriminator import PatchDiscriminator
from aquavision.models.generator import ResnetGenerator

__all__ = ["PatchDiscriminator", "ResnetGenerator"]
