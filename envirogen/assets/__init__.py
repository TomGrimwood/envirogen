"""Procedural pieces many scenes use: grass tufts, stones and gravel, built parts."""

from . import grass, stones
from .parts import Parts, frame, rot_z

__all__ = ["grass", "stones", "Parts", "frame", "rot_z"]
