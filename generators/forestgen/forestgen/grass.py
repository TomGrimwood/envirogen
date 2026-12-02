"""Grass: envirogen's tufts (envirogen.assets.grass, which grew from this file), written where the plan
put them."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from envirogen.assets.grass import BLADES_PER_TUFT, FLOWERING, NAMES, TINT, TUFTS, Tuft, write_grass

__all__ = ["BLADES_PER_TUFT", "FLOWERING", "NAMES", "TINT", "TUFTS", "Tuft", "write"]


def write(stage, path: str, xy: np.ndarray, z: np.ndarray, normals: np.ndarray, proto: np.ndarray,
          yaw: np.ndarray, scale: np.ndarray, season: str, folder: Path, seed: int) -> None:  # fmt: skip
    """A point instancer of grass tufts at `path` (prototypes beside it), with its blade material."""
    from . import build

    if len(xy):
        write_grass(stage, path, build.LOOKS, folder, np.c_[xy, z], normals, yaw, scale, proto, season=season, seed=seed)
