"""Measuring a scene off a photo: a camera in the scene that matches the photo's (`camera.pointed`,
`camera.photo_lens`), and a pixel in the photo cast through it onto what it shows.

    match = photomatch.Match("PhotoLab.usda", "/World/Cameras/Photo", (4032, 3024))
    match.on_level((3255, 2235), 0.836)          # a point on a level surface 0.836 m up: (x, y)
    match.on_wall((3117, 866), y=4.562)          # on an upright plane y = 4.562: (x, z)
    match.on_wall((3117, 866), x=-2.8)           # or x = -2.8: (y, z)
    match.height_over((3255, 1955), (0.66, 3.50))  # how high a point straight above (x, y) is
    match.on_plane((1380, 460), (0, -1, 2.75), (0, -0.073, 1))  # on any plane (a sloping ceiling)

Heights are above the floor: `floor` is the floor's height in the scene (a range's sensors are
at its origin, its floor below them: -1.55). Pixels are the photo's, (x right, y down) from its top left.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class Match:
    """A scene's camera, matched to a photo `size` (width, height) pixels."""

    def __init__(self, usd: str | Path, camera: str, size: tuple[int, int], *, floor: float = 0.0):
        from pxr import Usd, UsdGeom

        self._stage = Usd.Stage.Open(str(usd))  # held: its prims live as long as it does
        prim = self._stage.GetPrimAtPath(camera)
        if not prim:
            raise ValueError(f"no camera {camera} in {usd}")
        self.frustum = UsdGeom.Camera(prim).GetCamera(0.0).frustum
        self.size, self.floor = size, floor

    def ray(self, px) -> tuple[np.ndarray, np.ndarray]:
        """Where the pixel's ray starts, and its way (heights above the floor)."""
        from pxr import Gf

        w, h = self.size
        r = self.frustum.ComputePickRay(Gf.Vec2d(2 * px[0] / w - 1, 1 - 2 * px[1] / h))
        o = np.array(r.startPoint) - (0, 0, self.floor)
        return o, np.array(r.direction)

    def on_level(self, px, z: float) -> np.ndarray:
        """(x, y) where the pixel's ray meets the level surface `z` up."""
        o, d = self.ray(px)
        p = o + (z - o[2]) / d[2] * d
        return p[:2]

    def on_wall(self, px, *, x: float | None = None, y: float | None = None) -> np.ndarray:
        """Where the pixel's ray meets the upright plane x = `x` (then (y, z)) or y = `y` (then (x, z))."""
        o, d = self.ray(px)
        axis, value = (0, x) if x is not None else (1, y)
        p = o + (value - o[axis]) / d[axis] * d
        return p[[1, 2]] if axis == 0 else p[[0, 2]]

    def on_plane(self, px, point, normal) -> np.ndarray:
        """Where the pixel's ray meets the plane through `point` (heights above the floor) with
        `normal` (a sloping ceiling, a leaning board): (x, y, z)."""
        o, d = self.ray(px)
        q, n = np.asarray(point, float), np.asarray(normal, float)
        return o + ((q - o) @ n) / (d @ n) * d

    def height_over(self, px, foot) -> float:
        """How high the point is that the pixel shows straight above `foot` (x, y): the height on
        the upright line through it nearest the pixel's ray."""
        o, d = self.ray(px)
        q, u = np.array([foot[0], foot[1], 0.0]), np.array([0.0, 0.0, 1.0])
        w0 = o - q
        a, b, c, e, f = d @ d, d @ u, u @ u, d @ w0, u @ w0
        return float((a * f - b * e) / (a * c - b * b))
