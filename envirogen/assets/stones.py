"""Stones in numpy: crushed gravel (trenchgen's `stone_shape`, without bmesh), rounded field stones and
boulders, and a gravel PointInstancer."""

from __future__ import annotations

import math

import numpy as np

from ..field.noise import fbm3
from ..meshdata import MeshData

#: trenchgen's crushed-stone colours: greywacke greys and a brown.
GRAVEL_COLOURS = (
    (0.10, 0.105, 0.11),
    (0.16, 0.155, 0.145),
    (0.13, 0.11, 0.085),
    (0.06, 0.06, 0.065),
    (0.21, 0.20, 0.185),
)


def icosphere(subdivisions: int = 1, radius: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Points and triangles of an icosphere. subdivisions 0 is the icosahedron (12 points), which is
    Blender's `create_icosphere(subdivisions=1)`."""
    t = (1 + math.sqrt(5)) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]  # fmt: skip
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]  # fmt: skip
    pts = [np.array(p, float) / np.linalg.norm(p) for p in v]
    faces = f
    for _ in range(subdivisions):
        mids: dict[tuple[int, int], int] = {}

        def mid(a, b, mids=mids):
            key = (min(a, b), max(a, b))
            if key not in mids:
                p = pts[a] + pts[b]
                pts.append(p / np.linalg.norm(p))
                mids[key] = len(pts) - 1
            return mids[key]

        new = []
        for a, b, c in faces:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            new += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = new
    return np.array(pts) * radius, np.array(faces, np.int32)


def crushed_stone(rng: np.random.Generator, size: float = 0.02) -> MeshData:
    """One crushed stone about `size` across, sitting on z=0: an icosahedron pushed about, flattened
    and cut by a few flat broken faces, faceted."""
    pts, tris = icosphere(0, size / 2)
    pts = pts * rng.uniform(0.85, 1.12, (len(pts), 1))
    for _ in range(int(rng.integers(2, 5))):
        n = rng.normal(0, 1, 3)
        n /= np.linalg.norm(n)
        over = pts @ n - size * 0.32
        pts = pts - np.outer(np.clip(over, 0, None), n)
    sx, sy, sz = 1.0, rng.uniform(0.6, 0.9), rng.uniform(0.35, 0.6)
    pts = pts * [sx, sy, sz] + [0, 0, size * sz * 0.35]
    return MeshData(pts, np.full(len(tris), 3), tris.ravel())


def rounded_stone(rng: np.random.Generator, radius: float = 0.1, *, squash: float = 0.7, jag: float = 0.25,
                  detail: int = 2) -> MeshData:  # fmt: skip
    """A field stone or boulder: an icosphere roughened by noise and squashed, sunk a little below
    z=0, with smooth normals (trenchgen's `lump`, forestgen's stones)."""
    pts, tris = icosphere(detail, 1.0)
    off = rng.uniform(0, 100, 3)
    bump = fbm3(pts * 1.6 + off, 3)
    pts = pts * (1 + jag * bump[:, None] / 1.5)
    pts = pts * [1.0, rng.uniform(0.75, 1.0), squash] * radius
    pts[:, 2] -= 0.15 * radius * squash
    nrm = pts / np.maximum(np.linalg.norm(pts, axis=1, keepdims=True), 1e-9)
    return MeshData(pts, np.full(len(tris), 3), tris.ravel(), normals=nrm)


def write_gravel(
    stage, path: str, looks, positions: np.ndarray, normals: np.ndarray, yaw: np.ndarray, scale: np.ndarray,
    *, shapes: int = 10, size: float = 0.02, colours=GRAVEL_COLOURS, seed: int = 0, tag: str = "gravel",
    proto: np.ndarray | None = None,
):  # fmt: skip
    """A PointInstancer of `shapes` crushed stones `size` across, in a few colours, lying on the
    ground (tilted fully onto `normals`), tagged for lidar (trenchgen's `write_gravel`)."""
    from .. import usd

    rng = np.random.default_rng(seed)
    # named by colour: Looks makes a name once, so another set of colours needs other names
    mats = [
        looks.preview("Stone_" + "_".join(f"{v:.3f}"[2:] for v in c), colour=c, rough=0.8, tag=tag) for c in colours
    ]
    protos = [usd.mesh_prototype(stage, path, f"Stone{k}", crushed_stone(rng, size), material=mats[k % len(mats)])
              for k in range(shapes)]  # fmt: skip
    if proto is None:
        proto = rng.integers(0, shapes, len(positions))
    return usd.write_instancer(
        stage,
        path,
        protos,
        positions,
        orientations=usd.quat.on_slope(normals, yaw, 1.0),
        scales=scale,
        proto_indices=proto,
        doc=f"{len(positions)} gravel stones instanced from {shapes} prototypes.",
    )
