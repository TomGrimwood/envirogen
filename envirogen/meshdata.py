"""Polygon meshes as plain numpy arrays, with no USD or Blender, so any stage of a build (planning,
a Blender job, a USD writer) can pass them around.

A `MeshData` is USD's own layout: points, a vertex count per face, and the face-vertex indices,
with optional texture coordinates and normals (one per point: "vertex", or one per face-vertex:
"faceVarying"), and an optional group per face, which becomes a GeomSubset with its own material
when written.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class MeshData:
    points: np.ndarray  # [n, 3] float
    counts: np.ndarray  # [f] int
    indices: np.ndarray  # [sum(counts)] int
    st: np.ndarray | None = None  # [n, 2] (vertex) or [len(indices), 2] (faceVarying)
    normals: np.ndarray | None = None  # [n, 3] or [len(indices), 3]
    groups: np.ndarray | None = None  # [f] int: index into group_names, per face
    group_names: list[str] = field(default_factory=list)

    def __post_init__(self):
        self.points = np.asarray(self.points, np.float64).reshape(-1, 3)
        self.counts = np.asarray(self.counts, np.int32).ravel()
        self.indices = np.asarray(self.indices, np.int32).ravel()
        if self.st is not None:
            self.st = np.asarray(self.st, np.float64).reshape(-1, 2)
        if self.normals is not None:
            self.normals = np.asarray(self.normals, np.float64).reshape(-1, 3)
        if self.groups is not None:
            self.groups = np.asarray(self.groups, np.int32).ravel()

    @property
    def n_points(self) -> int:
        return len(self.points)

    @property
    def n_faces(self) -> int:
        return len(self.counts)

    def interpolation(self, values: np.ndarray | None) -> str | None:
        """'vertex' or 'faceVarying' for a per-point or per-face-vertex array."""
        if values is None:
            return None
        if len(values) == self.n_points:
            return "vertex"
        if len(values) == len(self.indices):
            return "faceVarying"
        raise ValueError(f"{len(values)} values for {self.n_points} points and {len(self.indices)} face-vertices")

    def extent(self) -> tuple[np.ndarray, np.ndarray]:
        return self.points.min(0), self.points.max(0)

    def face_starts(self) -> np.ndarray:
        return np.r_[0, np.cumsum(self.counts)[:-1]].astype(np.int64)

    def face_centres(self) -> np.ndarray:
        """Mean of each face's points ([f, 3])."""
        if len(self.counts) and np.all(self.counts == self.counts[0]):
            return self.points[self.indices.reshape(-1, self.counts[0])].mean(1)
        face = np.repeat(np.arange(self.n_faces), self.counts)
        sums = np.zeros((self.n_faces, 3))
        np.add.at(sums, face, self.points[self.indices])
        return sums / self.counts[:, None]

    def subsets(self) -> dict[str, np.ndarray]:
        """Face indices for each group name that has any faces."""
        if self.groups is None:
            return {}
        return {n: f for k, n in enumerate(self.group_names) if len(f := np.flatnonzero(self.groups == k))}

    def transformed(self, matrix: np.ndarray) -> MeshData:
        """A copy moved by a 4x4 matrix (column vectors: p' = M @ p), normals by its inverse transpose."""
        M = np.asarray(matrix, float)
        pts = self.points @ M[:3, :3].T + M[:3, 3]
        nrm = None
        if self.normals is not None:
            nrm = self.normals @ np.linalg.inv(M[:3, :3])
            nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
        return MeshData(pts, self.counts, self.indices, self.st, nrm, self.groups, list(self.group_names))

    def translated(self, offset) -> MeshData:
        return MeshData(self.points + np.asarray(offset, float), self.counts, self.indices, self.st, self.normals,
                        self.groups, list(self.group_names))  # fmt: skip

    @staticmethod
    def concat(parts: list[MeshData]) -> MeshData:
        """One mesh from many. Texture coordinates and normals are kept only if every part has them
        with the same interpolation; groups are merged by name (a part without groups is "default")."""
        parts = [p for p in parts if p is not None and p.n_faces]
        if not parts:
            return MeshData(np.zeros((0, 3)), [], [])
        offsets = np.cumsum([0] + [p.n_points for p in parts[:-1]])
        pts = np.concatenate([p.points for p in parts])
        counts = np.concatenate([p.counts for p in parts])
        idx = np.concatenate([p.indices + o for p, o in zip(parts, offsets, strict=True)])

        def joined(attr):
            vals = [getattr(p, attr) for p in parts]
            if any(v is None for v in vals):
                return None
            kinds = {p.interpolation(v) for p, v in zip(parts, vals, strict=True)}
            return np.concatenate(vals) if len(kinds) == 1 else None

        groups, names = None, []
        if any(p.groups is not None for p in parts):
            for p in parts:
                for n in p.group_names if p.groups is not None else ["default"]:
                    if n not in names:
                        names.append(n)
            per = []
            for p in parts:
                if p.groups is None:
                    per.append(np.full(p.n_faces, names.index("default"), np.int32))
                else:
                    remap = np.array([names.index(n) for n in p.group_names], np.int32)
                    per.append(remap[p.groups])
            groups = np.concatenate(per)
        return MeshData(pts, counts, idx, joined("st"), joined("normals"), groups, names)


def grid_quads(nx: int, ny: int) -> np.ndarray:
    """Quad faces ([(nx-1)*(ny-1), 4] point indices, counter-clockwise seen from +Z) over a grid of
    points numbered row by row (row = y): forestgen's terrain and logs, trenchgen's ground block."""
    idx = np.arange(nx * ny).reshape(ny, nx)
    return np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], -1).reshape(-1, 4)


def heightfield_mesh(xs: np.ndarray, ys: np.ndarray, z: np.ndarray, *, uv_scale: float | None = 1.0) -> MeshData:
    """A quad mesh over a height grid (z[ny, nx] at xs[nx], ys[ny]) with smooth vertex normals and,
    if `uv_scale` is given, planar texture coordinates of uv_scale repeats per metre."""
    xs, ys, z = np.asarray(xs, float), np.asarray(ys, float), np.asarray(z, float)
    ny, nx = z.shape
    gx, gy = np.meshgrid(xs, ys)
    hy, hx = np.gradient(z, ys, xs)
    nrm = np.stack([-hx, -hy, np.ones_like(z)], -1)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    quads = grid_quads(nx, ny)
    st = np.c_[gx.ravel(), gy.ravel()] * uv_scale if uv_scale else None
    return MeshData(np.c_[gx.ravel(), gy.ravel(), z.ravel()], np.full(len(quads), 4), quads.ravel(), st,
                    nrm.reshape(-1, 3))  # fmt: skip
