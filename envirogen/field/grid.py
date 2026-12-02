"""Plan grids and the fields over them, with bilinear lookups.

- `Grid`: just the grid (corner `lo`, `cell` metres, `shape` rows x columns; row = y, column = x)
  and lookups into any field over it (`at(F, P)`). A site keeps many fields on one grid (heights,
  masks, distances): trenchgen's `layout.Grid` is this.
- `Heightfield(Grid)`: a grid with ground heights `z`, normals, slope, a mesh of it (forestgen's
  `layout.Site` queries).
"""

from __future__ import annotations

from functools import cached_property

import numpy as np

from ..meshdata import MeshData, heightfield_mesh
from .noise import SPLIT_AT, _split


class Grid:
    def __init__(self, lo, cell: float, shape: tuple[int, int]):
        self.lo = np.asarray(lo, float)[:2]
        self.cell = float(cell)
        self._shape = (int(shape[0]), int(shape[1]))

    @classmethod
    def covering(cls, lo, hi, cell: float, *, round_up: bool = True) -> Grid:
        """A grid over lo..hi, `cell` apart, both corners included (hi rounded up to whole cells, or
        down with round_up False, as trenchgen's Grid did)."""
        lo, hi = np.asarray(lo, float)[:2], np.asarray(hi, float)[:2]
        n = (np.ceil((hi - lo) / cell - 1e-9) if round_up else np.floor((hi - lo) / cell + 1e-9)).astype(int) + 1
        return cls(lo, cell, (n[1], n[0]))

    @property
    def shape(self) -> tuple[int, int]:
        return self._shape

    @property
    def nx(self) -> int:
        return self.shape[1]

    @property
    def ny(self) -> int:
        return self.shape[0]

    @property
    def hi(self) -> np.ndarray:
        return self.lo + self.cell * np.array([self.nx - 1, self.ny - 1])

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """(x0, y0, x1, y1)."""
        return (*self.lo.tolist(), *self.hi.tolist())

    @property
    def xs(self) -> np.ndarray:
        return self.lo[0] + self.cell * np.arange(self.nx)

    @property
    def ys(self) -> np.ndarray:
        return self.lo[1] + self.cell * np.arange(self.ny)

    @cached_property
    def _mesh_xy(self):
        return np.meshgrid(self.xs, self.ys)

    @property
    def X(self) -> np.ndarray:
        return self._mesh_xy[0]

    @property
    def Y(self) -> np.ndarray:
        return self._mesh_xy[1]

    @cached_property
    def P(self) -> np.ndarray:
        """Every grid point's (x, y), ``[ny*nx, 2]``, row by row."""
        return np.c_[self.X.ravel(), self.Y.ravel()]

    def like(self, fill: float = 0.0) -> np.ndarray:
        """A new field array over the grid."""
        return np.full(self.shape, float(fill))

    def _frac(self, x, y):
        gx = np.clip((np.asarray(x, float) - self.lo[0]) / self.cell, 0, self.nx - 1)
        gy = np.clip((np.asarray(y, float) - self.lo[1]) / self.cell, 0, self.ny - 1)
        i = np.minimum(gx.astype(int), self.nx - 2)
        j = np.minimum(gy.astype(int), self.ny - 2)
        return i, j, gx - i, gy - j

    def at(self, F: np.ndarray, x, y=None) -> np.ndarray:
        """Bilinear value of field F (the grid's shape, or flat) at points: ``at(F, P)`` for
        ``[..., 2]`` points or ``at(F, x, y)``. Clamped at the edges."""
        if y is None:
            P = np.asarray(x, float)
            x, y = P[..., 0], P[..., 1]
        F = np.asarray(F).reshape(self.shape)
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        if x.size >= 2 * SPLIT_AT:  # many points: in pieces on threads (noise._split), each on its own
            return _split(lambda a, b: self._at(F, a, b), x.ravel(), y.ravel()).reshape(x.shape)
        return self._at(F, x, y)

    def _at(self, F, x, y) -> np.ndarray:
        i, j, tx, ty = self._frac(x, y)
        return (F[j, i] * (1 - tx) * (1 - ty) + F[j, i + 1] * tx * (1 - ty)
                + F[j + 1, i] * (1 - tx) * ty + F[j + 1, i + 1] * tx * ty)  # fmt: skip

    def contains(self, P: np.ndarray, pad: float = 0.0) -> np.ndarray:
        P = np.asarray(P, float)
        return ((P[..., 0] >= self.lo[0] + pad) & (P[..., 0] <= self.hi[0] - pad)
                & (P[..., 1] >= self.lo[1] + pad) & (P[..., 1] <= self.hi[1] - pad))  # fmt: skip

    def index(self, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(row, column) of the nearest grid point to each point."""
        P = np.asarray(P, float)
        i = np.clip(np.round((P[..., 0] - self.lo[0]) / self.cell).astype(int), 0, self.nx - 1)
        j = np.clip(np.round((P[..., 1] - self.lo[1]) / self.cell).astype(int), 0, self.ny - 1)
        return j, i

    def window(self, centre, radius: float) -> tuple[slice, slice]:
        """Row and column slices covering a disc: work near something without touching the whole grid."""
        c = np.asarray(centre, float)
        i0 = int(np.clip(np.floor((c[0] - radius - self.lo[0]) / self.cell), 0, self.nx))
        i1 = int(np.clip(np.ceil((c[0] + radius - self.lo[0]) / self.cell) + 1, 0, self.nx))
        j0 = int(np.clip(np.floor((c[1] - radius - self.lo[1]) / self.cell), 0, self.ny))
        j1 = int(np.clip(np.ceil((c[1] + radius - self.lo[1]) / self.cell) + 1, 0, self.ny))
        return slice(j0, j1), slice(i0, i1)

    def within(self, centre, radius: float) -> np.ndarray:
        """Flat indices of the grid points within `radius` of `centre` (looking only near it)."""
        js, is_ = self.window(centre, radius)
        jj, ii = np.mgrid[js, is_]
        idx = (jj * self.nx + ii).ravel()
        c = np.asarray(centre, float)
        return idx[np.hypot(self.P[idx, 0] - c[0], self.P[idx, 1] - c[1]) < radius]


class Heightfield(Grid):
    def __init__(self, lo, cell: float, z: np.ndarray):
        self.z = np.asarray(z, float)
        if self.z.ndim != 2:
            raise ValueError("z must be [ny, nx]")
        super().__init__(lo, cell, self.z.shape)

    @classmethod
    def over(cls, lo, hi, cell: float, fill: float = 0.0) -> Heightfield:
        """A flat field covering lo..hi (both included, hi rounded up to whole cells)."""
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        nx, ny = (np.ceil((hi - lo) / cell - 1e-9).astype(int) + 1)[:2]
        return cls(lo, cell, np.full((ny, nx), float(fill)))

    @classmethod
    def from_function(cls, lo, hi, cell: float, fn) -> Heightfield:
        """A field of fn(X, Y) over the grid's points."""
        hf = cls.over(lo, hi, cell)
        hf.z = np.asarray(fn(hf.X, hf.Y), float).reshape(hf.shape)
        return hf

    @property
    def shape(self) -> tuple[int, int]:
        return self.z.shape  # follows z if it is replaced

    def copy(self) -> Heightfield:
        return Heightfield(self.lo, self.cell, self.z.copy())

    # --------------------------------------------------------------------------- lookups

    def sample(self, x, y=None, field: np.ndarray | None = None) -> np.ndarray:
        """Bilinear value of `field` (default the heights) at points: ``sample(P)`` for ``[n, 2]``
        points, or ``sample(x, y)`` for arrays of any matching shape. Clamped at the edges."""
        return self.at(self.z if field is None else field, x, y)

    height = sample

    def lift(self, P, height: float | np.ndarray = 0.0) -> np.ndarray:
        """Plan points (one [2] or [n, 2]; any z is ignored) `height` m above the ground, as [3] or
        [n, 3]: camera eyes, things standing on the ground."""
        P = np.asarray(P, float)
        xy = P[..., :2]
        return np.concatenate([xy, (self.sample(xy) + height)[..., None]], -1)

    def normal(self, x, y=None, *, over: float | None = None) -> np.ndarray:
        """Unit surface normals at points: central differences one cell either way, or `over` m
        either way (the ground's slope under something that size, not a clod's)."""
        if y is None:
            P = np.asarray(x, float)
            x, y = P[..., 0], P[..., 1]
        x, y = np.asarray(x, float), np.asarray(y, float)
        e = max(self.cell, over or 0.0)
        dx = (self.sample(x + e, y) - self.sample(x - e, y)) / (2 * e)
        dy = (self.sample(x, y + e) - self.sample(x, y - e)) / (2 * e)
        n = np.stack([-dx, -dy, np.ones_like(dx)], axis=-1)
        return n / np.linalg.norm(n, axis=-1, keepdims=True)

    def slope(self, x, y=None) -> np.ndarray:
        """Slope in degrees at points."""
        n = self.normal(x, y)
        return np.degrees(np.arccos(np.clip(n[..., 2], -1, 1)))

    def gradient(self) -> tuple[np.ndarray, np.ndarray]:
        """dz/dx, dz/dy on the grid."""
        gy, gx = np.gradient(self.z, self.cell)
        return gx, gy

    def normals_grid(self) -> np.ndarray:
        gx, gy = self.gradient()
        n = np.stack([-gx, -gy, np.ones_like(gx)], -1)
        return n / np.linalg.norm(n, axis=-1, keepdims=True)

    def resampled(self, cell: float) -> Heightfield:
        """The same ground on a grid of another cell size (bilinear)."""
        out = Heightfield.over(self.lo, self.hi, cell)
        out.z = self.sample(out.X, out.Y)
        return out

    # --------------------------------------------------------------------------- output

    def to_mesh(self, *, uv_scale: float | None = 1.0, step: int = 1) -> MeshData:
        """A quad mesh of the ground (every `step`-th grid point), smooth normals, planar st of
        uv_scale repeats per metre."""
        return heightfield_mesh(self.xs[::step], self.ys[::step], self.z[::step, ::step], uv_scale=uv_scale)

    def save(self, path) -> None:
        np.savez_compressed(path, lo=self.lo, cell=self.cell, z=self.z.astype(np.float32))

    @classmethod
    def load(cls, path) -> Heightfield:
        d = np.load(path)
        return cls(d["lo"], float(d["cell"]), d["z"])
