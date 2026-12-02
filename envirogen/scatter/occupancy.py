"""What is already placed on the plan: discs (trunks, rocks, props) and capsules (logs, fences, paths),
kept a gap apart, looked up through a spatial hash.

forestgen's `_Placed` grew its arrays with np.vstack on every add and scanned them all on every
test (O(n^2) over a build). Here discs live in a hash grid of `cell` metres, so a test only looks
at the discs nearby, and arrays grow by doubling.

    occ = Occupancy(gap=0.6)
    occ.keep_clear(a, b, half=1.5)          # a way through: nothing at all within 1.5 m
    if occ.free(x, y, r=0.3):
        occ.add(x, y, 0.3, crown=2.5)       # any extra per-disc data, read back as occ.data["crown"]
"""

from __future__ import annotations

import math

import numpy as np

from .. import geom2d


class Occupancy:
    def __init__(self, gap: float = 0.0, cell: float = 2.0):
        self.gap = float(gap)
        self.cell = float(cell)
        self.n = 0
        self._xy = np.zeros((64, 2))
        self._r = np.zeros(64)
        self._data: dict[str, np.ndarray] = {}
        self._grid: dict[tuple[int, int], list[int]] = {}
        self.max_r = 0.0
        #: Obstacles that are lines: (a, b, radius), kept `gap` from discs.
        self.segs: list[tuple[np.ndarray, np.ndarray, float]] = []
        #: Ways kept clear of everything: (a, b, half width), no gap added.
        self.clear: list[tuple[np.ndarray, np.ndarray, float]] = []
        #: Areas kept clear of everything: polygons [n, 2] (yards, slabs, buildings).
        self.areas: list[np.ndarray] = []

    # --------------------------------------------------------------------------- contents

    @property
    def xy(self) -> np.ndarray:
        return self._xy[: self.n]

    @property
    def r(self) -> np.ndarray:
        return self._r[: self.n]

    @property
    def data(self) -> dict[str, np.ndarray]:
        return {k: v[: self.n] for k, v in self._data.items()}

    def __len__(self) -> int:
        return self.n

    def _key(self, x: float, y: float) -> tuple[int, int]:
        return (math.floor(x / self.cell), math.floor(y / self.cell))

    def add(self, x: float, y: float, r: float, **data) -> int:
        """Place a disc; returns its index. Keyword arguments are stored per disc (numbers or bools)."""
        if self.n == len(self._r):
            self._xy = np.resize(self._xy, (2 * self.n, 2))
            self._r = np.resize(self._r, 2 * self.n)
            for k, v in self._data.items():
                self._data[k] = np.resize(v, 2 * self.n)
        k = self.n
        self._xy[k] = (x, y)
        self._r[k] = r
        for name, value in data.items():
            if name not in self._data:
                self._data[name] = np.zeros(len(self._r), np.asarray(value).dtype)
            self._data[name][k] = value
        self._grid.setdefault(self._key(x, y), []).append(k)
        self.max_r = max(self.max_r, float(r))
        self.n += 1
        return k

    def add_capsule(self, a, b, r: float) -> None:
        """A line obstacle (a log, a wall, a fence) of radius r."""
        self.segs.append((np.asarray(a, float)[:2], np.asarray(b, float)[:2], float(r)))

    def keep_clear(self, a, b, half: float) -> None:
        """A way kept clear of everything: nothing is placed within `half` of segment ab."""
        self.clear.append((np.asarray(a, float)[:2], np.asarray(b, float)[:2], float(half)))

    def keep_out(self, polygon: np.ndarray, margin: float = 0.0) -> None:
        """An area nothing is placed in (nor within `margin` of its edges)."""
        poly = np.asarray(polygon, float)[:, :2]
        self.areas.append(poly)
        if margin > 0:
            for a, b in zip(poly, np.roll(poly, -1, 0), strict=True):
                self.keep_clear(a, b, margin)

    @staticmethod
    def _in_area(P: np.ndarray, r, poly: np.ndarray) -> np.ndarray:
        """Whether discs of radius r at P touch a kept-out polygon (inside it, or within r of an edge)."""
        hit = geom2d.inside_polygon(P, poly)
        closed = np.vstack([poly, poly[:1]])
        for a, b in zip(closed[:-1], closed[1:], strict=True):
            hit |= geom2d.seg_dist_many(P, a, b) < r
        return hit

    def keep_clear_path(self, path: np.ndarray, half: float) -> None:
        path = np.asarray(path, float)
        for a, b in zip(path[:-1], path[1:], strict=True):
            self.keep_clear(a, b, half)

    # --------------------------------------------------------------------------- queries

    def near(self, x: float, y: float, reach: float) -> tuple[np.ndarray, np.ndarray]:
        """Indices of discs whose centres are within `reach` of (x, y), and their distances."""
        c = self.cell
        i0, i1 = math.floor((x - reach) / c), math.floor((x + reach) / c)
        j0, j1 = math.floor((y - reach) / c), math.floor((y + reach) / c)
        idx = [k for i in range(i0, i1 + 1) for j in range(j0, j1 + 1) for k in self._grid.get((i, j), ())]
        if not idx:
            return np.zeros(0, int), np.zeros(0)
        idx = np.asarray(idx)
        d = np.hypot(self._xy[idx, 0] - x, self._xy[idx, 1] - y)
        keep = d <= reach
        return idx[keep], d[keep]

    def free(self, x: float, y: float, r: float, gap: float | None = None, *, areas: bool = True) -> bool:
        """Whether a disc of radius r at (x, y) keeps `gap` (default the registry's) from every disc
        and line obstacle and stays out of every clear way and (with `areas`) every kept-out area:
        props go on a yard that rocks and trees are kept off."""
        gap = self.gap if gap is None else gap
        p = (x, y)
        if any(geom2d.seg_dist(p, a, b) < half + r for a, b, half in self.clear):
            return False
        if areas and any(self._in_area(np.array([p]), r, poly)[0] for poly in self.areas):
            return False
        idx, d = self.near(x, y, r + gap + self.max_r)
        if len(idx) and np.any(d < self._r[idx] + r + gap):
            return False
        return all(geom2d.seg_dist(p, a, b) >= rr + r + gap for a, b, rr in self.segs)

    def free_many(self, P: np.ndarray, r: float | np.ndarray, gap: float | None = None) -> np.ndarray:
        """`free` for many candidates at once (they are not tested against each other)."""
        P = np.asarray(P, float)
        r = np.broadcast_to(np.asarray(r, float), len(P))
        gap = self.gap if gap is None else gap
        ok = np.ones(len(P), bool)
        for a, b, half in self.clear:
            ok &= geom2d.seg_dist_many(P, a, b) >= half + r
        for a, b, rr in self.segs:
            ok &= geom2d.seg_dist_many(P, a, b) >= rr + r + gap
        for poly in self.areas:
            ok &= ~self._in_area(P, r, poly)
        if self.n:
            reach = float(r.max()) + gap + self.max_r
            keys = np.floor(P / self.cell).astype(int)
            span = int(math.ceil(reach / self.cell))
            for k in np.flatnonzero(ok):
                i, j = keys[k]
                idx = [m for di in range(-span, span + 1) for dj in range(-span, span + 1)
                       for m in self._grid.get((i + di, j + dj), ())]  # fmt: skip
                if idx:
                    idx = np.asarray(idx)
                    d = np.hypot(self._xy[idx, 0] - P[k, 0], self._xy[idx, 1] - P[k, 1])
                    if np.any(d < self._r[idx] + r[k] + gap):
                        ok[k] = False
        return ok

    def free_capsule(self, a, b, r: float, gap: float | None = None) -> bool:
        """Whether a capsule (a log, a fence run) of radius r along ab is clear."""
        gap = self.gap if gap is None else gap
        a, b = np.asarray(a, float)[:2], np.asarray(b, float)[:2]
        if any(geom2d.segs_dist(a, b, c, e) < half + r for c, e, half in self.clear):
            return False
        mid = (a + b) / 2
        reach = float(np.linalg.norm(b - a)) / 2 + r + gap + self.max_r
        idx, _ = self.near(mid[0], mid[1], reach)
        if len(idx) and np.any(geom2d.seg_dist_many(self._xy[idx], a, b) < self._r[idx] + r + gap):
            return False
        return all(geom2d.segs_dist(a, b, c, e) >= rr + r + gap for c, e, rr in self.segs)
