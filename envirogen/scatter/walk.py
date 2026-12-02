"""Where a person can walk: a blocked/free grid over the plan, reachability, routes and distances.

forestgen checked the forest was walkable and found a route through it; trenchgen measured walking
distances round the trenches for its surveyor. Both are this grid:

    wg = WalkGrid(lo, hi, cell=0.2)
    wg.block_disc(x, y, r) / block_capsule(a, b, r) / block_mask(fn) / block_polygon(poly)
    wg.clear_capsule(a, b, half)             # a crossing or bridge laid over a blocked strip
    free = wg.inflated(body=0.35)            # room for a body
    path = wg.route(a, b, body=0.35)         # [n, 2] metres, or None
"""

from __future__ import annotations

import heapq
import math

import numpy as np

from .. import geom2d


def chamfer_distance(blocked: np.ndarray, cell: float) -> np.ndarray:
    """Roughly how far each cell is from the nearest blocked one (m): two chamfer passes (forestgen)."""
    d = np.where(blocked, 0.0, 1e9)
    h, w = d.shape
    diag = cell * math.sqrt(2)
    for _ in range(2):
        for j in range(1, h):
            d[j] = np.minimum(d[j], d[j - 1] + cell)
            d[j, 1:] = np.minimum(d[j, 1:], d[j - 1, :-1] + diag)
            d[j, :-1] = np.minimum(d[j, :-1], d[j - 1, 1:] + diag)
        for j in range(h - 2, -1, -1):
            d[j] = np.minimum(d[j], d[j + 1] + cell)
            d[j, 1:] = np.minimum(d[j, 1:], d[j + 1, :-1] + diag)
            d[j, :-1] = np.minimum(d[j, :-1], d[j + 1, 1:] + diag)
        for i in range(1, w):
            d[:, i] = np.minimum(d[:, i], d[:, i - 1] + cell)
        for i in range(w - 2, -1, -1):
            d[:, i] = np.minimum(d[:, i], d[:, i + 1] + cell)
    return d


def flood(free: np.ndarray, start: tuple[int, int]) -> np.ndarray:
    """Cells reachable from `start` through free cells (8-way), as a bool grid."""
    seen = np.zeros_like(free, bool)
    if not free[start]:
        return seen
    seen[start] = True
    front = seen.copy()
    while front.any():
        nb = np.zeros_like(front)
        nb[1:] |= front[:-1]
        nb[:-1] |= front[1:]
        nb[:, 1:] |= front[:, :-1]
        nb[:, :-1] |= front[:, 1:]
        nb[1:, 1:] |= front[:-1, :-1]
        nb[:-1, :-1] |= front[1:, 1:]
        nb[1:, :-1] |= front[:-1, 1:]
        nb[:-1, 1:] |= front[1:, :-1]
        front = nb & free & ~seen
        seen |= front
    return seen


_STEPS = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
          (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]  # fmt: skip


def astar(blocked: np.ndarray, cost: np.ndarray | None, start: tuple[int, int], goal: tuple[int, int]):
    """Cheapest 8-way path of (row, col) cells from start to goal avoiding blocked cells, each step
    costing its length times the cost of the cell entered (default 1). None if there is none."""
    h, w = blocked.shape
    cost = np.ones(blocked.shape) if cost is None else cost
    best = {start: 0.0}
    came: dict = {}
    heap = [(0.0, start)]
    gj, gi = goal
    while heap:
        _, cur = heapq.heappop(heap)
        if cur == goal:
            path = [cur]
            while cur in came:
                cur = came[cur]
                path.append(cur)
            return path[::-1]
        j, i = cur
        g = best[cur]
        for dj, di, s in _STEPS:
            nj, ni = j + dj, i + di
            if 0 <= nj < h and 0 <= ni < w and not blocked[nj, ni]:
                ng = g + s * cost[nj, ni]
                if ng < best.get((nj, ni), 1e18):
                    best[(nj, ni)] = ng
                    came[(nj, ni)] = cur
                    heapq.heappush(heap, (ng + math.hypot(nj - gj, ni - gi), (nj, ni)))
    return None


class WalkGrid:
    def __init__(self, lo, hi, cell: float = 0.2):
        self.lo = np.asarray(lo, float)[:2]
        self.cell = float(cell)
        n = np.ceil((np.asarray(hi, float)[:2] - self.lo) / cell).astype(int) + 1
        self.blocked = np.zeros((n[1], n[0]), bool)
        self.cost = np.ones(self.blocked.shape)

    @property
    def shape(self):
        return self.blocked.shape

    def centres(self) -> np.ndarray:
        """[ny, nx, 2] cell centres."""
        ys = self.lo[1] + self.cell * np.arange(self.shape[0])
        xs = self.lo[0] + self.cell * np.arange(self.shape[1])
        X, Y = np.meshgrid(xs, ys)
        return np.stack([X, Y], -1)

    def at(self, p) -> tuple[int, int]:
        ij = np.round((np.asarray(p, float)[:2] - self.lo) / self.cell).astype(int)
        return (int(np.clip(ij[1], 0, self.shape[0] - 1)), int(np.clip(ij[0], 0, self.shape[1] - 1)))

    def to_world(self, cells) -> np.ndarray:
        rc = np.asarray(cells, float)
        return self.lo + rc[:, ::-1] * self.cell

    def _window(self, lo, hi):
        j0, i0 = self.at(lo)
        j1, i1 = self.at(hi)
        return slice(j0, j1 + 1), slice(i0, i1 + 1)

    def _apply(self, lo, hi, test, value: bool) -> None:
        js, is_ = self._window(lo, hi)
        C = self.centres()[js, is_]
        hit = test(C.reshape(-1, 2)).reshape(C.shape[:2])
        self.blocked[js, is_] = np.where(hit, value, self.blocked[js, is_])

    def block_disc(self, x: float, y: float, r: float) -> None:
        c = np.array([x, y])
        self._apply(c - r, c + r, lambda P: np.hypot(*(P - c).T) <= r, True)

    def block_capsule(self, a, b, r: float) -> None:
        a, b = np.asarray(a, float)[:2], np.asarray(b, float)[:2]
        self._apply(np.minimum(a, b) - r, np.maximum(a, b) + r, lambda P: geom2d.seg_dist_many(P, a, b) <= r, True)

    def clear_capsule(self, a, b, half: float) -> None:
        a, b = np.asarray(a, float)[:2], np.asarray(b, float)[:2]
        self._apply(np.minimum(a, b) - half, np.maximum(a, b) + half,
                    lambda P: geom2d.seg_dist_many(P, a, b) <= half, False)  # fmt: skip

    def block_polygon(self, poly: np.ndarray) -> None:
        poly = np.asarray(poly, float)
        self._apply(poly.min(0), poly.max(0), lambda P: geom2d.inside_polygon(P, poly), True)

    def block_mask(self, fn) -> None:
        """Block wherever fn(points [n, 2]) is True (steep ground, water, inside a fence)."""
        C = self.centres()
        self.blocked |= np.asarray(fn(C.reshape(-1, 2)), bool).reshape(self.shape)

    def inflated(self, body: float = 0.35) -> np.ndarray:
        """Free cells with room for a body of radius `body`."""
        if body <= 0:
            return ~self.blocked
        return chamfer_distance(self.blocked, self.cell) > body

    def reachable(self, start, body: float = 0.35) -> np.ndarray:
        return flood(self.inflated(body), self.at(start))

    def distances_from(self, a, *, body: float = 0.35, cap: float = 1e9) -> np.ndarray:
        """Metres walked from `a` to every cell (8-way steps through free cells; `cap` where there is
        no way), as a grid. Vectorised wavefront: one call answers every distance from `a`, which
        is what trenchgen's survey ordering wanted from its per-pair search."""
        free = self.inflated(body)
        s = self.at(a)
        free[s] = True
        d = np.full(self.shape, np.inf)
        d[s] = 0.0
        c, diag = self.cell, self.cell * math.sqrt(2)
        steps = [
            (1, 0, c),
            (-1, 0, c),
            (0, 1, c),
            (0, -1, c),
            (1, 1, diag),
            (1, -1, diag),
            (-1, 1, diag),
            (-1, -1, diag),
        ]
        h, w = self.shape
        while True:
            new = d.copy()
            for dy, dx, cost in steps:
                src = d[max(-dy, 0) : h - max(dy, 0), max(-dx, 0) : w - max(dx, 0)]
                dst = new[max(dy, 0) : h - max(-dy, 0), max(dx, 0) : w - max(-dx, 0)]
                np.minimum(dst, src + cost, out=dst)
            new[~free] = np.inf
            if np.array_equal(new, d):
                break
            d = new
        return np.where(np.isfinite(d), d, cap)

    def route(self, a, b, *, body: float = 0.35, simplify: float | None = None) -> np.ndarray | None:
        """A walk from a to b in metres ([n, 2]), or None if there is none; simplified to within
        `simplify` m (default one cell)."""
        free = self.inflated(body)
        s, g = self.at(a), self.at(b)
        free[s] = free[g] = True
        cells = astar(~free, self.cost, s, g)
        if cells is None:
            return None
        return geom2d.simplify(self.to_world(cells), self.cell if simplify is None else simplify)

    def distance(self, a, b, *, body: float = 0.35, cap: float = np.inf) -> float:
        """Metres walked from a to b round what is in the way (cap if there is no way)."""
        path = self.route(a, b, body=body, simplify=0.0)
        return cap if path is None else min(geom2d.length(path), cap)
