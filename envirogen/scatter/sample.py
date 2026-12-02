"""Where to put things: random, density-driven and evenly spaced points, weighted picks, dart
throwing against an `Occupancy`, and settling points onto the ground."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from .occupancy import Occupancy


def uniform(rng: np.random.Generator, lo, hi, n: int) -> np.ndarray:
    lo, hi = np.asarray(lo, float)[:2], np.asarray(hi, float)[:2]
    return lo + rng.random((int(n), 2)) * (hi - lo)


def by_density(
    rng: np.random.Generator, lo, hi, density: float | Callable[[np.ndarray], np.ndarray], *,
    peak: float | None = None, jitter: float = 0.0,
) -> np.ndarray:  # fmt: skip
    """Points at `density` per m^2: a number, or a function of ``[n, 2]`` points giving each its
    density (thinned from `peak`, the most it ever gives; measured on a sample if not given)."""
    lo, hi = np.asarray(lo, float)[:2], np.asarray(hi, float)[:2]
    area = float(np.prod(hi - lo))
    if not callable(density):
        return uniform(rng, lo, hi, rng.poisson(area * density))
    if peak is None:
        peak = float(np.max(density(uniform(rng, lo, hi, 4096)))) * 1.2
    if peak <= 0:
        return np.zeros((0, 2))
    P = uniform(rng, lo, hi, rng.poisson(area * peak))
    keep = rng.random(len(P)) * peak < density(P)
    P = P[keep]
    if jitter:
        P = P + rng.normal(0, jitter, P.shape)
    return P


def poisson_disk(
    rng: np.random.Generator, lo, hi, radius: float, *, k: int = 30, mask: Callable[[np.ndarray], np.ndarray] | None = None,
    limit: int | None = None,
) -> np.ndarray:  # fmt: skip
    """Points no closer than `radius` filling lo..hi (Bridson). `mask(P)` keeps candidates where
    True (only inside a field, off the roads). `limit` stops after that many."""
    lo, hi = np.asarray(lo, float)[:2], np.asarray(hi, float)[:2]
    cell = radius / math.sqrt(2)
    shape = np.ceil((hi - lo) / cell).astype(int) + 1
    grid = -np.ones((shape[1], shape[0]), int)
    pts: list[np.ndarray] = []

    def ok(p):
        if np.any(p < lo) or np.any(p > hi):
            return False
        i, j = ((p - lo) / cell).astype(int)
        j0, j1, i0, i1 = max(j - 2, 0), min(j + 3, shape[1]), max(i - 2, 0), min(i + 3, shape[0])
        near = grid[j0:j1, i0:i1]
        near = near[near >= 0]
        return not len(near) or np.min(np.hypot(*(np.asarray([pts[m] for m in near]) - p).T)) >= radius

    def put(p):
        i, j = ((p - lo) / cell).astype(int)
        grid[j, i] = len(pts)
        pts.append(p)

    start = lo + rng.random(2) * (hi - lo)
    for _ in range(100):
        if mask is None or mask(start[None])[0]:
            break
        start = lo + rng.random(2) * (hi - lo)
    put(start)
    active = [0]
    while active and (limit is None or len(pts) < limit):
        a = active[int(rng.integers(len(active)))]
        ang = rng.uniform(0, 2 * math.pi, k)
        dist = radius * np.sqrt(rng.uniform(1, 4, k))
        cand = pts[a] + np.c_[np.cos(ang), np.sin(ang)] * dist[:, None]
        if mask is not None:
            cand = cand[mask(cand)]
        placed = False
        for c in cand:
            if ok(c):
                put(c)
                active.append(len(pts) - 1)
                placed = True
                break
        if not placed:
            active.remove(a)
    out = np.asarray(pts)
    if mask is not None and len(out):
        out = out[mask(out)]
    return out


def spaced(P: np.ndarray, radius: float, order: np.ndarray | None = None) -> np.ndarray:
    """Which of the points to keep so none are closer than `radius`, taking them in `order` (e.g. by
    importance; default as given). Greedy, through a hash grid (treegen's `_spaced`)."""
    P = np.asarray(P, float)[:, :2]
    order = np.arange(len(P)) if order is None else np.asarray(order)
    keep = np.zeros(len(P), bool)
    grid: dict[tuple[int, int], list[int]] = {}
    for k in order:
        i, j = int(P[k, 0] // radius), int(P[k, 1] // radius)
        near = [m for di in (-1, 0, 1) for dj in (-1, 0, 1) for m in grid.get((i + di, j + dj), ())]
        if near and np.min(np.hypot(*(P[near] - P[k]).T)) < radius:
            continue
        keep[k] = True
        grid.setdefault((i, j), []).append(int(k))
    return keep


def weighted(rng: np.random.Generator, weights, n: int) -> np.ndarray:
    """n indices drawn by weight."""
    w = np.asarray(weights, float)
    return rng.choice(len(w), size=int(n), p=w / w.sum())


def pick(rng: np.random.Generator, table: dict):
    """One key of a {key: weight} table, by weight."""
    keys = list(table)
    return keys[int(weighted(rng, [table[k] for k in keys], 1)[0])]


def throw(
    rng: np.random.Generator,
    occupancy: Occupancy,
    count: int,
    *,
    sample: Callable[[np.random.Generator], tuple[float, float]],
    radius: float | Callable[[np.random.Generator], float],
    tries: int | None = None,
    accept: Callable[[float, float, float], bool] | None = None,
    gap: float | None = None,
    data: Callable[[float, float, float], dict] | None = None,
) -> list[tuple[float, float, float]]:
    """Dart throwing: up to `count` discs, each at a point from `sample(rng)` with a radius from
    `radius`, kept where `occupancy.free` and `accept(x, y, r)` allow, added to the occupancy (with
    `data(x, y, r)` stored per disc). Gives up after `tries` throws (default 30 per disc). Returns
    (x, y, r) of each placed. forestgen's `_throw`, without the trees in it."""
    tries = tries or 30 * count
    placed = []
    for _ in range(tries):
        if len(placed) >= count:
            break
        x, y = sample(rng)
        r = radius(rng) if callable(radius) else float(radius)
        if accept is not None and not accept(x, y, r):
            continue
        if not occupancy.free(x, y, r, gap):
            continue
        occupancy.add(x, y, r, **(data(x, y, r) if data else {}))
        placed.append((x, y, r))
    return placed


def settle(hf, P: np.ndarray, *, sink: float | np.ndarray = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Points [n, 2] set on the ground: [n, 3] positions (sunk `sink` m into it) and unit normals."""
    P = np.asarray(P, float)[:, :2]
    z = hf.sample(P) - sink
    return np.c_[P, z], hf.normal(P)
