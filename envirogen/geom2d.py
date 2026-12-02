"""Plan-view geometry on numpy arrays: polylines and distances to segments.

Points are ``[n, 2]`` (or ``[n, 3]`` where noted) float arrays, in metres.
"""

from __future__ import annotations

import math

import numpy as np


def length(path: np.ndarray) -> float:
    """Length along a polyline."""
    path = np.asarray(path, float)
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()) if len(path) > 1 else 0.0


def arclength(path: np.ndarray) -> np.ndarray:
    """Distance along the polyline at each of its points, starting at 0."""
    path = np.asarray(path, float)
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]


def resample(path: np.ndarray, step: float, *, keep_end: bool = True) -> np.ndarray:
    """Points evenly spaced along a polyline, about `step` apart (any dimension).

    With `keep_end`, both ends are kept and the spacing shrunk to fit, never more than `step` apart
    (trenchgen's `plan._resample`; its `layout.resample` rounded the other way). Without it, points
    are exactly `step` apart from the start and the last falls short of the end (forestgen's
    `build._resample`). A path of no length gives its first point."""
    path = np.asarray(path, float)
    s = arclength(path)
    if s[-1] < 1e-9:
        return path[:1].copy()
    if keep_end:
        at = np.linspace(0, s[-1], max(int(np.ceil(s[-1] / step - 1e-9)), 1) + 1)
    else:
        at = np.arange(0, s[-1], step)
    return np.stack([np.interp(at, s, path[:, k]) for k in range(path.shape[1])], 1)


def point_at(path: np.ndarray, s: float | np.ndarray) -> np.ndarray:
    """Points at distances `s` along a polyline (clamped to its ends)."""
    path = np.asarray(path, float)
    cum = arclength(path)
    s = np.asarray(s, float)
    return np.stack([np.interp(s, cum, path[:, k]) for k in range(path.shape[1])], -1)


def tangents(path: np.ndarray) -> np.ndarray:
    """Unit direction along a polyline at each point (central differences)."""
    path = np.asarray(path, float)
    t = np.gradient(path, axis=0)
    return t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)


def normals(path: np.ndarray) -> np.ndarray:
    """Unit left-hand normals of a 2D polyline at each point."""
    t = tangents(path)
    return np.c_[-t[:, 1], t[:, 0]]


def offset(path: np.ndarray, dist: float | np.ndarray) -> np.ndarray:
    """The 2D polyline moved `dist` to its left (negative: right), point by point."""
    d = np.asarray(dist, float)
    return np.asarray(path, float) + normals(path) * (d[:, None] if d.ndim else d)


def smooth_path(path: np.ndarray, sigma: float, step: float | None = None, closed: bool = False) -> np.ndarray:
    """A polyline smoothed with a Gaussian of `sigma` metres along it, resampled to `step` first
    (default sigma / 3). Ends stay put on an open line."""
    path = np.asarray(path, float)
    step = step or sigma / 3
    p = resample(path, step)
    if len(p) < 3 or sigma <= 0:
        return p
    r = max(int(3 * sigma / step), 1)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) * step / sigma) ** 2)
    k /= k.sum()
    if closed:
        padded = np.concatenate([p[-r - 1 : -1], p, p[1 : r + 1]])
    else:
        padded = np.concatenate([2 * p[0] - p[r:0:-1], p, 2 * p[-1] - p[-2 : -r - 2 : -1]])
    out = np.stack([np.convolve(padded[:, c], k, "valid") for c in range(p.shape[1])], 1)
    if not closed:
        out[0], out[-1] = p[0], p[-1]
    return out


# --------------------------------------------------------------------------- distances


def seg_dist(p, a, b) -> float:
    """Distance from one point to segment ab, in plain floats (fast for single calls)."""
    ax, ay, bx, by = float(a[0]), float(a[1]), float(b[0]), float(b[1])
    px, py = float(p[0]), float(p[1])
    dx, dy = bx - ax, by - ay
    t = ((px - ax) * dx + (py - ay) * dy) / max(dx * dx + dy * dy, 1e-12)
    t = 0.0 if t < 0 else 1.0 if t > 1 else t
    return math.hypot(px - ax - t * dx, py - ay - t * dy)


def seg_dist_many(points: np.ndarray, a, b) -> np.ndarray:
    """Distance from each of many points to segment ab."""
    points = np.asarray(points, float)
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = b - a
    t = np.clip(((points - a) @ ab) / max(float(ab @ ab), 1e-12), 0, 1)
    return np.linalg.norm(points - (a + t[:, None] * ab), axis=1)


def polyline_dist(points: np.ndarray, path: np.ndarray, *, signed: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Distance from each point to a 2D polyline, and the distance along the polyline of the nearest
    place on it. With `signed`, points to the left of the line (walking along it) are positive and
    to the right negative. Vectorised over points, looped over segments."""
    points = np.asarray(points, float)[..., :2]
    path = np.asarray(path, float)[:, :2]
    cum = arclength(path)
    best = np.full(len(points), np.inf)
    along = np.zeros(len(points))
    side = np.ones(len(points))
    for k in range(len(path) - 1):
        a, b = path[k], path[k + 1]
        ab = b - a
        L2 = max(float(ab @ ab), 1e-12)
        rel = points - a
        t = np.clip((rel @ ab) / L2, 0, 1)
        d = np.linalg.norm(rel - t[:, None] * ab, axis=1)
        closer = d < best
        best = np.where(closer, d, best)
        along = np.where(closer, cum[k] + t * math.sqrt(L2), along)
        if signed:
            cross = ab[0] * rel[:, 1] - ab[1] * rel[:, 0]
            side = np.where(closer, np.where(cross >= 0, 1.0, -1.0), side)
    return (best * side if signed else best), along


def polyline_dist_near(points: np.ndarray, path: np.ndarray, reach: float, *, signed: bool = False,
                       far: float = 1e6) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """polyline_dist for points near the line, fast: exact for points within `reach` of it, `far` (and
    -1 along) for points further. The path's vertices (resampled no more than reach/2 apart) are
    hashed into cells `reach` across; each point finds its nearest vertex among the 3 x 3 cells round
    it and is measured against the two segments either side. Thousands of times faster than
    polyline_dist for a long path and many points (a vehicle's route across a site)."""
    points = np.asarray(points, float)[..., :2]
    path = np.asarray(path, float)[:, :2]
    n = len(points)
    if n == 0 or len(path) < 2:
        return np.full(n, far), np.full(n, -1.0)
    step = max(reach / 2, 1e-3)
    V = resample(path, step) if max_gap(path) > step else path
    cum = arclength(V)
    cell = max(reach, 1e-3)
    vk = np.floor(V / cell).astype(np.int64)
    vkey = vk[:, 0] * 1_000_003 + vk[:, 1]
    order = np.argsort(vkey, kind="stable")
    skeys = vkey[order]
    pk = np.floor(points / cell).astype(np.int64)
    best = np.full(n, np.inf)
    nearest = np.full(n, -1)
    most = int(np.max(np.unique(skeys, return_counts=True)[1]))
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            key = (pk[:, 0] + dx) * 1_000_003 + (pk[:, 1] + dy)
            lo = np.searchsorted(skeys, key, "left")
            hi = np.searchsorted(skeys, key, "right")
            for j in range(most):
                idx = lo + j
                ok = idx < hi
                if not ok.any():
                    break
                v = order[np.minimum(idx, len(order) - 1)]
                d2 = (points[:, 0] - V[v, 0]) ** 2 + (points[:, 1] - V[v, 1]) ** 2
                better = ok & (d2 < best)
                best = np.where(better, d2, best)
                nearest = np.where(better, v, nearest)
    found = nearest >= 0
    dist = np.full(n, far)
    along = np.full(n, -1.0)
    side = np.ones(n)
    k = nearest[found]
    P = points[found]
    out_d = np.full(len(k), np.inf)
    out_s = np.zeros(len(k))
    out_side = np.ones(len(k))
    for seg in (np.maximum(k - 1, 0), np.minimum(k, len(V) - 2)):
        a, b = V[seg], V[seg + 1]
        ab = b - a
        L2 = np.maximum((ab**2).sum(1), 1e-12)
        rel = P - a
        t = np.clip((rel * ab).sum(1) / L2, 0, 1)
        dx = rel[:, 0] - t * ab[:, 0]
        dy = rel[:, 1] - t * ab[:, 1]
        d = np.sqrt(dx * dx + dy * dy)
        better = d < out_d
        out_d = np.where(better, d, out_d)
        out_s = np.where(better, cum[seg] + t * np.sqrt(L2), out_s)
        if signed:
            cross = ab[:, 0] * rel[:, 1] - ab[:, 1] * rel[:, 0]
            out_side = np.where(better, np.where(cross >= 0, 1.0, -1.0), out_side)
    dist[found], along[found], side[found] = out_d, out_s, out_side
    return (dist * side if signed else dist), along


def max_gap(path: np.ndarray) -> float:
    """The longest segment of a polyline."""
    return float(np.sqrt((np.diff(np.asarray(path, float)[:, :2], axis=0) ** 2).sum(1)).max()) if len(path) > 1 else 0.0


def segments_cross(a, b, c, d) -> bool:
    """Whether segments ab and cd cross (touching counts as not crossing)."""

    def side(p, q, r):
        return np.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))

    return side(a, b, c) != side(a, b, d) and side(c, d, a) != side(c, d, b)


def segs_dist(a, b, c, d) -> float:
    """Shortest distance between segments ab and cd (0 if they cross)."""
    if segments_cross(a, b, c, d):
        return 0.0
    return min(seg_dist(a, c, d), seg_dist(b, c, d), seg_dist(c, a, b), seg_dist(d, a, b))


def simplify(path: np.ndarray, tol: float) -> np.ndarray:
    """Douglas-Peucker: fewer points, none of the dropped ones further than `tol` from the result."""
    path = np.asarray(path, float)
    if len(path) < 3:
        return path
    keep = np.zeros(len(path), bool)
    keep[[0, -1]] = True
    stack = [(0, len(path) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        d = seg_dist_many(path[i + 1 : j, :2], path[i, :2], path[j, :2])
        k = int(np.argmax(d))
        if d[k] > tol:
            keep[i + 1 + k] = True
            stack += [(i, i + 1 + k), (i + 1 + k, j)]
    return path[keep]


def inside_polygon(points: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Whether each point is inside a closed polygon (even-odd rule)."""
    points = np.asarray(points, float)
    poly = np.asarray(poly, float)
    x, y = points[:, 0], points[:, 1]
    inside = np.zeros(len(points), bool)
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        crosses = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi)
        inside ^= crosses
        j = i
    return inside


def polygon_area(poly: np.ndarray) -> float:
    """Signed area (positive counter-clockwise)."""
    p = np.asarray(poly, float)
    return 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))


def contours(F: np.ndarray, level: float) -> list[np.ndarray]:
    """Iso-lines of a 2D array at `level` (marching squares), as closed loops of (x, y) in cell units
    (x = column). F is padded below the level all round, so every loop closes. From trenchgen."""
    F = np.pad(np.asarray(F, float), 1, constant_values=level - 1.0)
    ny, nx = F.shape
    b = F > level
    case = b[:-1, :-1] * 1 + b[:-1, 1:] * 2 + b[1:, 1:] * 4 + b[1:, :-1] * 8
    # cell edges 0 bottom, 1 right, 2 top, 3 left; the pairs each case joins (saddles kept apart)
    table = {1: ((3, 0),), 2: ((0, 1),), 3: ((3, 1),), 4: ((1, 2),), 5: ((3, 0), (1, 2)), 6: ((0, 2),),
             7: ((3, 2),), 8: ((2, 3),), 9: ((0, 2),), 10: ((0, 1), (2, 3)), 11: ((1, 2),), 12: ((1, 3),),
             13: ((0, 1),), 14: ((0, 3),)}  # fmt: skip

    def key(j, i, e):  # a lattice edge: horizontal (even) or vertical (odd) from (j, i)
        jj, ii, v = ((j, i, 0), (j, i + 1, 1), (j + 1, i, 0), (j, i, 1))[e]
        return (jj * nx + ii) * 2 + v

    nb: dict[int, list[int]] = {}
    for j, i in np.argwhere((case > 0) & (case < 15)):
        for e0, e1 in table[case[j, i]]:
            k0, k1 = key(j, i, e0), key(j, i, e1)
            nb.setdefault(k0, []).append(k1)
            nb.setdefault(k1, []).append(k0)

    def point(k):
        c, v = divmod(k, 2)
        j, i = divmod(c, nx)
        j1, i1 = (j + 1, i) if v else (j, i + 1)
        t = (level - F[j, i]) / (F[j1, i1] - F[j, i])
        return (i + t * (i1 - i) - 1, j + t * (j1 - j) - 1)

    loops, seen = [], set()
    for start in nb:
        if start in seen:
            continue
        loop, prev, cur = [start], None, start
        seen.add(start)
        while True:
            nxt = next((k for k in nb[cur] if k != prev), None)
            if nxt is None or nxt == start or nxt in seen:
                break
            loop.append(nxt)
            seen.add(nxt)
            prev, cur = cur, nxt
        if len(loop) > 3:
            loops.append(np.array([point(k) for k in loop]))
    return loops
