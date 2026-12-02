"""Cables and ropes settled under gravity: position-based dynamics in numpy.

    lines = rope.settle(cables, boxes=[{"centre": (0, 0, 0.4), "size": (1, 0.6, 0.8), "yaw": 0.3}])

Each cable is a chain of points (`points` [n, 3], `radius`, `pins`: indices held where they are).
Every step the points move on under gravity, then, a few times over: each link is pulled back to
its length (the cable does not stretch), each point and the next but one are eased apart (the
cable resists kinking), and points are pushed out of the floor, the boxes and each other (cables
lie on things, and on one another in a tangle). Points touching something lose most of their
sliding (friction), so cables stay where they fall.

Start a cable longer than the line between its ends (`labkit.drape`, `labkit.heap`) and it hangs
where it can and lies where it reaches, as one does. numpy only, deterministic.
"""

from __future__ import annotations

import numpy as np

GRAVITY = np.array([0.0, 0.0, -9.81])


def settle(
    cables: list[dict], *, boxes=(), floor: float = 0.0, seconds: float = 3.0, dt: float = 1 / 120,
    iterations: int = 12, bend: float = 0.25, friction: float = 0.85, damping: float = 0.985, collide: bool = True,
) -> list[np.ndarray]:  # fmt: skip
    """`cables` let fall for `seconds` onto `floor` and `boxes` ({centre, size, yaw}: upright boxes,
    yaw in radians), colliding with one another if `collide`. Returns each one's settled points."""
    pts, prev, w, radius, owner = [], [], [], [], []
    links, bends = [], []
    start = 0
    for k, c in enumerate(cables):
        p = np.asarray(c["points"], float)
        n = len(p)
        pts.append(p)
        m = np.ones(n)
        for i in c.get("pins", []):
            m[i % n] = 0.0
        w.append(m)
        radius.append(np.full(n, float(c["radius"])))
        owner.append(np.full(n, k))
        idx = np.arange(start, start + n)
        links.append(np.c_[idx[:-1], idx[1:]])
        bends.append(np.c_[idx[:-2], idx[2:]])
        start += n
    x = np.concatenate(pts)
    w = np.concatenate(w)
    r = np.concatenate(radius)
    owner = np.concatenate(owner)
    order = np.arange(len(x))  # a point's place along all the chains, to tell neighbours on one cable
    links, bends = np.concatenate(links), np.concatenate(bends)
    rest = np.linalg.norm(x[links[:, 1]] - x[links[:, 0]], axis=1)
    mid = bends[:, 0] + 1  # each bend pair rests at its two links' length, a little bent
    bend_rest = (
        np.linalg.norm(x[mid] - x[bends[:, 0]], axis=1) + np.linalg.norm(x[bends[:, 1]] - x[mid], axis=1)
    ) * 0.97
    # links (and bend pairs) in sets that share no point, so each set is solved at once
    link_sets = [np.flatnonzero((links[:, 0] - _starts(links)) % 2 == s) for s in (0, 1)]
    bend_sets = [np.flatnonzero(((bends[:, 0] - _starts(bends)) // 2) % 2 == s) for s in (0, 1)]
    boxes = [_box(b) for b in boxes]
    for centre, half, R in boxes:  # a cable starting through something starts draped over it
        local = (x - centre) @ R
        inside = np.all(np.abs(local) < half + r[:, None], axis=1) & (w > 0)
        local[inside, 2] = half[2] + r[inside] + 0.002
        x[inside] = (local @ R.T + centre)[inside]
    prev = x.copy()
    free = w > 0
    tether_point, tether_pin, tether_length = _tethers(cables, rest)
    for _ in range(int(seconds / dt)):
        v = (x - prev) * damping
        prev = x.copy()
        x[free] += v[free] + GRAVITY * dt * dt
        for _ in range(iterations):
            for s in link_sets:
                _distance(x, w, links[s], rest[s], 1.0)
            for s in bend_sets:
                _distance(x, w, bends[s], bend_rest[s], bend, only_shorter=True)
            _tether(x, tether_point, tether_pin, tether_length)
            touching = _surfaces(x, r, w, floor, boxes)
        if collide:
            _apart(x, w, r, owner, order)
        moved = touching & free  # friction: what touches keeps little of its sliding
        prev[moved] = x[moved] - (x[moved] - prev[moved]) * (1 - friction)
    out, k = [], 0
    for c in cables:
        n = len(c["points"])
        out.append(x[k : k + n].copy())
        k += n
    return out


def _tethers(cables: list[dict], rest: np.ndarray):
    """For each free point of a pinned cable: its nearest pin along the cable, and how far that is
    along it (the most it may be from the pin in a straight line: a hanging length cannot stretch)."""
    points, pins, lengths = [], [], []
    start = link = 0
    for c in cables:
        n = len(c["points"])
        along = np.r_[0.0, np.cumsum(rest[link : link + n - 1])]
        pinned = sorted({i % n for i in c.get("pins", [])})
        if pinned:
            idx = np.arange(n)
            dist = np.abs(along[:, None] - along[pinned][None, :])
            nearest = np.argmin(dist, axis=1)
            free = ~np.isin(idx, pinned)
            points.append(start + idx[free])
            pins.append(start + np.asarray(pinned)[nearest[free]])
            lengths.append(dist[idx[free], nearest[free]])
        start += n
        link += n - 1
    if not points:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    return np.concatenate(points), np.concatenate(pins), np.concatenate(lengths)


def _tether(x, point, pin, length) -> None:
    if not len(point):
        return
    d = x[point] - x[pin]
    now = np.linalg.norm(d, axis=1)
    over = now > length
    x[point[over]] = x[pin[over]] + d[over] * (length[over] / now[over])[:, None]


def _starts(pairs: np.ndarray) -> np.ndarray:
    """For each pair, the index its chain starts at (pairs of one chain run on without a gap)."""
    first = np.r_[True, pairs[1:, 0] != pairs[:-1, 0] + 1]
    return np.maximum.accumulate(np.where(first, pairs[:, 0], 0))


def _distance(x, w, pairs, length, stiffness: float, only_shorter: bool = False) -> None:
    a, b = pairs[:, 0], pairs[:, 1]
    d = x[b] - x[a]
    now = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
    err = now - length
    if only_shorter:
        err = np.minimum(err, 0.0)  # only push apart: a cable resists kinking, not straightening
    total = w[a] + w[b]
    k = np.where(total > 0, stiffness * err / now / np.maximum(total, 1e-9), 0.0)[:, None] * d
    x[a] += k * w[a][:, None]
    x[b] -= k * w[b][:, None]


def _box(b: dict):
    yaw = float(b.get("yaw", 0.0))
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    return np.asarray(b["centre"], float), np.asarray(b["size"], float) / 2, R


def _surfaces(x, r, w, floor, boxes) -> np.ndarray:
    """Push points out of the floor and the boxes (out of the nearest face); which touch one."""
    touching = x[:, 2] <= floor + r + 1e-4
    x[:, 2] = np.where(w > 0, np.maximum(x[:, 2], floor + r), x[:, 2])
    for centre, half, R in boxes:
        local = (x - centre) @ R
        reach = half + r[:, None]
        inside = np.all(np.abs(local) < reach, axis=1) & (w > 0)
        if not inside.any():
            near = np.all(np.abs(local) < reach + 1e-3, axis=1)
            touching |= near
            continue
        li = local[inside]
        depth = reach[inside] - np.abs(li)
        depth[:, 2] = reach[inside][:, 2] - li[:, 2]  # out through the top or a side, never the bottom
        axis = np.argmin(depth, axis=1)
        rows = np.arange(len(li))
        sign = np.where(axis == 2, 1.0, np.sign(li[rows, axis] + 1e-12))
        li[rows, axis] = sign * reach[inside][rows, axis]
        local[inside] = li
        x[inside] = local[inside] @ R.T + centre
        touching |= np.all(np.abs(local) < reach + 1e-3, axis=1)
    return touching


def _apart(x, w, r, owner, order) -> None:
    """Push apart points of cables closer than their radii together (not a point and its own
    neighbours along one cable), found by a spatial hash: cells a cable's width across."""
    cell = 2.2 * float(r.max())
    key3 = np.floor(x / cell).astype(np.int64)
    key = _key(key3)
    sort = np.argsort(key)
    sorted_key = key[sort]
    pa, pb = [], []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                nk = _key(key3 + (dx, dy, dz))
                lo = np.searchsorted(sorted_key, nk, "left")
                hi = np.searchsorted(sorted_key, nk, "right")
                for j in range(4):  # up to four points a cell
                    has = lo + j < hi
                    i = np.flatnonzero(has)
                    other = sort[lo[i] + j]
                    keep = (other > i) & ((owner[other] != owner[i]) | (np.abs(order[other] - order[i]) > 3))
                    pa.append(i[keep])
                    pb.append(other[keep])
    a, b = np.concatenate(pa), np.concatenate(pb)
    if not len(a):
        return
    d = x[b] - x[a]
    dist = np.linalg.norm(d, axis=1)
    want = r[a] + r[b]
    close = (dist < want) & (dist > 1e-9)
    a, b, d, dist, want = a[close], b[close], d[close], dist[close], want[close]
    total = np.maximum(w[a] + w[b], 1e-9)
    push = ((want - dist) / dist / total)[:, None] * d * 0.5
    np.add.at(x, a, -push * w[a][:, None])
    np.add.at(x, b, push * w[b][:, None])


def _key(k3: np.ndarray) -> np.ndarray:
    k = k3 + (1 << 20)
    return (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]
