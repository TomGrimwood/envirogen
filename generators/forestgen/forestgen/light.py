"""Where the sun gets through the canopy: sunflecks on the floor, and shafts of light above them.

Each tree's crown is an ellipsoid of leaves (from its measured height, crown base and
spread), and light going through it is dimmed by how far it goes through leaves
(Beer's law, at a leaf density for the tree's habit and the season). A ray from
each point of the forest floor towards the sun gives how much sun reaches it.
A shaft goes where sun reaches the floor through a gap with shade round it, as
seen in haze under trees: a tube along the ray, as wide as the gap.

Plain numpy, like `layout`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .layout import Noise, Site, measured

#: How thickly leaves fill a crown (per metre of path through it), by habit and season.
LEAF_DENSITY = {
    "summer": {"broadleaf": 0.26, "conifer": 0.34, "shrub": 0.6},
    "autumn": {"broadleaf": 0.2, "conifer": 0.34, "shrub": 0.6},
    "winter": {"broadleaf": 0.05, "conifer": 0.34, "shrub": 0.6},
}
CELL = 0.5


@dataclass
class Shaft:
    x: float
    y: float
    z: float  # on the ground
    length: float  # along the sun, up to where it comes in through the crowns (m)
    radius: float
    brightness: float  # 0..1


def crowns(site: Site, season: str) -> np.ndarray:
    """[n, 7]: centre x, y, z, horizontal radius, vertical radius, leaf density, of every tree tall
    enough to shade the floor."""
    rows = []
    rng = np.random.default_rng(site.options.seed + 31)
    for t in site.trees:
        if t.height < 3.0:
            continue
        m = measured(t.kind)
        base = m.crown_base * t.scale
        top = t.height
        if top - base < 0.5:
            base = top * 0.4
        habit = t.kind.habit if t.kind.habit in ("conifer", "shrub") else "broadleaf"
        k = LEAF_DENSITY[season][habit] * rng.uniform(0.7, 1.3)
        rows.append((t.x + m.trunk_x * t.scale, t.y + m.trunk_y * t.scale, t.z + (base + top) / 2,
                     t.crown * 0.9, (top - base) / 2, k))
    return np.array(rows) if rows else np.zeros((0, 6))


def sunlight(points: np.ndarray, sun: np.ndarray, crown: np.ndarray, chunk: int = 4000) -> np.ndarray:
    """How much of the sun reaches each point ([n, 3]) through the crowns: 0 to 1."""
    s = sun / np.linalg.norm(sun)
    out = np.ones(len(points))
    if not len(crown):
        return out
    c, a, b, k = crown[:, :3], crown[:, 3], crown[:, 4], crown[:, 5]
    scale = np.stack([1 / a, 1 / a, 1 / b], -1)  # [m, 3]
    for i in range(0, len(points), chunk):
        p = points[i:i + chunk]
        # In each crown's unit-sphere space: ray o + t d.
        o = (p[:, None, :] - c[None]) * scale[None]  # [n, m, 3]
        d = s[None, :] * scale  # [m, 3]
        dd = np.sum(d * d, -1)[None]
        od = np.sum(o * d[None], -1)
        oo = np.sum(o * o, -1)
        disc = od * od - dd * (oo - 1)
        hit = disc > 0
        root = np.sqrt(np.where(hit, disc, 0))
        t0 = (-od - root) / dd
        t1 = (-od + root) / dd
        chord = np.where(hit, np.clip(t1, 0, None) - np.clip(t0, 0, None), 0.0)  # |s| = 1: metres
        out[i:i + chunk] = np.exp(-np.sum(chord * k[None], -1))
    return out


def shafts(site: Site, sun: np.ndarray, season: str, amount: float = 1.0) -> tuple[list[Shaft], np.ndarray]:
    """The shafts, and the sunlight on the floor on a `CELL` grid over the site ([ny, nx], rows by y)."""
    o = site.options
    if sun[2] <= 0.05 or amount <= 0:
        return [], np.zeros((0, 0))
    xs = np.arange(-o.width / 2, o.width / 2, CELL) + CELL / 2
    ys = np.arange(-o.depth / 2, o.depth / 2, CELL) + CELL / 2
    gx, gy = np.meshgrid(xs, ys)
    gz = site.height(gx, gy)
    into = site.inside(gx, gy)
    crown = crowns(site, season)
    sun = sun / np.linalg.norm(sun)
    # Rays start a little above the floor, under the shrubs' tops: the shafts are what is seen at eye height.
    pts = np.stack([gx, gy, gz + 1.5], -1).reshape(-1, 3)
    lit = sunlight(pts, sun, crown).reshape(gx.shape)
    # Shade round about: a box mean over ~4 m.
    r = int(2.0 / CELL)
    pad = np.pad(lit, r, mode="edge")
    sat = np.cumsum(np.cumsum(pad, 0), 1)
    sat = np.pad(sat, ((1, 0), (1, 0)))
    n = 2 * r + 1
    around = (sat[n:, n:] - sat[:-n, n:] - sat[n:, :-n] + sat[:-n, :-n]) / (n * n)
    # A gap: lit here, shaded round about, well inside the forest.
    score = lit * (1 - around) * (into > 4.0)
    noise = Noise(o.seed + 77)
    score *= 0.75 + 0.5 * noise.value(gx / 3.0, gy / 3.0)
    rng = np.random.default_rng(o.seed + 41)
    forest_area = float((into > 4.0).sum()) * CELL * CELL
    want = int(amount * forest_area / 70.0)
    order = np.argsort(score.ravel())[::-1]
    taken: list[Shaft] = []
    tops = crown[:, 2] + crown[:, 4] if len(crown) else np.array([20.0])
    canopy_top = float(np.percentile(tops, 80))
    for flat in order:
        if len(taken) >= want:
            break
        j, i = np.unravel_index(flat, lit.shape)
        if lit[j, i] < 0.35 or around[j, i] > 0.55:
            continue
        x, y = float(gx[j, i]), float(gy[j, i])
        if any((x - t.x) ** 2 + (y - t.y) ** 2 < 2.5 ** 2 for t in taken):
            continue
        # As wide as the patch of light it lands in.
        near = (np.abs(gx - x) < 2.0) & (np.abs(gy - y) < 2.0) & (lit > 0.5)
        width = np.sqrt(near.sum() * CELL * CELL / np.pi)
        radius = float(np.clip(0.55 * width, 0.18, 0.9) * rng.uniform(0.8, 1.15))
        z = float(gz[j, i])
        length = max(canopy_top - z, 6.0) / sun[2]
        taken.append(Shaft(x, y, z, float(length), radius, float(lit[j, i] * rng.uniform(0.6, 1.0))))
    return taken, lit


def planes(shafts: list[Shaft], sun: np.ndarray, count: int = 3):
    """One mesh of every shaft, as `count` planes crossed along the sun's direction: points, face
    counts, indices, st (u across -1..1, v along 0..1), and each point's shaft brightness."""
    s = sun / np.linalg.norm(sun)
    side = np.cross(s, [0.0, 0.0, 1.0])
    side /= max(np.linalg.norm(side), 1e-6)
    up = np.cross(side, s)
    pts, st, bright, idx = [], [], [], []
    across = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    along = np.array([0.0, 0.25, 0.6, 1.0])
    for sh in shafts:
        base = np.array([sh.x, sh.y, sh.z - 0.2])
        for k in range(count):
            a = np.pi * k / count
            w = np.cos(a) * side + np.sin(a) * up
            o = sum(len(p) for p in pts)
            for v in along:
                r = sh.radius * (1.25 - 0.4 * v)  # wider low down, where the edge of the light blurs
                pts.append(base + v * sh.length * s + np.outer(across * r, w))
                st.append(np.stack([across, np.full(len(across), v)], -1))
                bright.append(np.full(len(across), sh.brightness))
            n = len(across)
            for j in range(len(along) - 1):
                for q in range(n - 1):
                    idx += [o + j * n + q, o + j * n + q + 1, o + (j + 1) * n + q + 1, o + (j + 1) * n + q]
    if not pts:
        return None
    return np.vstack(pts), np.full(len(idx) // 4, 4), np.array(idx), np.vstack(st), np.concatenate(bright)


def clear_of(shafts: list[Shaft], sun: np.ndarray, eyes: list[np.ndarray], room: float = 3.0) -> list[Shaft]:
    """The shafts that pass no nearer than `room` metres to any of these points (the cameras)."""
    s = sun / np.linalg.norm(sun)
    kept = []
    for sh in shafts:
        a = np.array([sh.x, sh.y, sh.z])
        near = False
        for e in eyes:
            t = np.clip(np.dot(e - a, s), 0, sh.length)
            if np.linalg.norm(e - (a + t * s)) < room + sh.radius:
                near = True
                break
        if not near:
            kept.append(sh)
    return kept
