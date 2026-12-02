"""Shaping terrain on a `Heightfield`: corridors along a centre line (trenches, tracks, channels,
swales, bunds), mounds and pads, thermal erosion, and per-cell material layers.

A *corridor* is a cross-section swept along a polyline. The profile is a function of the signed
offset from the centre line (m, + to the left) and returns a height relative to the centre line's
level there. How it combines with the ground:

- "cut": only lowers the ground (trench, channel, drain);
- "fill": only raises it (bund, embankment);
- "set": replaces it within `reach` (road formation), blended back to the ground by `batter`.
- "add": adds the profile to the ground itself, keeping its cross-slope (a vehicle's tracks: the
  machine tilts with the ground, so crossing a slope leaves no bench); `level` is then an offset.

`level` is the centre line's height along it: a number, a function of distance along it, or
``None`` to follow the ground (smoothed).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .. import geom2d
from .grid import Heightfield
from .noise import smoothstep

Profile = Callable[..., np.ndarray]


def _call(profile: Profile, off: np.ndarray, s: np.ndarray) -> np.ndarray:
    """A profile of the offset alone, or of (offset, distance along) for one that changes along the
    path (a dozer track's grousers)."""
    import inspect

    try:
        takes = len(inspect.signature(profile).parameters)
    except (TypeError, ValueError):
        takes = 1
    return profile(off, s) if takes >= 2 else profile(off)


#: Offset written where a corridor did not reach (finite, so bilinear sampling stays finite).
FAR = 1e6


# --------------------------------------------------------------------------- profiles


def trapezoid(half_floor: float, depth: float, batter: float = 1.0) -> Profile:
    """A flat-floored cut `depth` deep, sides rising `batter` m across per m up (1: 45 degrees; 0.1:
    a near-vertical trench wall)."""

    def f(off):
        a = np.abs(off)
        return -depth + np.maximum(a - half_floor, 0) / max(batter, 1e-6)

    return f


def vee(depth: float, half_width: float, rounding: float = 0.7) -> Profile:
    """A V-ditch or swale with a rounded bottom: `depth` at the centre, ground level at half_width."""

    def f(off):
        t = np.clip(np.abs(off) / half_width, 0, 1)
        return -depth * (1 - t**rounding) if rounding != 1 else -depth * (1 - t)

    return f


def dish(depth: float, half_width: float) -> Profile:
    """A smooth dip (cosine), for swales and stream beds."""

    def f(off):
        t = np.clip(np.abs(off) / half_width, 0, 1)
        return -depth * 0.5 * (1 + np.cos(np.pi * t))

    return f


def road(half: float, *, crown: float = 0.03, drain: float = 0.0, drain_depth: float = 0.0) -> Profile:
    """A carriageway: crowned (falling `crown` per m from the centre), with optional side drains
    `drain` wide and `drain_depth` deep (forestgen's farm track)."""

    def f(off):
        a = np.abs(off)
        edge = -crown * half
        z = np.where(a <= half, -crown * a, edge)
        if drain > 0:
            z = np.where((a > half) & (a < half + drain), edge - drain_depth * np.sin(np.pi * (a - half) / drain), z)
        return z

    return f


def bund(height: float, half_top: float, batter: float = 1.5) -> Profile:
    """A raised bank: flat top `half_top` either side, sides `batter` m across per m down."""

    def f(off):
        a = np.abs(off)
        return height - np.maximum(a - half_top, 0) / max(batter, 1e-6)

    return f


# --------------------------------------------------------------------------- corridors


def _level_along(hf: Heightfield, path: np.ndarray, level, smooth: float) -> Callable[[np.ndarray], np.ndarray]:
    if callable(level):
        return level
    if level is not None:
        return lambda s: np.full(np.shape(s), float(level))
    p = geom2d.resample(path[:, :2], max(hf.cell, 0.25))
    s = geom2d.arclength(p)
    z = hf.sample(p)
    if smooth > 0 and len(z) > 3:
        r = max(int(smooth / (s[1] - s[0] + 1e-9)), 1)
        k = np.ones(2 * r + 1) / (2 * r + 1)
        z = np.convolve(np.pad(z, r, mode="edge"), k, "valid")
    return lambda q: np.interp(q, s, z)


def corridor(
    hf: Heightfield,
    path: np.ndarray,
    profile: Profile,
    *,
    reach: float,
    mode: str = "cut",
    level=None,
    smooth: float = 4.0,
    batter: float = 2.0,
    ends: str = "taper",
    taper: float | tuple[float, float] = 1.0,
) -> tuple[np.ndarray, dict]:
    """The ground with a profile swept along `path` ([n, 2] or [n, 3]; a 3D path's z is its level).
    `profile(offset)` or `profile(offset, along)`: height relative to the level, per cell.

    reach: how far either side the profile applies (m). `mode` "cut", "fill", "add" or "set";
    batter (mode "set"): m across per m of height difference over which the formation meets
    the ground beyond `reach`. ends "taper" eases the profile in over `taper` m at each end;
    "square" stops it dead; "open" runs past the ends; `level`, `smooth`: as `corridor_cells`.
    Returns the new heights and fields over the grid: ``offset`` (signed), ``along`` (m along the
    path) and ``weight`` (0..1, how much the corridor shaped each cell) for painting materials, and
    ``cells`` (rows, columns): the only cells where any of them is not as far from the path."""
    c = corridor_cells(hf, path, profile, reach=reach, mode=mode, level=level, smooth=smooth, batter=batter,
                       ends=ends, taper=taper)  # fmt: skip
    jj, ii = c["cells"]
    out = hf.z.copy()
    out[jj, ii] = c["z"]
    fields = {k: hf.like(v) for k, v in (("offset", FAR), ("along", -1.0), ("weight", 0.0))}
    for k in fields:
        fields[k][jj, ii] = c[k]
    fields["cells"] = (jj, ii)
    return out, fields


def corridor_cells(
    hf: Heightfield,
    path: np.ndarray,
    profile: Profile,
    *,
    reach: float,
    mode: str = "cut",
    level=None,
    smooth: float = 4.0,
    batter: float = 2.0,
    ends: str = "taper",
    taper: float | tuple[float, float] = 1.0,
) -> dict:
    """`corridor` for the cells near the path alone, without whole-grid arrays (for a caller that
    sweeps many: it writes them into its own). Returns ``cells`` (rows, columns) and, for those
    cells, ``z`` (the new heights), ``offset``, ``along`` and ``weight``. `level`: the formation's
    height along the path (a number, a function of m along it, or None: the ground's along it,
    smoothed over `smooth` m)."""
    path = np.asarray(path, float)
    if path.shape[1] == 3 and level is None:
        s3 = geom2d.arclength(path[:, :2])
        z3 = path[:, 2]
        level = lambda s: np.interp(s, s3, z3)  # noqa: E731
    lvl = _level_along(hf, path, level, smooth)
    total = geom2d.length(path[:, :2])
    pad = reach + (batter * 5 if mode == "set" else 0)
    lo, hi = path[:, :2].min(0) - pad, path[:, :2].max(0) + pad
    js = slice(
        *np.clip(
            np.r_[np.floor((lo[1] - hf.lo[1]) / hf.cell), np.ceil((hi[1] - hf.lo[1]) / hf.cell) + 1], 0, hf.ny
        ).astype(int)
    )
    is_ = slice(
        *np.clip(
            np.r_[np.floor((lo[0] - hf.lo[0]) / hf.cell), np.ceil((hi[0] - hf.lo[0]) / hf.cell) + 1], 0, hf.nx
        ).astype(int)
    )
    shape = (js.stop - js.start, is_.stop - is_.start)
    if shape[0] <= 0 or shape[1] <= 0:  # the path and its reach are off the grid: nothing to shape
        none = np.zeros(0, int)
        return {
            "cells": (none, none),
            "z": np.zeros(0),
            "offset": np.zeros(0),
            "along": np.zeros(0),
            "weight": np.zeros(0),
        }
    # Only cells near the path need anything: marked on a coarse grid (cells about pad/2 across) where
    # the path passes, grown by a coarse cell or two, then everything is worked out for those alone.
    f = max(1, int(pad / hf.cell / 2))
    q = geom2d.resample(path[:, :2], hf.cell * f / 2)
    cj = np.clip((np.round((q[:, 1] - hf.lo[1]) / hf.cell).astype(int) - js.start) // f, 0, (shape[0] - 1) // f)
    ci = np.clip((np.round((q[:, 0] - hf.lo[0]) / hf.cell).astype(int) - is_.start) // f, 0, (shape[1] - 1) // f)
    coarse = np.zeros(((shape[0] - 1) // f + 1, (shape[1] - 1) // f + 1), bool)
    coarse[cj, ci] = True
    for _ in range(2 if f > 1 else int(np.ceil(pad / hf.cell)) + 1):
        grown = coarse.copy()
        grown[1:] |= coarse[:-1]
        grown[:-1] |= coarse[1:]
        grown[:, 1:] |= coarse[:, :-1]
        grown[:, :-1] |= coarse[:, 1:]
        coarse = grown
    band = np.repeat(np.repeat(coarse, f, 0), f, 1)[: shape[0], : shape[1]]
    jj, ii = np.nonzero(band)
    jj, ii = jj + js.start, ii + is_.start
    X, Y = hf.lo[0] + ii * hf.cell, hf.lo[1] + jj * hf.cell
    g = hf.z[jj, ii]
    off, s = (geom2d.polyline_dist_near(np.c_[X, Y], path[:, :2], pad + hf.cell, signed=True, far=FAR)
              if len(jj) else (np.zeros(0), np.zeros(0)))  # fmt: skip
    # Past an end, offset is measured to the end point: square ends cut off there.
    if ends == "taper":
        t0, t1 = taper if isinstance(taper, tuple | list) else (taper, taper)  # (start, end) metres
        w_end = np.minimum(smoothstep(0, max(t0, 1e-6), s), smoothstep(total, total - max(t1, 1e-6), s))
    elif ends == "square":
        w_end = ((s > 1e-6) & (s < total - 1e-6)).astype(float)
    else:
        w_end = np.ones_like(s)
    base = lvl(s)
    prof = base + _call(profile, off, s)
    inside = np.abs(off) <= reach
    if mode == "cut":
        target = np.where(inside, np.minimum(g, prof), g)
    elif mode == "fill":
        target = np.where(inside, np.maximum(g, prof), g)
    elif mode == "add":  # relative to the ground itself: keeps its cross-slope (a machine tilts with it)
        target = np.where(inside, g + base + _call(profile, off, s), g)
    elif mode == "set":
        edge = base + _call(profile, np.sign(off) * reach, s)
        run = np.maximum(batter * np.abs(g - edge), 1e-3)
        t = np.clip((np.abs(off) - reach) / run, 0, 1)
        target = np.where(inside, prof, edge + (g - edge) * t)
    else:
        raise ValueError(f"mode {mode!r}: cut, fill, set or add")
    new = g + (target - g) * w_end
    changed = np.abs(new - g) > 1e-6
    weight = np.where(changed | inside, w_end * np.where(inside, 1.0, changed), 0.0)
    return {"cells": (jj, ii), "z": new, "offset": off, "along": s, "weight": weight}


# --------------------------------------------------------------------------- spots


def mound(
    hf: Heightfield, centre, *, height: float, top: float, foot: float, mode: str = "add"
) -> tuple[np.ndarray, np.ndarray]:
    """A round rise: full `height` within `top` of the centre, easing to nothing at `foot`
    (forestgen's knoll, a stockpile). mode "add" adds it to the ground, "max" raises the ground to at
    least the mound above the centre's ground (a stockpile on a slope). Returns the new heights and
    its footprint (0..1, how much it shaped each cell), as `corridor` does: paint and measure from
    the footprint, not from height differences, which later steps (erosion) change."""
    c = np.asarray(centre, float)
    d = np.hypot(hf.X - c[0], hf.Y - c[1])
    shape = height * smoothstep(foot, top, d)
    if mode == "add":
        z = hf.z + shape
    else:  # only under the mound: elsewhere a low cell (a ditch) must not be raised to its base
        z = np.where(shape > 0, np.maximum(hf.z, hf.sample(c[None])[0] + shape), hf.z)
    return z, np.clip(np.abs(z - hf.z) / max(height, 1e-9), 0, 1)


def pad(
    hf: Heightfield, polygon: np.ndarray, *, level: float | None = None, blend: float = 2.0
) -> tuple[np.ndarray, np.ndarray]:
    """A level pad (yard, building platform) over a polygon, at `level` (default the ground's mean
    inside it), blended to the ground over `blend` m outside. Returns the heights and its footprint."""
    poly = np.asarray(polygon, float)
    P = hf.P
    inside = geom2d.inside_polygon(P, poly).reshape(hf.shape)
    if level is None:
        level = float(hf.z[inside].mean()) if inside.any() else float(hf.sample(poly.mean(0)[None])[0])
    d = np.full(len(P), np.inf)
    closed = np.vstack([poly, poly[:1]])
    for k in range(len(poly)):
        d = np.minimum(d, geom2d.seg_dist_many(P, closed[k], closed[k + 1]))
    d = np.where(inside.ravel(), 0.0, d).reshape(hf.shape)
    w = smoothstep(blend, 0.0, d)
    return hf.z + (level - hf.z) * w, w


def flatten_towards(hf: Heightfield, weight: np.ndarray, level: float | np.ndarray) -> np.ndarray:
    """The ground eased towards `level` by `weight` (0..1 per cell)."""
    return hf.z + (np.asarray(level, float) - hf.z) * np.clip(weight, 0, 1)


def thermal_erode(
    z: np.ndarray, cell: float, *, talus_deg: float | np.ndarray = 40.0, rate: float | np.ndarray = 0.25,
    iters: int = 30, mask: np.ndarray | None = None,
) -> np.ndarray:  # fmt: skip
    """Soil steeper than `talus_deg` slides to lower neighbours (4-way), `rate` of the excess each
    pass. `mask` limits it to some cells (trenchgen worked only near the trench lips). talus and
    rate may be per-cell arrays (steeper lips, softer corners)."""
    z = np.asarray(z, float).copy()
    ny, nx = z.shape
    live = np.ones(z.shape, bool) if mask is None else np.asarray(mask, bool)
    talus = cell * np.tan(np.radians(np.broadcast_to(talus_deg, z.shape)))
    rate = np.broadcast_to(np.asarray(rate, float), z.shape)
    for _ in range(iters):
        out = np.zeros_like(z)
        inflow = np.zeros_like(z)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb = np.full_like(z, np.inf)
            ys = slice(max(dy, 0), ny + min(dy, 0))
            yd = slice(max(-dy, 0), ny + min(-dy, 0))
            xs = slice(max(dx, 0), nx + min(dx, 0))
            xd = slice(max(-dx, 0), nx + min(-dx, 0))
            nb[yd, xd] = z[ys, xs]  # each cell's neighbour at (+dy, +dx); inf off the grid
            drop = np.where(live & np.isfinite(nb), np.clip(z - nb - talus, 0, None) * rate / 8, 0.0)
            out += drop
            moved = np.zeros_like(z)
            moved[ys, xs] = drop[yd, xd]
            inflow += moved
        z = z - out + inflow
    return z


# --------------------------------------------------------------------------- layers


def dominant(weights: dict[str, np.ndarray], *, default: str | None = None) -> tuple[np.ndarray, list[str]]:
    """Which layer is strongest at each cell or point: (index into names, names). Where every weight
    is ~0 the `default` (first name if None) wins. For GeomSubsets per material (what lidar reads)
    from painted weights (trenchgen's layer weights, forestgen's site map)."""
    names = list(weights)
    W = np.stack([np.asarray(weights[n], float) for n in names], -1)
    idx = np.argmax(W, -1)
    d = names.index(default) if default is not None else 0
    idx = np.where(W.max(-1) <= 1e-9, d, idx)
    return idx.astype(np.int32), names


def faces_from_grid(hf: Heightfield, cell_values: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """A per-cell value (e.g. dominant layer) looked up at mesh face centres ([f, 2+])."""
    j, i = hf.index(np.asarray(centres)[:, :2])
    return np.asarray(cell_values).reshape(hf.shape)[j, i]


def paint(mesh, grid, weights: dict[str, np.ndarray], *, default: str | None = None):
    """Group a ground mesh's faces by the strongest of `weights` (fields over `grid`) under each face:
    sets mesh.groups and mesh.group_names, ready for write_mesh(materials={name: material}).
    Returns the per-cell layer index (for scattering by layer)."""
    layer, names = dominant(weights, default=default)
    mesh.groups = faces_from_grid(grid, layer, mesh.face_centres())
    mesh.group_names = names
    return layer
