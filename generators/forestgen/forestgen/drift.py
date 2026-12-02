"""Snow drifted by the wind, for the winter forest: what fell, moved by a wind from mostly one direction
until it lies as wind leaves it: scoured thin off exposed ground and crests, drifted deep in the lee of
whatever stands up (the hut, the ore shed, the chapel, the ruin's walls, the stockpiles, the adit's
hill, trees and the forest's edge) in tails stretching downwind, banked against their windward feet;
and slid off roofs into ridges along their eaves.

    depth = drift.simulate(site, gx, gy, fallen, wind_from_deg)   # metres of snow on a grid

A saltation model, simple and self-limiting: snow is carried downwind in steps, picked up where the
surface is exposed (no shelter upwind), dropped where it is sheltered (Winstral's Sx: the steepest
rise upwind, within 40 m) or where a rise just downwind stops it; the shelter worked out again from
the snow's own surface as it builds, so a drift fills its hollow and then stops growing. Three winds
round the prevailing one and 7.5 and 15 degrees either side of it (it veers about) widen the drifts.
On a 0.5 m grid, then brought back to the map's.
"""

from __future__ import annotations

import math

import numpy as np
from envirogen.field import Grid
from envirogen.field.noise import box_blur

from . import features, sitework

#: The simulation's grid (m); how far upwind shelter is looked for (m), in steps of (m).
CELL, REACH, LOOK_STEP = 0.5, 40.0, 1.0
#: Snow carried this far (m) each step, this many steps; shelter worked out again every so many.
CARRY, STEPS, RETHINK = 1.5, 60, 10


def _obstacles(site, X, Y) -> tuple[np.ndarray, np.ndarray]:
    """What stands up out of the ground, as heights over it on the grid: (solid: buildings, ruin walls,
    stockpiles; porous: trees' crowns, the shed's open roof, as a share of their height). Wind and snow
    go through the porous, a little sheltered behind them; only the solid stop it at their foot."""
    porous = np.zeros(X.shape)
    ob = np.zeros(X.shape)
    P = np.c_[X.ravel(), Y.ravel()]
    for t in site.trees:  # a tree's crown, porous: a cone of a third its height over its crown's reach
        r = max(t.crown, 0.5)
        i0, i1 = np.searchsorted(X[0], [t.x - r, t.x + r])
        j0, j1 = np.searchsorted(Y[:, 0], [t.y - r, t.y + r])
        if i1 <= i0 or j1 <= j0:
            continue
        d = np.hypot(X[j0:j1, i0:i1] - t.x, Y[j0:j1, i0:i1] - t.y)
        porous[j0:j1, i0:i1] = np.maximum(porous[j0:j1, i0:i1], 0.25 * t.height * np.clip(1 - d / r, 0, 1) ** 0.5)
    hut = getattr(site, "hut", None)
    if hut is not None:  # solid, to its ridge
        a, o = (P - hut.centre) @ hut.axes()[0], (P - hut.centre) @ hut.axes()[1]
        inside = (np.abs(a) < sitework.HUT_W / 2 + 0.1) & (np.abs(o) < sitework.HUT_D / 2 + 0.1)
        roof = sitework.HUT_FLOOR + sitework.HUT_WALL + (sitework.HUT_D / 2 - np.abs(o)) * math.tan(math.radians(sitework.HUT_PITCH))
        ob = np.maximum(ob, np.where(inside, roof, 0).reshape(X.shape))
    sh = getattr(site, "shed", None)
    if sh is not None:  # open-sided: its roof stops some of the wind; its piles under it
        a, c = sh.frame_of(P[:, 0], P[:, 1])
        inside = (np.abs(a) < sitework.SHED_L / 2) & (np.abs(c) < sitework.SHED_D / 2)
        porous = np.maximum(porous, np.where(inside, 0.4 * sitework.Shed.roof_z(c), 0).reshape(X.shape))
    ch = getattr(site, "church", None)
    if ch is not None:  # under its roofs, solid to the eaves
        under = ch.bare(P, 0.0).reshape(X.shape)
        ob = np.maximum(ob, np.where(under, ch.EAVE + 1.0, 0))
    if site.ruin is not None:  # its walls, about 2 m
        for wa, wb, wr in features.ruin_barriers(site.ruin):
            d = _seg_dist(P, np.asarray(wa), np.asarray(wb)).reshape(X.shape)
            ob = np.maximum(ob, np.where(d < wr + 0.1, 2.0, 0))
    sp = site.stockpile
    if sp is not None:
        g = Grid(np.asarray(sp.origin, float), sp.cell, sp.heights.shape)
        inb = (X >= g.lo[0]) & (X <= g.hi[0]) & (Y >= g.lo[1]) & (Y <= g.hi[1])
        ob = np.maximum(ob, np.where(inb, g.at(sp.heights, X, Y), 0))
    return ob, porous


def _seg_dist(P, a, b):
    ab = b - a
    t = np.clip(((P - a) @ ab) / max(float(ab @ ab), 1e-12), 0, 1)
    return np.linalg.norm(P - (a + t[:, None] * ab), axis=1)


def _shelter(g: Grid, surf: np.ndarray, X, Y, wind: np.ndarray) -> np.ndarray:
    """Winstral's Sx (degrees): the steepest rise to anything upwind within REACH; > 0 sheltered, < 0 exposed."""
    best = np.full(surf.shape, -90.0)
    for d in np.arange(LOOK_STEP, REACH + 1e-6, LOOK_STEP):
        up = g.at(surf, X - wind[0] * d, Y - wind[1] * d)
        best = np.maximum(best, np.degrees(np.arctan2(up - surf, d)))
    return best


def _front(g: Grid, surf, X, Y, wind) -> np.ndarray:
    """How steeply the surface rises just downwind (0..3 m): snow stops at the foot of a wall or a bank."""
    best = np.zeros(surf.shape)
    for d in (0.5, 1.0, 1.5, 2.5):
        best = np.maximum(best, (g.at(surf, X + wind[0] * d, Y + wind[1] * d) - surf) / d)
    return best


def simulate(site, gx, gy, fallen: np.ndarray, wind_from_deg: float) -> np.ndarray:
    """The snow `fallen` (m, on the map's grid gx, gy) as the wind from `wind_from_deg` (where it blows
    from, degrees from north, clockwise; x east, y north) leaves it. The total stays about the same: what
    is scoured from one place lies in another (some carried off the site's edge)."""
    x0, y0 = float(gx[0, 0]), float(gy[0, 0])
    fine = Grid(np.array([x0, y0]), float(gx[0, 1] - gx[0, 0]), gx.shape)
    nx = int((gx[0, -1] - x0) / CELL) + 1
    ny = int((gy[-1, 0] - y0) / CELL) + 1
    g = Grid(np.array([x0, y0]), CELL, (ny, nx))
    X, Y = g.X, g.Y
    ground = site.height(X, Y)
    solid, porous = _obstacles(site, X, Y)
    stand = ground + solid
    on = (X > g.lo[0] + CARRY) & (X < g.hi[0] - CARRY) & (Y > g.lo[1] + CARRY) & (Y < g.hi[1] - CARRY)
    depth = fine.at(fallen, X, Y)
    to = math.radians(wind_from_deg + 180.0)  # where it blows to
    winds = [(w, to + math.radians(da)) for w, da in ((0.3, 0.0), (0.2, -7.5), (0.2, 7.5), (0.15, -15.0), (0.15, 15.0))]
    flux = np.zeros(depth.shape)
    for step in range(STEPS):
        if step % RETHINK == 0:  # the shelter, from the snow's surface as it now lies
            surf = stand + depth
            sx = sum(w * _shelter(g, surf + porous, X, Y, np.array([math.sin(a), math.cos(a)])) for w, a in winds)
            front = sum(w * _front(g, surf, X, Y, np.array([math.sin(a), math.cos(a)])) for w, a in winds)
            sx = box_blur(sx, 1, passes=2)  # no hard edge where one wind's shelter ends
            exposed = np.clip((-sx - 1.0) / 6.0, 0, 1)
            sheltered = np.clip((sx - 1.0) / 10.0, 0, 1)
            pick = 0.012 + 0.05 * exposed  # of what lies, each step: open ground gives a little, crests a lot
            drop = 0.03 + 0.35 * sheltered + 0.5 * np.clip((front - 0.5) / 0.8, 0, 1)
            pick = pick * (1 - sheltered)
        # carried downwind one step (from upwind: sampled where it came from), picked up and dropped
        wx, wy = math.sin(to), math.cos(to)
        flux = g.at(flux, X - wx * CARRY, Y - wy * CARRY) * on  # none blows in from beyond the map
        up = depth * pick
        down = flux * drop
        depth = depth - up + down
        flux = flux + up - down
    depth = np.clip(depth, 0, None)  # what is still blowing when it stops is lost (off downwind)
    # Back on the map's grid: the fallen snow scaled by how drifting changed it there, so its own small
    # variations (wells round trunks, less under conifers) stay.
    ratio = (depth + 0.02) / (fine.at(fallen, X, Y) + 0.02)
    return fallen * g.at(ratio, gx, gy)


def eaves(site, gx, gy) -> np.ndarray:
    """Snow slid off roofs: a ridge along each eave's drip line (the hut's two, the shed's long sides),
    and all round under the chapel's roofs; deepest a little out from the wall."""
    add = np.zeros(gx.shape)
    P = np.c_[gx.ravel(), gy.ravel()]
    hut = getattr(site, "hut", None)
    if hut is not None:
        al, fo = hut.axes()
        a, o = (P - hut.centre) @ al, (P - hut.centre) @ fo
        line = sitework.HUT_D / 2 + sitework.HUT_EAVES
        along = np.clip(1 - np.maximum(np.abs(a) - sitework.HUT_W / 2 - 0.1, 0) / 0.6, 0, 1)
        add += (0.45 * np.exp(-((np.abs(o) - line) / 0.45) ** 2) * along).reshape(gx.shape)
    sh = getattr(site, "shed", None)
    if sh is not None:
        a, c = sh.frame_of(P[:, 0], P[:, 1])
        along = np.clip(1 - np.maximum(np.abs(a) - sitework.SHED_L / 2, 0) / 1.0, 0, 1)
        add += (0.7 * np.exp(-((np.abs(c) - sitework.SHED_D / 2 - 1.3) / 0.7) ** 2) * along).reshape(gx.shape)
    ch = getattr(site, "church", None)
    if ch is not None:
        under = ch.bare(P, 0.0)
        near = ch.bare(P, 0.9) & ~under
        add += (0.35 * near).reshape(gx.shape)
    return add
