"""The site plan from a drawing (or a --path): trench runs, spoil, pipes and where everything on
site goes, over a plan grid of heights. Only numpy: Blender (make_trench.py) builds on it, and the
GUI runs it live for the debug sheet.

    rgba = layout.load_drawing("site.png")
    P = layout.site_plan(options.finish(args), rgba)      # plan.json's dict, P["heap"] the spoil heights
"""
from __future__ import annotations

import heapq
import json
import math
import random
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from envirogen import geom2d
from envirogen.field import Grid as EGrid
from envirogen.field import box_blur, fbm3, perlin3, smin, smoothstep

import options
import plan

ALL = options.PROPS
BULKING = 0.9                                                # spoil heap volume / dug volume
# height-field grid spacing (m) for a build, and the coarser one a --plan-only preview gets by with
GRID_RES, PLAN_RES = 0.05, 0.3

# the materials yard, YARD_OUT m off the trench: (ground layer, sign, angle of repose, m^3 per m^2 of
# trench floor in the drawing - bedding and surround sand, a gravel layer, topsoil to reinstate)
YARD_OUT = 10.0
YARD = (("bedding", "SAND", 33.0, 0.15), ("gravel", "GRAVEL", 38.0, 0.10), ("topsoil", "TOPSOIL", 30.0, 0.12))
# barrier tape on pigtail posts: m off the lip, m past the spoil's toe, post spacing (shortest, longest),
# how far (m) a span of tape may cut a corner of the line it follows
BARRIER_OUT, BARRIER_SPOIL, BARRIER_SPAN, BARRIER_CHORD = 1.0, 0.5, (2.4, 3.2), 0.2
BARRIER_OPEN, BARRIER_SNAPPED = 0.6, 0.07        # chance a loop is left open somewhere; a span of tape snapped
# the puddle at the pump: its area (m^2), its deepest (m over the lowest floor), how far (m) it may
# spread from the pump into the trench
PUDDLE_AREA, PUDDLE_DEEPEST, PUDDLE_REACH = (2.5, 5.0), 0.35, 8.0
MAX_DECK_SLOPE = 0.15                                          # rise over run, plates and walkway
# crossings: one per CROSS_EVERY m of open trench; a steel plate's length along the trench (m), and
# how many are dropped side by side over it (one picked per crossing); the most of each kind on a site
CROSS_EVERY, PLATE_L, PLATES = 9.0, 1.5, (1, 2, 2, 3)
CROSS_MOST = {"plates": 2, "walkway": 3}
# backfill (choose_fill): shortest stretch worth filling, most of a run filled, least left open (m);
# the mound left proud over it (m, low and high), the angle (deg) the fill face stands at into the open
# trench, and the share of the spoil beside it that went back in
FILL_MIN, FILL_MOST, FILL_OPEN = 2.5, 0.5, 5.0
FILL_MOUND, FILL_REPOSE, FILL_USED = (0.06, 0.14), 36.0, 0.85
# offset pegs every PEG_EVERY m of chainage; stakeout ahead of the dig: stakes this far (m) past the lip
PEG_EVERY, STAKE_AT = 5.0, (3.2, 6.2, 9.2)
# access ladders: on trenches at least this deep (m); one on a site, two from this much trench (m)
LADDER_DEPTH, LADDER_TWO = 1.0, 25.0
# SimReady kit by what it is on site: each variant's footprint radius and height (m), measured off
# the pack. A spot asks for a kind and gets one of its variants.
KIT = {
    "drum": {"plasticdrum_a02": (0.29, 0.71), "plasticdrum_a03": (0.25, 0.66), "plasticdrum_a04": (0.33, 0.75),
             "plasticdrum_a05": (0.34, 0.74), "plasticdrum_b01": (0.37, 0.85), "plasticdrum_b02": (0.39, 0.92),
             "plasticdrum_b03": (0.39, 0.90), "nestableplasticdrum_a01": (0.29, 0.71)},
    "jerrican": {"plasticjerrican_a01": (0.14, 0.23), "plasticjerrican_a02": (0.16, 0.29),
                 "plasticjerrican_a03": (0.19, 0.36), "plasticjerrican_a04": (0.19, 0.51)},
    "pail": {"plasticpail_a03": (0.23, 0.30), "plasticpail_a04": (0.23, 0.45), "squarepail_a01": (0.19, 0.23),
             "squarepail_a02": (0.17, 0.36), "screwtoppail_a01": (0.19, 0.25), "screwtoppail_a02": (0.23, 0.27),
             "screwtoppail_a03": (0.23, 0.32), "screwtoppail_a04": (0.23, 0.48), "closedheadpail_a01": (0.19, 0.35),
             "liquidscrewtoppail_a01": (0.27, 0.43), "liquidscrewtoppail_a02": (0.27, 0.43)},
    "tin": {"plasticpail_a01": (0.09, 0.12), "plasticpail_a02": (0.13, 0.20), "metalfstylecan_a01": (0.10, 0.26),
            "fstylejug_a02": (0.08, 0.25), "fstylejug_a03": (0.11, 0.31), "fstylejug_a04": (0.15, 0.37)},
    "ibc": {"ibctank_a01": (0.82, 1.41), "ibctank_a02": (0.82, 1.20), "ibctank_b01": (0.82, 1.32)},
    "pallet": {"blockpallet_a01": (0.78, 0.12), "blockpallet_a02": (0.78, 0.14), "blockpallet_a03": (0.78, 0.12),
               "blockpallet_a04": (0.78, 0.14), "blockpallet_a05": (0.78, 0.14), "blockpallet_a06": (0.78, 0.14),
               "blockpallet_a08": (0.78, 0.16), "blockpallet_a09": (0.78, 0.16), "wingpallet_a01": (0.78, 0.12)},
    "drumpallet": {"wooddrumpallet_a01": (0.85, 0.12), "wooddrumpallet_a02": (0.85, 0.14),
                   "wooddrumpallet_a05": (0.85, 0.12), "plasticdrumpallet_a01": (0.85, 0.15)},
    "crate": {"heavydutywoodcrate_a01": (0.64, 0.81), "heavydutywoodcrate_a02": (0.85, 0.50),
              "plywoodcrate_a03": (0.66, 0.78), "plywoodcrate_a04": (0.86, 0.47)},
    "carton": {"box_a01": (0.36, 0.33), "box_a02": (0.36, 0.29), "box_a03": (0.36, 0.23), "box_a04": (0.25, 0.41),
               "box_a05": (0.25, 0.33), "box_a06": (0.36, 0.18), "box_a09": (0.25, 0.24), "box_a10": (0.25, 0.18)},
}
REF_SIZE = {asset: size for kind in KIT.values() for asset, size in kind.items()}
KIT_KIND = {asset: kind for kind, assets in KIT.items() for asset in assets}
FRONT_EVERY = 25.0                                       # m of trench served by one laydown of materials
# what else a laydown may have (SitePlan.gear), each with its chance, and how far along the trench
# from the laydown each lot is put down (m, either way)
GEAR = (("ibc", 0.7), ("empties", 0.45), ("drums", 0.5), ("crate", 0.4), ("cartons", 0.35))
GEAR_OFF = (3.5, 11.0)
GEAR_HALF = 0.85                                         # half size of the patch each lot is given (m)
DRUM_ON_PALLET = 0.3                                     # widest drum (radius, m) four to a drum pallet


# --- noise helpers ------------------------------------------------------------------------
# noise and shaping: envirogen's (perlin3 with seed 7 is this module's old table)
perlin = perlin3
fbm_np = fbm3
FBM_MAX = 2.5                # |fbm_np| never exceeds this (1.4 x the octave weights, 1 + 1/2 + 1/4 ...)


# --- trench shape -------------------------------------------------------------------------
class Dig:
    """Cross-sections along the centre line: everything the cut, the heap and the masks need."""

    def __init__(self, path, width, depth, rng, free=(True, True), ramp_out=1.0, shape="trench", side_slope=1.5):
        """free: per end, a bucket-shaped end (True) or joined to another trench (runs on at full depth).
        ramp_out: how much of the end ramp lies beyond the path's end (the rest is inside).
        shape: "trench" (near-vertical walls, slumped lip) or "vditch" (sides at side_slope
        horizontal per vertical, a rounded bottom, a softly rounded lip)."""
        self.path = np.array(path, float)
        self.width, self.depth, self.shape = width, depth, shape
        self.free, self.ramp_out = tuple(free), ramp_out
        self.gaps = []                                       # (s, half length): no spoil there (crossings)
        self.work = 1                                        # the excavator's side (opposite the spoil)
        seglen = np.linalg.norm(np.diff(self.path, axis=0), axis=1)
        self.length = float(seglen.sum())
        v = shape == "vditch"
        # scooped ends, about as long as the bucket's reach (a ditch's ends slope like its sides)
        self.ramp = min(max(1.3 * depth, side_slope * depth if v else 0.0), 0.35 * self.length)
        s0 = -self.ramp * ramp_out if free[0] else -0.15
        s1 = self.length + (self.ramp * ramp_out if free[1] else 0.15)
        self.s0, self.s1 = s0, s1
        n = max(int((s1 - s0) / 0.15), 8)
        self.s = np.linspace(s0, s1, n)
        self.centre, self.tangent = self._sample(self.s)
        self.normal = np.c_[-self.tangent[:, 1], self.tangent[:, 0]]
        rs = rng.uniform(0, 100)
        noise_s = lambda f, o: fbm_np(np.c_[self.s * f, np.full(n, rs + o), np.zeros(n)], 2)
        wob = noise_s(0.35, 0)
        self.centre = self.centre + self.normal * (0.05 * wob)[:, None]
        u0 = np.clip((self.s - s0) / self.ramp, 0, 1) if free[0] else np.ones(n)
        u1 = np.clip((s1 - self.s) / self.ramp, 0, 1) if free[1] else np.ones(n)
        u = np.minimum(u0, u1)                                # 0 at the far end of a ramp
        end = 0.5 - 0.5 * np.cos(u * math.pi)                 # eases out of the ground and into the floor
        self.floor = -(depth * end + 0.08 * noise_s(0.8, 3) * end)
        # per side: floor half width, batter run, slump at the lip (wanders along the trench)
        self.half = {k: width / 2 + 0.04 * noise_s(0.9, 5 + i * 7) for i, k in enumerate((-1, 1))}
        if v:
            self.batter = {k: (side_slope + 0.12 * noise_s(0.3, 11 + i * 7)) * depth for i, k in enumerate((-1, 1))}
            self.slump = {k: np.clip(0.06 + 0.04 * noise_s(0.45, 17 + i * 7), 0.0, 0.15) for i, k in enumerate((-1, 1))}
        else:
            self.batter = {k: (0.06 + 0.04 * noise_s(0.3, 11 + i * 7)) * depth for i, k in enumerate((-1, 1))}
            self.slump = {k: np.clip(0.22 + 0.15 * noise_s(0.45, 17 + i * 7), 0.05, 0.45) for i, k in enumerate((-1, 1))}
        # the wall profile tabulated per section, floor (column 0) to ground (last column), for carving
        K = 16
        self.zl = self.floor[:, None] * (1 - np.linspace(0, 1, K))[None, :]
        flat = -self.floor < 1e-3
        self.offs = {}
        t, lip = self._profile(self.zl)
        for k in (-1, 1):
            o = self.half[k][:, None] + self.batter[k][:, None] * t + self.slump[k][:, None] * lip
            o[flat] = (self.half[k] + self.batter[k] + self.slump[k])[flat, None]   # keeps its width to the tip
            self.offs[k] = o
        self.tops = {k: self.offs[k][:, -1] for k in (-1, 1)}
        self.spoil, self.heap_fp = 0, None                    # spoil side (+1 left, -1 right) and footprint
        self.fill = None                                      # (end, length): backfilled from that end (choose_fill)

    def _sample(self, s):
        seg = np.diff(self.path, axis=0)
        L = np.linalg.norm(seg, axis=1)
        cum = np.r_[0, np.cumsum(L)]
        pts, tan = [], []
        for v in s:
            if v <= 0:
                t = seg[0] / L[0]; pts.append(self.path[0] + t * v); tan.append(t); continue
            if v >= cum[-1]:
                t = seg[-1] / L[-1]; pts.append(self.path[-1] + t * (v - cum[-1])); tan.append(t); continue
            i = min(np.searchsorted(cum, v) - 1, len(L) - 1)
            t = seg[i] / L[i]; pts.append(self.path[i] + t * (v - cum[i])); tan.append(t)
        return np.array(pts), np.array(tan)

    def wall_offset(self, side, i, z):
        """Distance of the wall from the centre line at height z (z <= 0) on one side."""
        d = max(-self.floor[i], 1e-3)
        t = np.clip((np.asarray(z) - self.floor[i]) / d, 0, 1)    # 0 at the floor, 1 at ground level
        if self.shape == "vditch":
            t = t ** 0.7                                          # a rounded bottom, not a crease
            lip = np.clip((np.asarray(z) + 0.15) / 0.15, 0, 1) ** 2
        else:
            lip = np.clip((np.asarray(z) + 0.4) / 0.4, 0, 1) ** 2   # top 40 cm slumps outward
        return self.half[side][i] + self.batter[side][i] * t + self.slump[side][i] * lip

    def _profile(self, zs):
        """wall_offset's batter and lip shares for heights zs, one row per section."""
        d = np.maximum(-self.floor, 1e-3)[:, None]
        t = np.clip((zs - self.floor[:, None]) / d, 0, 1)
        if self.shape == "vditch":
            return t ** 0.7, np.clip((zs + 0.15) / 0.15, 0, 1) ** 2
        return t, np.clip((zs + 0.4) / 0.4, 0, 1) ** 2

    def top_offset(self, side, i):
        return self.tops[side][i]

    def end_top(self, e):
        """How far the dug top reaches past an end (0: start, 1: end) of the centre line."""
        i = 0 if e == 0 else len(self.s) - 1
        return float(max(self.tops[1][i], self.tops[-1][i]))

    def outline(self):
        left = [self.centre[i] + self.normal[i] * self.top_offset(1, i) for i in range(len(self.s))]
        right = [self.centre[i] - self.normal[i] * self.top_offset(-1, i) for i in range(len(self.s))]
        return np.array(left + right[::-1])

    def area(self):
        """Mean dug cross-section (m^2)."""
        zs = self.floor[:, None] * (1 - np.linspace(0, 1, 12))[None, :]
        t, lip = self._profile(zs)
        w = sum(self.half[k][:, None] + self.batter[k][:, None] * t + self.slump[k][:, None] * lip for k in (-1, 1))
        return float(np.mean((0.5 * (w[:, 1:] + w[:, :-1]) * np.diff(zs, axis=1)).sum(1)))




class Grid(EGrid):
    """A regular plan grid (row = y, column = x) and bilinear lookups into fields over it: envirogen's
    Grid, with trenchgen's (field, points) argument order and its strict `contains`."""

    def __init__(self, lo, hi, res):
        g = EGrid.covering(lo, hi, res, round_up=False)
        super().__init__(g.lo, res, g.shape)

    @property
    def res(self):
        return self.cell

    def sample(self, F, P):
        return self.at(F, P)

    def contains(self, P, pad=0.0):
        return ((P[:, 0] > self.lo[0] + pad) & (P[:, 0] < self.hi[0] - pad)
                & (P[:, 1] > self.lo[1] + pad) & (P[:, 1] < self.hi[1] - pad))


def edge_fields(P, dig):
    """For plan points: the cut surface of this run (its floor, the wall profile, rising above ground
    past the lip), distance past its lip (>0 outside), side, and position along it."""
    C = dig.centre
    near = np.empty(len(P), np.int64)
    cc = (C * C).sum(1)
    for k in range(0, len(P), 16384):
        Q = P[k:k + 16384]
        near[k:k + 16384] = (cc[None, :] - 2 * Q @ C.T).argmin(1)
    rel = P - C[near]
    lat = (rel * dig.normal[near]).sum(1)
    ax = (rel * dig.tangent[near]).sum(1)
    past = ((near == 0) & (ax < 0)) | ((near == len(C) - 1) & (ax > 0))   # beyond an end: round it off
    l = np.where(past, np.hypot(lat, ax), np.abs(lat))
    side = np.where(lat >= 0, 1, -1)
    offs = np.where((side == 1)[:, None], dig.offs[1][near], dig.offs[-1][near])
    zl = dig.zl[near]
    K = offs.shape[1]
    top = offs[:, -1]
    j = (offs < l[:, None]).sum(1)                       # 0: over the floor, K: past the lip
    jj = np.clip(j, 1, K - 1)
    ar = np.arange(len(P))
    o0, o1 = offs[ar, jj - 1], offs[ar, jj]
    t = np.clip((l - o0) / np.maximum(o1 - o0, 1e-6), 0, 1)
    cut = zl[ar, jj - 1] + t * (zl[ar, jj] - zl[ar, jj - 1])
    cut = np.where(j == 0, dig.floor[near], cut)
    cut = np.where(j >= K, (l - top) * 3.0, cut)
    return {"cut": cut, "beyond": l - top, "side": side, "along": dig.s[near] + ax, "l": l}


def clear_of(P, dig, need):
    """For plan points: more than `need` m past this run's lip (edge_fields' "beyond" > need), with the
    points plainly far from it settled by its bounding box alone."""
    P = np.asarray(P, float)
    reach = float(max(dig.tops[1].max(), dig.tops[-1].max())) + need
    lo, hi = dig.centre.min(0) - reach, dig.centre.max(0) + reach
    near = ((P > lo) & (P < hi)).all(1)
    ok = np.ones(len(P), bool)
    if near.any():
        ok[near] = edge_fields(P[near], dig)["beyond"] > need
    return ok


class WalkGrid:
    """The ground a man walks over, on a coarse grid: the trenches (and a little past their lips)
    cut out, crossings laid back over them; how far he walks between two points across it."""

    STEP = 0.4

    def __init__(self, digs, margin=6.0):
        pts = np.vstack([d.centre for d in digs])
        self.lo = pts.min(0) - margin
        n = np.ceil((pts.max(0) + margin - self.lo) / self.STEP).astype(int) + 1
        gx, gy = np.meshgrid(np.arange(n[0]), np.arange(n[1]), indexing="ij")
        self.P = self.lo + np.c_[gx.ravel(), gy.ravel()] * self.STEP
        ok = np.ones(len(self.P), bool)
        for d in digs:
            ok &= clear_of(self.P, d, 0.2)
        self.free = ok.reshape(n[0], n[1])

    def cell(self, p):
        ij = np.round((np.asarray(p) - self.lo) / self.STEP).astype(int)
        return tuple(np.clip(ij, 0, np.array(self.free.shape) - 1))

    def lay(self, c, t, half_along, half_across):
        """A deck over the trench: walkable from end to end."""
        n = np.array([-t[1], t[0]])
        rel = self.P - c
        on = (np.abs(rel @ t) <= half_along + 1e-6) & (np.abs(rel @ n) <= half_across)
        self.free |= on.reshape(self.free.shape)

    def dist(self, a, b, cap=200.0):
        """Metres walked from a to b round the trenches (4-way steps, so a little over), cap if he can't."""
        a, b = self.cell(a), self.cell(b)
        free = self.free.copy()
        free[a] = free[b] = True
        seen = np.zeros_like(free)
        seen[a] = True
        front = seen.copy()
        for k in range(1, int(cap / self.STEP)):
            nb = np.zeros_like(free)
            nb[1:] |= front[:-1]
            nb[:-1] |= front[1:]
            nb[:, 1:] |= front[:, :-1]
            nb[:, :-1] |= front[:, 1:]
            front = nb & free & ~seen
            if front[b]:
                return k * self.STEP * 0.8
            if not front.any():
                break
            seen |= front
        return cap


def undulation(P, seeds):
    """Gentle unevenness of the undisturbed ground (about +-4 cm)."""
    return 0.04 * fbm_np(np.c_[P[:, 0] * 0.3, P[:, 1] * 0.3, np.zeros(len(P))], 2, seeds + 61)


def choose_spoil(digs, mode, bounds=None):
    """Which side each run's spoil goes: as asked, or (auto) the side with room - not onto another
    trench and not off the drawing."""
    fixed = {"left": 1, "right": -1, "none": 0}
    for k, dig in enumerate(digs):
        if mode in fixed and mode != "none":
            dig.spoil = fixed[mode]
            dig.work = -dig.spoil
            continue
        inner = (dig.s >= 0) & (dig.s <= dig.length)
        score = {}
        for sd in (1, -1):
            q = dig.centre[inner] + dig.normal[inner] * sd * (dig.tops[sd][inner] + 1.6)[:, None]
            ok = np.ones(len(q), bool)
            for j, other in enumerate(digs):
                if j != k:
                    ok &= clear_of(q, other, 1.2)
            if bounds is not None:
                ok &= (np.abs(q) < np.asarray(bounds) / 2).all(1)
            score[sd] = ok.mean() if len(q) else 1.0
        roomy = 1 if score[1] >= score[-1] else -1
        dig.spoil = 0 if mode == "none" else roomy
        dig.work = -roomy if dig.spoil else roomy             # the excavator works from the other side


def choose_fill(digs, a):
    """Which runs are already backfilled, from which end and how far (Dig.fill): a.backfill of the
    whole length, taken from free ends of the longest runs first, each leaving FILL_OPEN m open."""
    rng = random.Random(a.seed * 977 + 3)                  # its own draws: the rest of the site stays put
    want = a.backfill * sum(d.length for d in digs)
    if a.shape != "trench":
        return
    for d in sorted(digs, key=lambda d: -d.length):
        ends = [e for e in (0, 1) if d.free[e]]
        if want < FILL_MIN:
            break
        L = min(want, FILL_MOST * d.length, d.length - FILL_OPEN) * rng.uniform(0.85, 1.0)
        if not ends or L < FILL_MIN:
            continue
        d.fill = (rng.choice(ends), float(L), rng.uniform(*FILL_MOUND))
        want -= L


def fill_face(a):
    """How far (m) the fill's face runs along the trench, from the top of the fill to its toe."""
    return (a.depth + FILL_MOUND[1]) / math.tan(math.radians(FILL_REPOSE))


def fill_open(dig, along):
    """How far (m) into the open part of a backfilled run points are along it (< 0: in the fill)."""
    e, L = dig.fill[:2]
    return along - L if e == 0 else (dig.length - L) - along


def plan_fields(grid, digs, mess, rng, seeds, round_k=0.15):
    """Over the grid: the outside ground (undulating, a patchy spread of loose soil), the spoil ridges,
    every run's carved surface, and the distance past the nearest lip; `per` holds each run's own
    fields. The final surface is smin(ground + heap, cut)."""
    P = grid.P
    cut, beyond = np.full(len(P), 9.0), np.full(len(P), 99.0)
    fill, mound = np.zeros(len(P)), np.zeros(len(P))
    per = []
    for k, dig in enumerate(digs):
        lo, hi = dig.centre.min(0) - 8.0, dig.centre.max(0) + 8.0
        sel = np.nonzero((P[:, 0] > lo[0]) & (P[:, 0] < hi[0]) & (P[:, 1] > lo[1]) & (P[:, 1] < hi[1]))[0]
        f = edge_fields(P[sel], dig)
        b = f["beyond"]
        if dig.fill:
            # filled back in: no cut, a lumpy mound left proud over it and a little past its lips, and a
            # face of tipped fill sloping down into the open trench (ragged across, not sawn square)
            q = fill_open(dig, f["along"]) + 0.3 * fbm_np(np.c_[P[sel] * 0.7, np.full(len(sel), 3.0 + k)], 2, seeds + 81)
            m0 = dig.fill[2]
            level = m0 - q * math.tan(math.radians(FILL_REPOSE))
            toe = (m0 - dig.floor.min()) / math.tan(math.radians(FILL_REPOSE))   # (smooth: no stair steps)
            share = np.maximum(smoothstep(0.4, -0.4, q) * smoothstep(0.7, 0.2, b),          # the mound
                               smoothstep(toe + 0.3, toe - 0.3, q) * smoothstep(0.15, -0.15, b))   # its face
            fill[sel] = np.maximum(fill[sel], share)
            lump = 1 + 0.3 * fbm_np(np.c_[P[sel] * 1.3, np.full(len(sel), 7.0 + k)], 3, seeds + 83)
            mound[sel] = np.maximum(mound[sel], m0 * lump * smoothstep(0.45, -0.1, b) * smoothstep(0.4, -0.2, q))
            f["cut"] = np.maximum(f["cut"], level)
            b = np.where(q < 0, np.maximum(b, -q), b)          # deep in the fill counts as away from the dig
        cut[sel] = smin(cut[sel], f["cut"], 0.5 * round_k)   # junction corners a little rounded
        beyond[sel] = np.minimum(beyond[sel], b)
        per.append((sel, f))
    H = undulation(P, seeds)
    heap = np.zeros(len(P))
    # the heaps' lumpiness is one field (one seed) for all runs: worked out once, where any heap may be
    need = np.zeros(len(P), bool)
    for dig, (sel, f) in zip(digs, per):
        if dig.spoil:
            need[sel[f["side"] == dig.spoil]] = True
    lumps_all = np.ones(len(P))
    lumps_all[need] = 1 + 0.18 * fbm_np(np.c_[P[need] * 1.4, np.zeros(int(need.sum()))], 3, seeds + 5)
    for k, (dig, (sel, f)) in enumerate(zip(digs, per)):
        if not dig.spoil:
            continue
        # a ridge at the angle of repose holding what was dug x bulking: a toe fading into the ground,
        # a rounded crest that wanders, lumpy
        repose = math.radians(rng.uniform(33, 37))
        setback = rng.uniform(0.05, 0.35) * (1.2 - mess)
        side = f["side"] == dig.spoil                          # the ridge is all on its spoil side
        sel, along, beyond_s = sel[side], f["along"][side], f["beyond"][side]
        line = np.c_[along * 0.45, np.full(len(sel), seeds + 13 * k), np.zeros(len(sel))]
        wander, crest = 1 + 0.22 * fbm_np(line, 2, 3.0), 1 + 0.15 * fbm_np(line, 2, 7.0)
        lumps = lumps_all[sel]
        ends = smoothstep(-1.4, 0.7, along) * smoothstep(dig.length + 1.4, dig.length - 0.7, along)
        gap = np.zeros(len(sel))                               # pushed down low where plates or a walkway cross
        for gs, hw in dig.gaps:
            gap = np.maximum(gap, smoothstep(hw + 0.8, hw, np.abs(along - gs)))
        flat = rng.uniform(0.3, 0.4)
        kept, used = np.ones(len(sel)), 0.0                    # beside the fill most of it went back in
        if dig.fill:
            kept = 1 - FILL_USED * smoothstep(-1.0, 1.0, -fill_open(dig, along))
            used = FILL_USED * dig.fill[1] / dig.length

        def ridge(h0, kept=kept):
            h = h0 * wander * ends * kept
            w = h / math.tan(repose) * 2.0 + 1e-3             # half width at the toe: a low, spread ridge
            b = np.clip(1 - np.abs((beyond_s - setback - w * crest) / w), 0, 1)
            return np.minimum(h * b * b * (3 - 2 * b) * lumps, flat + 9.0 * (1 - gap))

        # height and width both scale with h0, so the volume goes as h0^2
        h0 = math.sqrt(dig.area() * math.tan(repose))
        h0 *= math.sqrt(BULKING * dig.area() * dig.length * (1 - used) / max(ridge(h0).sum() * grid.res ** 2, 1e-6))
        heap[sel] = np.maximum(heap[sel], ridge(h0))
        dig.heap_fp = (dig.spoil, setback, 4.0 * h0 / math.tan(repose))
    heap *= smoothstep(-0.05, 0.5, beyond)                    # none tipped into a neighbouring trench
    spread = 0.4 + 2.0 * mess
    patch = np.clip(fbm_np(np.c_[P * 0.7, np.zeros(len(P))], 3, seeds + 13) + 0.25, 0, None)
    H = H + (0.01 + 0.05 * mess) * patch * np.exp(-np.clip(beyond, 0, None) / spread) + mound
    return {"H": H, "heap": heap, "cut": cut, "beyond": beyond, "per": per, "fill": fill}


def make_digs(a, rng, rgba=None):
    """The trench runs and pipe paths: from a drawing (rgba, rows bottom to top, else --image), or one
    run along --path / --length."""
    if rgba is None and a.image:
        rgba = load_drawing(a.image)
    if rgba is not None:
        drawn = plan.read_plan(rgba, a.scale)
        if not drawn["trenches"]:
            raise SystemExit(f"no black trench strokes found in {a.image}")
        digs = [Dig(t["path"], a.width, a.depth, rng, free=t["free"], ramp_out=0.5, shape=a.shape,
                    side_slope=a.side_slope) for t in drawn["trenches"]]
        kinds = {"blue": a.blue, "red": a.red}
        specs = [("auto", kinds[p["colour"]], p["path"]) for p in drawn["pipes"] if kinds[p["colour"]] != "none"]
        return digs, specs, drawn["size"]
    L = a.length
    dig = Dig(json.loads(a.path) if a.path else [[-L / 2, 0.0], [L / 2, 0.0]], a.width, a.depth, rng,
              shape=a.shape, side_slope=a.side_slope)
    specs = []
    if a.pipe != "none":
        idx = (dig.s >= 0.3) & (dig.s <= dig.length - 0.3)
        specs.append(("lay", a.pipe, dig.centre[idx]))
    if a.crossing != "none":
        i = int(np.argmin(np.abs(dig.s - dig.length * rng.uniform(0.3, 0.7))))
        reach = max(dig.tops[-1][i], dig.tops[1][i]) + 1.2
        specs.append(("cross", a.crossing, [dig.centre[i] + dig.normal[i] * t for t in np.linspace(-reach, reach, 9)]))
    return [dig], specs, None


contours = geom2d.contours


# --- the scene the site sits in --------------------------------------------------------------
# Deliberate features beside and across the dig, each lined up with the longest run in its own frame
# (u along, v across). verge: the dig in a grass berm, a two-lane road with kerb and channel past the
# work side, a footpath past the spoil side. swale: a shallow grassy drainage dip crossing the dig
# (with a verge, it runs across the berm and fades out before the road and the footpath).
SCENES = {"auto": ("verge", "swale"), "verge": ("verge",), "swale": ("swale",), "flat": ()}
LANE, KERB, CHANNEL = 3.5, 0.15, 0.30          # m: lane width; kerb and channel widths
ROAD_DOWN, PATH_UP = 0.15, 0.02                # road surface below the berm; footpath top above it
SWALE_CLEAR = {"road": (1.0, 4.0), "path": (0.5, 3.0)}   # the swale fades in this far (m) from them


def plan_scene(digs, lo, hi, a, crossings=()):
    """The scene's features (a.scene; auto: a verge with a swale across its berm), each placed off
    the longest run: {"kind", "features": {name: dict in its own frame}, "o", "u": the frame the
    surround follows (the road's, if any)}."""
    rng = random.Random(a.seed * 7919 + 13)                  # its own draws: the rest of the plan is unchanged
    d = max(digs, key=lambda d: d.length)
    chord = d.centre[-1] - d.centre[0]
    u = chord / np.linalg.norm(chord) if np.linalg.norm(chord) > 0.5 else d.tangent[len(d.s) // 2]
    v = np.array([-u[1], u[0]])
    mid = len(d.s) // 2
    o = d.centre[mid].copy()
    rect = np.array([(lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1])])

    def framed(o, u):
        v = np.array([-u[1], u[0]])
        rel = rect - o
        return {"o": o, "u": u, "v": v, "s_lo": float((rel @ u).min()), "s_hi": float((rel @ u).max()),
                "t_lo": float((rel @ v).min()), "t_hi": float((rel @ v).max())}

    edge = {1: float(((rect - o) @ v).max()), -1: float(-((rect - o) @ v).min())}   # o to the grid's edge, each way
    spoil = int(np.sign(d.normal[mid] @ v)) * d.spoil or rng.choice((-1, 1))
    feats = {}
    names = SCENES.get(a.scene, ())
    if "verge" in names:                                     # road past the work side, footpath past the spoil side
        feats["verge"] = dict(framed(o, u), kind="verge", road_side=-spoil, kerb=edge[-spoil] + rng.uniform(0.8, 1.5),
                              lanes=2, path_side=spoil, path=edge[spoil] + rng.uniform(0.4, 1.0),
                              path_w=rng.uniform(1.4, 1.8))
    if "swale" in names:                                     # across the longest run, clear of its crossings
        best = None
        for _ in range(16):
            i = int(np.argmin(np.abs(d.s - rng.uniform(0.3, 0.7) * d.length)))
            ang = math.radians(rng.uniform(60, 90)) * rng.choice((-1, 1))
            t = d.tangent[i]
            w = np.array([t[0] * math.cos(ang) - t[1] * math.sin(ang), t[0] * math.sin(ang) + t[1] * math.cos(ang)])
            width = rng.uniform(8.0, 15.0)
            clear = min([abs((c[1].centre[int(np.argmin(np.abs(c[1].s - c[2])))] - d.centre[i]) @ np.array([-w[1], w[0]]))
                         - width / 2 - c[4] for c in crossings], default=9.0)
            if best is None or clear > best[0]:
                best = (clear, d.centre[i].copy(), w, width)
            if clear > 0:
                break
        _, so, su, width = best
        feats["swale"] = dict(framed(so, su), kind="swale", depth=rng.uniform(0.4, 0.8), width=width,
                              amp=rng.uniform(0.5, 2.0), wave=rng.uniform(50.0, 100.0), phase=rng.uniform(0, 2 * math.pi))
    main = feats.get("verge") or feats.get("swale")
    return {"kind": "+".join(feats) or "flat", "features": feats,
            "o": main["o"] if main else np.zeros(2), "u": main["u"] if main else np.array([1.0, 0.0])}


def scene_frame(f, P):
    P = np.asarray(P, float)[:, :2] - f["o"]
    return P @ f["u"], P @ f["v"]


def swale_centre(f, s):
    """The swale's centre line (t) along it: one long, gentle meander, through its o."""
    return f["amp"] * (np.sin(2 * math.pi * s / f["wave"] + f["phase"]) - math.sin(f["phase"]))


def road_span(f):
    """(near, far) t of the road reserve's hard surfaces from the berm side: kerb back to far kerb back."""
    k = f["kerb"]
    return k - KERB, k + 2 * CHANNEL + f["lanes"] * LANE + KERB


def verge_clear(f, P):
    """0..1: how far the swale may go here, fading out before the road and the footpath (1 on the berm)."""
    _, t = scene_frame(f, P)
    a0, _ = road_span(f)
    to_road = a0 - f["road_side"] * t                       # > 0 on the berm side of the road
    to_path = f["path"] - f["path_side"] * t                # > 0 on the berm side of the path
    return smoothstep(*SWALE_CLEAR["road"], to_road) * smoothstep(*SWALE_CLEAR["path"], to_path)


def scene_fields(sc, P):
    """Over plan points: "add" (m added to the ground), "flat" (0..1: the lawn's undulation evened out
    there), "bare" (no grass: road, kerb, path), "wet" (0..1, damp swale bottom), "face" (0..1, a
    slope to grow rougher grass on)."""
    P = np.asarray(P, float)[:, :2]
    n = len(P)
    f = {k: np.zeros(n) for k in ("add", "flat", "wet", "face")}
    f["bare"] = np.zeros(n, bool)
    feats = (sc or {}).get("features", {})
    if "swale" in feats:
        sw = feats["swale"]
        s, t = scene_frame(sw, P)
        dd = np.abs(t - swale_centre(sw, s))
        prof = np.where(dd < sw["width"] / 2, 0.5 * (1 + np.cos(2 * math.pi * dd / sw["width"])), 0.0)
        if "verge" in feats:
            prof = prof * verge_clear(feats["verge"], P)
        f["add"] = -sw["depth"] * prof
        f["wet"] = prof ** 3
        f["face"] = np.clip(np.abs(np.sin(math.pi * prof)) * 0.6, 0, 1)
    if "verge" in feats:
        vg = feats["verge"]
        _, t = scene_frame(vg, P)
        a0, a1 = road_span(vg)
        tr = vg["road_side"] * t
        road = (tr > a0 - 0.02) & (tr < a1 + 0.02)
        tp = vg["path_side"] * t
        path = (tp > vg["path"] - 0.02) & (tp < vg["path"] + vg["path_w"] + 0.02)
        f["add"] = np.where(road, -ROAD_DOWN - 0.07, np.where(path, -0.03, f["add"]))   # the lawn tucked under them
        f["bare"] = road | path
        near = np.minimum(np.minimum(np.abs(tr - a0), np.abs(tr - a1)),
                          np.minimum(np.abs(tp - vg["path"]), np.abs(tp - vg["path"] - vg["path_w"])))
        f["flat"] = np.where(road | path, 1.0, smoothstep(0.8, 0.2, near))
    return f


def scene_plan(sc):
    """What the plan view draws: lines [(points, colour, width, dashed)] and bands [(polygon, fill)]."""
    feats = (sc or {}).get("features", {})
    lines, bands = [], []
    if "swale" in feats:
        sw = feats["swale"]
        S = np.linspace(sw["s_lo"] - 4, sw["s_hi"] + 4, 80)
        c = swale_centre(sw, S)
        pts = sw["o"] + np.outer(S, sw["u"]) + np.outer(c, sw["v"])
        keep = verge_clear(feats["verge"], pts) > 0.3 if "verge" in feats else np.ones(len(S), bool)
        S, c = S[keep], c[keep]
        if len(S) > 1:
            at = lambda s, t: (sw["o"] + np.outer(s, sw["u"]) + np.outer(t, sw["v"])).round(3).tolist()
            bands.append((at(np.r_[S, S[::-1]], np.r_[c - sw["width"] / 2, (c + sw["width"] / 2)[::-1]]), [170, 205, 200]))
            lines.append((at(S, c), [40, 120, 140], 2, True))
    if "verge" in feats:
        vg = feats["verge"]
        S = np.linspace(vg["s_lo"] - 4, vg["s_hi"] + 4, 40)
        at = lambda s, t: (vg["o"] + np.outer(s, vg["u"]) + np.outer(t, vg["v"])).round(3).tolist()
        band = lambda t0, t1: at(np.r_[S, S[::-1]], np.r_[np.full(len(S), t0), np.full(len(S), t1)])
        rs, (a0, a1) = vg["road_side"], road_span(vg)
        k1, k2 = a0 + KERB + CHANNEL, a1 - KERB - CHANNEL
        bands += [(band(rs * a0, rs * a1), [175, 175, 170]), (band(rs * k1, rs * k2), [95, 95, 100]),
                  (band(vg["path_side"] * vg["path"], vg["path_side"] * (vg["path"] + vg["path_w"])), [205, 205, 200])]
        lines.append((at(S, np.full(len(S), rs * (k1 + k2) / 2)), [250, 250, 250], 2, True))
    return {"kind": (sc or {}).get("kind", "flat"), "lines": lines, "bands": bands}


def resample(p, ds):
    return geom2d.resample(p, ds)


class SitePlan:
    """Where everything on site goes, and how it changes the ground (props.Site builds it)."""

    def __init__(self, digs, a, rng):
        self.digs, self.a, self.rng = digs, a, rng
        self.fbm, self.edge_fields = fbm_np, edge_fields
        self.quick = False                                 # placement only: skip ground detail and prints
        self.want = set(ALL) if a.props == "all" else set() if a.props == "none" else set(a.props.split(","))
        if a.machines <= 0:
            self.want.discard("machines")
        self.crossings, self.pegs, self.boards, self.strings = [], [], [], []   # pegs: (p, t, to the line, info)
        self.ahead, self.stakes = None, []                 # the end the dig carries on from; stakes set out past it
        self.barrier = []                                  # {"posts": (n, 2), "closed", "snapped": span indices}
        self.scene, self.scene_h = None, None              # plan_scene's, and its height over the grid
        self.fill_f = None                                 # where the trench is backfilled (0..1 over the grid)
        self.puddle = self.pump = None
        self.ladders = []                                  # (dig, s): an access ladder on its work-side wall
        self.stocks, self.pallets, self.piles = [], [], []   # one of each per work front; the yard's piles
        self.yard, self.pile_f, self.walks = [], {}, []
        self.clear_f = self.track_f = self.bed_f = None
        self.refs = []                                     # SimReady props to reference: (asset, x, y, z, yaw)
        from pathlib import Path as _P
        sr = _P(a.simready) if a.simready else None
        self.simready = sr if sr and sr.exists() else None
        self.ref_plan = []                                 # (asset, (x, y), yaw) before heights are known

    # --- before meshing ---------------------------------------------------------------
    def track_size(self):
        d = self.a.depth
        return (1.3, 0.3) if d < 1.0 else (1.8, 0.45) if d < 2.0 else (2.4, 0.6)   # gauge, shoe width

    def work_out(self, dig):
        """Distance past the lip, on the work side, clear of the excavator's tracks."""
        gauge, tw = self.track_size()
        return (dig.track_c + gauge + tw / 2 + 0.4) if "tracks" in self.want else 0.8

    def plan_yard(self):
        """The materials yard, chosen before the ground grid (which has to reach it): sand, gravel and
        topsoil tipped in a row YARD_OUT m off the trench, each sized from the job. Off the longest
        run, nearest its middle, work side first, with no other trench closer. Returns the corners
        the grid must cover."""
        if "bedding" not in self.want:
            return []
        rng, L, w = self.rng, sum(d.length for d in self.digs), self.a.width
        piles = []
        for kind, label, repose, per_m2 in YARD:
            V = float(np.clip(per_m2 * L * (w + 0.6 if kind == "topsoil" else w), 1.5, 9.0)) * rng.uniform(0.85, 1.15)
            e, tn = rng.uniform(1.2, 1.5), math.tan(math.radians(repose))
            r = (3 * V / (math.pi * e * tn)) ** (1 / 3)              # an elongated cone at its repose angle
            piles.append({"kind": kind, "label": label, "vol": V, "e": e, "r": r, "h": r * tn})
        gap, back = 1.5, 2.0                                  # piles stand back this far behind their signs
        row = sum(2 * p["e"] * p["r"] for p in piles) + gap * (len(piles) - 1)
        deep = 2 * max(p["r"] for p in piles) + back
        tried = []
        for d in sorted(self.digs, key=lambda d: -d.length):
            for f in (0.5, 0.4, 0.6, 0.3, 0.7, 0.2, 0.8):
                i = int(np.argmin(np.abs(d.s - f * d.length)))
                for side in (d.work, -d.work):
                    n, t = d.normal[i] * side, d.tangent[i]
                    c = d.centre[i] + n * (d.tops[side][i] + YARD_OUT + deep / 2)
                    tried.append((c, t, n))
        uv = np.array([(u, v) for u in np.linspace(-row / 2, row / 2, 9) for v in (-deep / 2, 0, deep / 2)])
        C, Tt, Nn = (np.array([x[k] for x in tried]) for k in range(3))
        boxes = (C[:, None] + Tt[:, None] * uv[None, :, :1] + Nn[:, None] * uv[None, :, 1:]).reshape(-1, 2)
        clear = np.min([self.edge_fields(boxes, o)["beyond"].reshape(len(tried), -1).min(1) for o in self.digs], 0)
        tried = [(float(b), *x) for b, x in zip(clear, tried)]
        ok = [x for x in tried if x[0] >= YARD_OUT - 1.0]
        _, c, t, n = ok[0] if ok else max(tried, key=lambda x: x[0])
        u = -row / 2
        for p in piles:
            p["front"] = c - n * back / 2 + t * (u + p["e"] * p["r"])      # where the sign goes, off this
            p["c"], p["t"], p["n"] = p["front"] + n * back, t, n
            u += 2 * p["e"] * p["r"] + gap
        self.yard = piles
        return [c + t * su * (row / 2 + 2.0) + n * sv * (deep / 2 + 2.0) for su in (-1, 1) for sv in (-1, 1)]

    def others_clear(self, dig, P, need):
        ok = np.ones(len(P), bool)
        for o in self.digs:
            if o is not dig:
                ok &= clear_of(P, o, need)
        return ok

    def plan_runs(self):
        """Excavator track lines; where plates and the walkway cross (the spoil has gaps there)."""
        rng = self.rng
        gauge, tw = self.track_size()
        for d in self.digs:
            d.gaps = []
            d.track_c = 0.45 + tw / 2 + rng.uniform(0.0, 0.25)
        kinds = [k for k in ("plates", "walkway") if k in self.want]
        if not kinds:
            return
        # one crossing per CROSS_EVERY m of open trench, shared out over the runs by their open length
        # (the longest gets the first), plates and walkways by turns, evenly along each run
        spans = []
        for d in self.digs:
            lo = d.ramp * (1 - d.ramp_out) + 0.5 if d.free[0] else 1.0       # off the end ramps and junctions
            hi = d.length - (d.ramp * (1 - d.ramp_out) + 0.5 if d.free[1] else 1.0)
            if d.fill:                                                       # and off the fill and its face
                gone = d.fill[1] + fill_face(self.a) + 0.5
                lo, hi = (max(lo, gone), hi) if d.fill[0] == 0 else (lo, min(hi, d.length - gone))
            if hi - lo >= 1.0:
                spans.append((d, lo, hi))
        total = sum(hi - lo for _, lo, hi in spans)
        if not spans:
            return
        n_all = max(len(kinds) if total >= 6.0 else 1, round(total / CROSS_EVERY))   # one of each kind at least
        n_all = min(n_all, sum(CROSS_MOST[k] for k in kinds))
        # each goes where it saves the longest walk round: over the ground (a coarse grid, the
        # trenches cut out of it, the crossings already placed laid back over), from one landing
        # to the other. So they join up ground the trenches cut off, not pockets that lead nowhere.
        walk = WalkGrid(self.digs)
        made = {k: 0 for k in kinds}
        for turn in range(n_all):
            by_turn = kinds[turn % len(kinds):] + kinds[:turn % len(kinds)]
            kind = next((k for k in by_turn if made[k] < CROSS_MOST[k]), None)   # by turns, while any left
            if kind is None:
                break
            plates_n = rng.choice(PLATES) if kind == "plates" else 0
            sizes = [PLATE_L * plates_n / 2] + ([PLATE_L / 2] if plates_n > 1 else []) if kind == "plates" else [0.45]
            best = None
            for half_along in sizes:                         # too tight for them all: just the one plate
                for d, lo, hi in spans:
                    for s in np.arange(lo + half_along, hi - half_along + 1e-9, 0.75):
                        if any(c[1] is d and abs(c[2] - s) < c[4] + half_along + 1.5 for c in self.crossings):
                            continue
                        i = int(np.argmin(np.abs(d.s - s)))
                        top = max(d.tops[1][i], d.tops[-1][i])
                        half_across = max(1.5 if kind == "plates" else 1.2, top + (0.8 if kind == "plates" else 0.6))
                        corners = [d.centre[i] + d.tangent[i] * u + d.normal[i] * v
                                   for u in (-half_along, half_along) for v in (-half_across, half_across)]
                        if not self.others_clear(d, corners, 0.3).all():
                            continue
                        land = [d.centre[i] + d.normal[i] * side * (half_across + 0.6) for side in (-1, 1)]
                        saved = walk.dist(*land) - 2 * half_across + rng.uniform(0, 0.5)
                        if best is None or saved > best[0]:
                            best = (saved, d, s, i, half_across, half_along)
                if best:
                    break
            if best is None:
                continue
            saved, d, s, i, half_across, half_along = best
            if made[kind] and saved < 4.0:                  # nothing left worth bridging
                continue
            made[kind] += 1
            self.crossings.append((kind, d, s, half_across, half_along))
            d.gaps.append((s, half_along + 0.7))
            walk.lay(d.centre[i], d.tangent[i], half_along, half_across + 0.6)

    def plan_ground(self, grid, H, heap, beyond, cut, per):
        """Ground changes (returns the new outside surface) and where every object goes."""
        a, rng, P = self.a, self.rng, grid.P
        self.grid, self.lo, self.hi = grid, grid.lo, grid.hi
        Hs = H + heap
        N = len(P)
        self.clear_f, self.track_f, self.bed_f = np.zeros(N), np.zeros(N), np.zeros(N)
        gauge, tw = self.track_size()
        # excavator tracks on the work side: shoe-wide ruts with grouser grooves, a little soil pushed up
        if "tracks" in self.want and not self.quick:
            dz = np.zeros(N)
            d0 = 0.025 + 0.03 * a.mess
            for k, (d, (sel, f)) in enumerate(zip(self.digs, per)):
                if d.length < 2.5:
                    continue
                # only the work-side strip they can reach (FBM_MAX bounds the ragged edge's noise)
                reach = d.track_c + gauge + tw / 2 + 0.8 + 0.6 * FBM_MAX
                m = ((f["side"] == d.work) & (f["along"] > 0.2) & (f["along"] < d.length - 0.2) & (f["beyond"] < reach)
                     & (beyond[sel] > 0.1) & (heap[sel] < 0.08))
                sel, f = sel[m], {key: v[m] for key, v in f.items()}
                along, q = f["along"], f["beyond"]
                line = np.c_[along * 0.25, np.full(len(sel), 31.0 + 7 * k), np.zeros(len(sel))]
                wob = 0.12 * self.fbm(line, 2, 1.0) + 0.3 * self.fbm(line * 0.35, 2, 4.0)   # it shuffles, re-tracks
                on = (f["side"] == d.work) * smoothstep(0.2, 0.9, along) * smoothstep(d.length - 0.2, d.length - 0.9, along)
                on *= smoothstep(0.1, 0.4, beyond[sel]) * smoothstep(0.08, 0.02, heap[sel])
                there = on * smoothstep(-0.45, 0.0, self.fbm(line * 0.6, 2, 9.0))       # gaps where it drove elsewhere
                # the whole work strip is flattened and scuffed, not just under the shoes: ragged at its edge
                edge = d.track_c + gauge + tw / 2 + 0.5 + 0.6 * self.fbm(np.c_[P[sel] * 0.9, np.full(len(sel), 5.0 + k)], 3, 13.0)
                strip = on * smoothstep(edge + 0.3, edge - 0.4, q) * (0.35 + 0.65 * there)
                strip *= np.clip(0.6 + 0.7 * self.fbm(np.c_[P[sel] * 2.5, np.full(len(sel), 9.0 + k)], 2, 21.0), 0, 1)
                self.track_f[sel] = np.maximum(self.track_f[sel], 0.6 * strip)
                for cb in (d.track_c, d.track_c + gauge):
                    qq = np.abs(q - cb - wob)
                    prof = smoothstep(tw / 2 + 0.04, tw / 2 - 0.02, qq)
                    grouser = smoothstep(0.55, 0.9, 0.5 + 0.5 * np.cos(2 * math.pi * along / 0.2)) * prof
                    berm = np.exp(-((qq - tw / 2 - 0.06) / 0.05) ** 2) * (1 - prof)
                    z = there * (-(d0 * prof + 0.012 * grouser) + 0.012 * berm)
                    cur = dz[sel]
                    dz[sel] = np.where(np.abs(z) > np.abs(cur), z, cur)
                    self.track_f[sel] = np.maximum(self.track_f[sel], there * prof)
            Hs = Hs + dz
        # plates and walkway: a bearing each side, levelled to a plane - the deck rides up onto the low
        # spoil on one side if it has to, never steeper than MAX_DECK_SLOPE
        for ci, c in enumerate(self.crossings):
            kind, d, s, half_across, half_along = c
            sel, f = per[self.digs.index(d)]
            foot = (np.abs(f["along"] - s) <= half_along + 0.05) & (f["l"] <= half_across + 0.05)
            bear = foot & (beyond[sel] > 0.05)
            if not bear.any():
                continue
            zs = {sd: float(np.percentile(Hs[sel][bear & (f["side"] == sd)], 70))
                  for sd in (1, -1) if (bear & (f["side"] == sd)).any()}
            z1, z0 = zs.get(1, zs.get(-1)), zs.get(-1, zs.get(1))
            slope = float(np.clip((z1 - z0) / (2 * half_across), -MAX_DECK_SLOPE, MAX_DECK_SLOPE))
            pz = (z1 + z0) / 2
            idx = sel[bear]
            Hs[idx] = np.minimum(Hs[idx], pz + slope * (f["l"] * f["side"])[bear] - 0.004)
            near = sel[(np.abs(f["along"] - s) <= half_along + 0.3) & (f["l"] <= half_across + 0.3)]
            self.clear_f[near] = 1.0
            self.crossings[ci] = c + (pz, slope)
        # spots on the work side clear of trenches, heaps, crossings and each other
        taken = []
        for c in self.crossings:
            kind, d, s, half_across, half_along = c[:5]
            i = int(np.argmin(np.abs(d.s - s)))
            for w in (-1, 1):
                taken.append((d.centre[i] + d.normal[i] * w * half_across * 0.7, math.hypot(half_along, half_across * 0.5) + 0.3))

        def spot(d, s, out, half_along, half_across, avoid=0.4):
            i = int(np.argmin(np.abs(d.s - s)))
            c = d.centre[i] + d.normal[i] * d.work * (d.tops[d.work][i] + out + half_across)
            t = d.tangent[i]
            corners = np.array([c + t * u + d.normal[i] * v for u in (-half_along, 0, half_along)
                                for v in (-half_across, 0, half_across)])
            if not grid.contains(corners, 0.3).all():
                return None
            if (grid.sample(beyond, corners) < avoid).any() or (grid.sample(heap, corners) > 0.05).any():
                return None
            r = math.hypot(half_along, half_across)
            if any(np.linalg.norm(c - tc) < r + tr + 0.3 for tc, tr in taken):
                return None
            if any(cr[1] is d and abs(cr[2] - s) < half_along + cr[4] + 0.8 for cr in self.crossings):
                return None
            taken.append((c, r))
            return c, t

        def anywhere(half_along, half_across):
            """Clear ground anywhere on the site, as close to the trench as allowed."""
            r, tries = math.hypot(half_along, half_across), 400
            draws = np.array([(rng.random(), rng.random(), rng.uniform(0, math.pi)) for _ in range(tries)])
            C = grid.lo + draws[:, :2] * (grid.hi - grid.lo)
            T = np.c_[np.cos(draws[:, 2]), np.sin(draws[:, 2])]
            Nn = np.c_[-T[:, 1], T[:, 0]]
            uv = np.array([(u, v) for u in (-half_along, 0, half_along) for v in (-half_across, 0, half_across)])
            corners = (C[:, None] + T[:, None] * uv[None, :, :1] + Nn[:, None] * uv[None, :, 1:]).reshape(-1, 2)
            b = grid.sample(beyond, corners).reshape(tries, -1)
            ok = (grid.contains(corners, 0.3).reshape(tries, -1).all(1) & (b >= 0.6).all(1)
                  & (grid.sample(heap, corners).reshape(tries, -1) <= 0.05).all(1)
                  & (grid.sample(self.fill_f, corners).reshape(tries, -1) < 0.1).all(1))   # not on fresh fill
            for tc, tr in taken:
                ok &= np.linalg.norm(C - tc, axis=1) >= r + tr + 0.3
            if not ok.any():
                return None
            k = int(np.flatnonzero(ok)[np.argmin(b.min(1)[ok])])
            taken.append((C[k], r))
            return C[k], T[k]

        def place(half_along, half_across, out, tries=60):
            for _ in range(tries):
                d = self.digs[0] if len(self.digs) == 1 else rng.choices(self.digs, weights=[x.length for x in self.digs])[0]
                got = spot(d, rng.uniform(0.1, 0.9) * d.length, out, half_along, half_across)
                if got:
                    return d, got
            got = anywhere(half_along, half_across)
            return (None, got) if got else (None, None)

        if "profiles" in self.want:
            for d in self.digs:
                tips = []
                for e in (0, 1):
                    if not d.free[e] or (d.fill and d.fill[0] == e):   # a filled end's boards have moved on
                        continue
                    i = 0 if e == 0 else len(d.s) - 1
                    sgn = -1 if e == 0 else 1
                    p = d.centre[i] + d.tangent[i] * sgn * (d.end_top(e) + 1.0)
                    if grid.contains(p[None], 0.9).all() and self.others_clear(d, [p], 1.0).all() \
                            and not any(np.linalg.norm(p - tc) < tr + 0.8 for tc, tr in taken):
                        self.boards.append((p, d.tangent[i]))
                        tips.append(p)
                        taken.append((p, 0.8))
                chord = d.centre[-1] - d.centre[0]
                if len(tips) == 2 and np.linalg.norm(chord) > 2:
                    cn = np.array([-chord[1], chord[0]]) / np.linalg.norm(chord)
                    if np.abs((d.centre - d.centre[0]) @ cn).max() < 0.15:   # a straight run
                        self.strings.append(tuple(tips))
        # the pump at a free end of the longest run with one; the puddle it draws from
        if "pump" in self.want:
            ends = [(d, e) for d in sorted(self.digs, key=lambda d: -d.length) for e in (0, 1)
                    if d.free[e] and not (d.fill and d.fill[0] == e) and self.ahead != (d, e)]
            H = self.scene_h if self.scene_h is not None else np.zeros(N)
            lift = lambda Q: grid.sample(H, np.atleast_2d(Q))       # the scene's height at plan points
            if H.any():                                      # water runs to the lowest end of a sloping site
                ends.sort(key=lambda de: float(de[0].floor[0 if de[1] == 0 else -1]
                                               + lift(de[0].centre[0 if de[1] == 0 else -1])[0]))
            for d, e in ends:
                inner = d.ramp * (1 - d.ramp_out)
                s_p = (inner + rng.uniform(0.6, 1.4)) if e == 0 else (d.length - inner - rng.uniform(0.6, 1.4))
                sgn = -1 if e == 0 else 1
                i = 0 if e == 0 else len(d.s) - 1
                pp = d.centre[i] + d.tangent[i] * sgn * (d.end_top(e) + 0.5) + d.normal[i] * d.work * 1.5
                if not grid.contains(pp[None], 0.6).all() or not self.others_clear(d, [pp], 0.8).all() \
                        or any(np.linalg.norm(pp - tc) < tr + 0.5 for tc, tr in taken):
                    continue
                # the water fills the trench from its lowest spot by the pump the way water does: the
                # lowest connected cells first, the level rising over any sill, until it covers its area
                # (or gets as deep as it goes), into whatever runs it reaches
                i_c = int(np.argmin(np.abs(d.s - s_p)))
                T = cut + H                                       # the floor's true height
                cand = (beyond < 0) & (np.linalg.norm(grid.P - d.centre[i_c], axis=1) < PUDDLE_REACH)
                start = np.nonzero(cand & (np.linalg.norm(grid.P - d.centre[i_c], axis=1) < 1.5))[0]
                if not len(start):
                    continue
                seed = int(start[np.argmin(T[start])])
                area = rng.uniform(*PUDDLE_AREA) / grid.res ** 2  # cells
                m = np.zeros(N, bool)
                rising, level = [(T[seed], seed)], -np.inf
                m[seed] = True
                count = 0
                while rising and count < area:
                    h, c = heapq.heappop(rising)
                    if max(level, h) - T[seed] > PUDDLE_DEEPEST:
                        break
                    level = max(level, h)
                    count += 1
                    cy, cx = divmod(c, grid.nx)
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        y2, x2 = cy + dy, cx + dx
                        if 0 <= y2 < grid.ny and 0 <= x2 < grid.nx:
                            n2 = y2 * grid.nx + x2
                            if cand[n2] and not m[n2]:
                                m[n2] = True
                                heapq.heappush(rising, (T[n2], n2))
                for h, c in rising:                               # queued but never reached: still dry
                    m[c] = False
                wz = level + rng.uniform(0.01, 0.03)              # just over the last it filled

                def flood(wz, seed=seed, cand=cand, T=T):
                    """Every floor cell under wz the water can reach from the seed, and whether it would
                    run on past PUDDLE_REACH."""
                    reg = np.zeros(N, bool)
                    reg[seed] = True
                    todo, spills = deque([seed]), False
                    while todo:
                        cy, cx = divmod(todo.popleft(), grid.nx)
                        for y2, x2 in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)):
                            if 0 <= y2 < grid.ny and 0 <= x2 < grid.nx:
                                n2 = y2 * grid.nx + x2
                                if reg[n2] or T[n2] >= wz:
                                    continue
                                if not cand[n2]:
                                    spills |= beyond[n2] < 0
                                    continue
                                reg[n2] = True
                                todo.append(n2)
                    return reg, spills
                # a level surface stops only where the floor rises through it: water over a sill fills
                # the hollow behind it too (else the sheet ends in a cliff over lower floor)
                m, spills = flood(wz)
                while spills and wz > T[seed] + 0.02:              # too far to fill: a little less water
                    wz -= 0.01
                    m, spills = flood(wz)
                # the strainer goes in the deep water nearest the pump
                deep = np.nonzero(m & (wz - T > 0.6 * (wz - T[seed])))[0]
                strainer = grid.P[deep[np.argmin(np.linalg.norm(grid.P[deep] - pp, axis=1))]]
                # edges tucked under the floor round it (not out over a hollow past a sill it never crossed)
                m |= plan.dilate(m.reshape(grid.ny, grid.nx), 3).ravel() & (beyond < 0.1) & (T >= wz)
                # z: the water's level as built on the flat (the build lifts it by `shift`, all of it)
                self.puddle = {"cells": np.nonzero(m)[0], "z": wz - float(H[seed]), "shift": float(H[seed]),
                               "dig": d, "s": s_p}
                self.pump = {"pos": pp, "dir": d.tangent[i] * sgn, "dig": d, "s_p": s_p, "end": e, "strainer": strainer}
                taken.append((pp, 0.8))
                self.clear_f[grid.within(pp, 0.7)] = 1.0
                break
        kit = bool(self.simready) and "kit" in self.want

        def put(asset, xy, yaw, dz=0.0):
            xy = np.asarray(xy, float)
            if dz == 0.0:                                  # on the ground: shuffled clear of what is already there
                r = REF_SIZE.get(asset, (0.3,))[0]
                for _ in range(8):                         # (shoulder to shoulder is fine: only overlaps move)
                    hit = [(q, REF_SIZE.get(o, (0.3,))[0]) for o, q, _, oz in self.ref_plan
                           if oz == 0.0 and np.linalg.norm(q - xy) < r + REF_SIZE.get(o, (0.3,))[0] - 0.01]
                    if not hit:
                        break
                    q, ro = hit[0]
                    gap = float(np.linalg.norm(xy - q))
                    away = (xy - q) / gap if gap > 1e-6 else np.array([1.0, 0.0])
                    xy = q + away * (r + ro + 0.01)
            self.ref_plan.append((asset, xy, float(yaw), dz))
            self.clear_f[grid.within(xy, REF_SIZE.get(asset, (0.3,))[0] + 0.1)] = 1.0

        def near(d, s, half_along, half_across, out):
            """Room on d's work side as close to s as there is, else clear ground close to a trench."""
            for ds in np.arange(0.0, d.length, 0.75):
                for ss in (s + ds, s - ds):
                    if 0.0 <= ss <= d.length:
                        got = spot(d, ss, out, half_along, half_across)
                        if got:
                            return got
            return anywhere(half_along, half_across)

        # the materials yard (plan_yard): truck-tipped piles, a second smaller load dumped against the
        # first, lumpy, a loader's bite out of the face towards the trench, spill round the toe. Each is
        # scaled to hold exactly the volume its sign says.
        cell = grid.res ** 2
        for k, y in enumerate(self.yard):
            c, t, n, r, e = y["c"], y["t"], y["n"], y["r"], y["e"]
            rel = P - c
            near_ = (np.abs(rel @ t) < e * r * 1.6 + 1.0) & (np.abs(rel @ n) < r * 1.6 + 1.0)
            idx = np.nonzero(near_)[0]
            q = rel[idx]
            wob = self.fbm(np.c_[P[idx] * 0.9, np.full(len(idx), 71.0 + k)], 2, 3.0)
            hb = np.zeros(len(idx))
            off = t * rng.uniform(-0.45, 0.45) * e * r + n * rng.uniform(0.25, 0.45) * r
            for cc, sc, hh in ((np.zeros(2), 1.0, 1.0), (off, 0.6, 0.65)):
                u, v = (q - cc) @ t / (e * r * sc), (q - cc) @ n / (r * sc)
                b = np.clip(1 - np.hypot(u, v) * (1 + 0.14 * wob), 0, 1)
                hb = np.maximum(hb, y["h"] * hh * (0.25 * b * b * (3 - 2 * b) + 0.75 * b ** 1.1))
            bite = q + n * r * 0.75 - t * rng.uniform(-0.3, 0.3) * e * r
            hb *= 1 - 0.55 * smoothstep(0.75 * r, 0.3 * r, np.linalg.norm(bite, axis=1))
            hb *= 1 + 0.12 * self.fbm(np.c_[P[idx] * (2.5 if y["kind"] == "gravel" else 1.6), np.zeros(len(idx))], 3, 91.0 + k)
            hb = np.maximum(hb, 0) * y["vol"] / max(float(hb.sum()) * cell, 1e-6)
            Hs[idx] += hb
            rho = np.hypot(q @ t / (e * r), q @ n / r)
            spill = np.maximum(smoothstep(1.35, 1.0, rho + 0.25 * wob) * 0.85, (hb > 0.01) * 1.0)
            f = self.pile_f.setdefault(y["kind"], np.zeros(N))
            f[idx] = np.maximum(f[idx], spill)
            self.clear_f[idx] = np.maximum(self.clear_f[idx], spill)
            y["top"] = float(hb.max())
            self.piles.append((c, e * r))
            taken.append((c, e * r + 0.6))
        for f in self.pile_f.values():
            self.bed_f = np.maximum(self.bed_f, f)

        # work fronts: one laydown per FRONT_EVERY m of trench, evenly along the runs, each beside the
        # stretch it serves: pipe stock, the fittings pallet past its end, water before it, and the
        # gear that goes with them
        total = sum(d.length for d in self.digs)
        fronts = []
        for k in range(max(1, round(total / FRONT_EVERY))):
            at = (k + 0.5) / max(1, round(total / FRONT_EVERY)) * total
            for d in self.digs:
                if at <= d.length:
                    fronts.append((d, at))
                    break
                at -= d.length
        n1 = 4 if a.pipe_diameter < 0.2 else 3
        half_w = (n1 * (a.pipe_diameter + 0.012)) / 2 + 0.15
        pick = lambda kind, fit=9.0: rng.choice([v for v, (r, _) in KIT[kind].items() if r <= fit])
        aside = lambda: rng.choice((-1, 1)) * rng.uniform(*GEAR_OFF)
        for k, (d, s) in enumerate(fronts):
            out = self.work_out(d) + 0.7
            if "stockpile" in self.want:                   # pipe lengths on dunnage
                got = near(d, s, 3.25, half_w, out)
                if got:
                    c, t = got
                    n = np.array([-t[1], t[0]])
                    self.stocks.append((c, t, n1))
                    idx = grid.within(c, math.hypot(3.35, half_w + 0.15))
                    rel = P[idx] - c
                    self.clear_f[idx[(np.abs(rel @ t) < 3.35) & (np.abs(rel @ n) < half_w + 0.15)]] = 1.0
                    if kit and rng.random() < 0.6:         # a drum or a pail or two left at one end
                        end = rng.choice((-1, 1))
                        for _ in range(rng.choice((1, 1, 2))):
                            kind = rng.choice(("drum", "pail", "pail"))
                            put(pick(kind), c + t * end * rng.uniform(3.6, 4.1) + n * rng.uniform(-0.5, 0.5),
                                rng.uniform(0, 360))
            if "fittings" in self.want:                    # bends, tees and couplers on a pallet
                got = near(d, s + aside(), 0.6, 0.5, out)
                if got:
                    c, t = got
                    self.pallets.append(got)
                    self.clear_f[grid.within(c, 0.8)] = 1.0
                    if kit:                                # pipe cement, primer, solvent dumped round it
                        for _ in range(rng.randint(1, 3)):
                            ang, rr = rng.uniform(0, 2 * math.pi), rng.uniform(0.85, 1.05)
                            put(pick(rng.choice(("pail", "tin", "tin"))), c + rr * np.array([math.cos(ang), math.sin(ang)]),
                                rng.uniform(0, 360))
            if kit:
                gear = [g for g, p in GEAR if rng.random() < p]
                rng.shuffle(gear)
                for g in gear:
                    self.gear(g, near(d, s + aside(), GEAR_HALF, GEAR_HALF, out + rng.uniform(0.0, 1.2)), put, pick, rng)
        # offset pegs on the work side: one round offset from the centre line per run (clear of the
        # tracks, so they survive the dig), at every PEG_EVERY m of chainage and the ends
        if "pegs" in self.want:
            for d in self.digs:
                off = math.ceil((float(d.tops[d.work].max()) + self.work_out(d)) * 2) / 2
                for s in sorted(set(np.arange(0.0, d.length - 1.0, PEG_EVERY).tolist()) | {d.length}):
                    i = int(np.argmin(np.abs(d.s - s)))
                    p = d.centre[i] + d.normal[i] * d.work * off
                    if grid.contains(p[None], 0.3).all() and self.others_clear(d, [p], 0.6).all() \
                            and grid.sample(heap, p[None])[0] < 0.05 \
                            and not any(np.linalg.norm(p - tc) < tr + 0.2 for tc, tr in taken):
                        self.pegs.append((p, d.tangent[i] * 1.0, -d.normal[i] * d.work,
                                          {"ch": float(self.chain(d, s)), "off": off, "cut": float(-d.floor[i])}))
                        taken.append((p, 0.35))
            self.plan_stakeout(grid, heap, taken)
        if "ladder" in self.want and a.shape == "trench" and a.depth >= LADDER_DEPTH:
            self.plan_ladders(grid, heap, taken)
        if "barrier" in self.want:
            self.plan_barrier(grid, heap, beyond, taken)
        self.churn_f = np.zeros(N)
        if kit and self.pump:                              # fuel for the pump
            pp, dv = self.pump["pos"], self.pump["dir"]
            nv = np.array([-dv[1], dv[0]])
            side = rng.choice((-1, 1))
            for j in range(rng.randint(1, 3)):
                put(rng.choice(list(KIT["jerrican"])), pp + nv * side * rng.uniform(0.5, 0.75) + dv * rng.uniform(-0.4, 0.3),
                    rng.uniform(0, 360))
        Hs = self.foot_traffic(grid, Hs, beyond)
        self.paths = 0
        if "machines" in self.want and not self.quick:     # last to draw on rng, so a plan can leave it out
            Hs, self.churn_f = self.drive(grid, Hs, beyond, heap, taken)
        self.churn_f = np.maximum(self.churn_f, self.muck_f)
        self.churn_f = np.maximum(self.churn_f, 0.45 * self.fill_f)    # the fill tracked over as it went in
        self.track_f = np.maximum(self.track_f, self.churn_f)
        return Hs

    def choose_ahead(self):
        """The free end the dig carries on from (open, not backfilled), its line straight on clear of
        the other runs for STAKE_AHEAD m: (dig, end) or None. The grid has to reach it, so this is
        chosen before the grid is laid out (bounds: ahead_reach)."""
        self.ahead = None
        if "pegs" not in self.want:
            return
        reach = STAKE_AT[-1] + 1.5
        for d in sorted(self.digs, key=lambda d: -d.length):
            for e in (1, 0):
                if not d.free[e] or (d.fill and d.fill[0] == e):
                    continue
                i = 0 if e == 0 else len(d.s) - 1
                t = d.tangent[i] * (-1 if e == 0 else 1)
                line = d.centre[i] + t * (d.end_top(e) + np.linspace(0.5, reach, 12))[:, None]
                if self.others_clear(d, line, 2.0).all():
                    self.ahead = (d, e)
                    return

    def ahead_reach(self):
        """Plan points the grid must cover for the stakeout ahead (none without one)."""
        if not self.ahead:
            return []
        d, e = self.ahead
        i = 0 if e == 0 else len(d.s) - 1
        t = d.tangent[i] * (-1 if e == 0 else 1)
        far = d.centre[i] + t * (d.end_top(e) + STAKE_AT[-1] + 1.5)
        return [far + d.normal[i] * 1.5, far - d.normal[i] * 1.5]

    def chain(self, d, s):
        """Chainage (m) of a point s along run d: from its start, or from its far end when the dig
        carries on past its start (so it counts up towards the stakeout)."""
        ahead = getattr(self, "ahead", None)
        return d.length - s if ahead and ahead[0] is d and ahead[1] == 0 else s

    def plan_stakeout(self, grid, heap, taken):
        """The line the dig will carry on along, set out ahead of it: a hub peg on the centre line with
        a lath stake beside it at each STAKE_AT m past the end's lip, numbered on by chainage."""
        self.stakes = []
        if not getattr(self, "ahead", None):
            return
        d, e = self.ahead
        i = 0 if e == 0 else len(d.s) - 1
        sgn = -1 if e == 0 else 1
        t = d.tangent[i] * sgn
        for k, ahead in enumerate(STAKE_AT):
            p = d.centre[i] + t * (d.end_top(e) + ahead)
            if not grid.contains(p[None], 0.4).all() or grid.sample(heap, p[None])[0] > 0.05 \
                    or any(np.linalg.norm(p - tc) < tr + 0.2 for tc, tr in taken):
                break                                       # something in the way: no further set out
            self.stakes.append((p, t, {"ch": float(d.length + d.end_top(e) + ahead)}))
            taken.append((p, 0.3))

    def plan_ladders(self, grid, heap, taken):
        """Access ladders where the crew climbs out: one on a site, two once there is LADDER_TWO m of
        trench (on the two longest runs, or spread along a single one), leaning on the work-side wall,
        clear of the plates, walkway, pump and run ends."""
        rng = random.Random(self.a.seed * 1009 + 7)        # its own draws: the rest of the site stays put
        total = sum(d.length for d in self.digs)
        left = 2 if total >= LADDER_TWO else 1
        long_runs = [d for d in self.digs if d.length >= 3.0]
        # where it may stand: a metre clear of the crossings and ends; if nowhere is, right up beside them
        for d, clear in [(d, c) for c in (1.0, 0.25) for d in sorted(self.digs, key=lambda d: -d.length)]:
            if d.length < 3.0 or left <= 0 or (clear < 1.0 and self.ladders):
                continue
            inner = [d.ramp * (1 - d.ramp_out) + clear - 0.2 if d.free[e] else clear - 0.2 for e in (0, 1)]
            if d.fill:                                       # past the toe of the fill's face
                inner[d.fill[0]] = d.fill[1] + fill_face(self.a) + clear - 0.2
            ok = []                                          # where along the run one can stand
            for s in np.arange(inner[0], d.length - inner[1], 0.25):
                if any(c[1] is d and abs(c[2] - s) < c[4] + clear for c in self.crossings):
                    continue
                if self.pump and self.pump["dig"] is d and abs(self.pump["s_p"] - s) < 3.0:
                    continue
                i = int(np.argmin(np.abs(d.s - s)))
                top = d.centre[i] + d.normal[i] * d.work * (d.tops[d.work][i] + 0.3)
                # (gear and stock stand work_out + 0.7 m back from the lip: never in its way)
                if grid.contains(top[None], 0.3).all() and self.others_clear(d, [top], 0.5).all() \
                        and grid.sample(heap, top[None])[0] <= 0.05:
                    ok.append((float(s), top))
            n = left if len(long_runs) == 1 else 1           # one a run, unless it is the only one
            mine = []
            for k in range(n):                               # evenly along it, else the nearest clear spot
                want = (k + 0.5) / n * d.length + rng.uniform(-1.5, 1.5)
                free = [(s, top) for s, top in ok if all(abs(s - m) > d.length / (2 * n) for m in mine)]
                if free:
                    s, top = min(free, key=lambda st: abs(st[0] - want))
                    mine.append(s)
                    self.ladders.append((d, s))
                    taken.append((top, 0.5))
                    left -= 1

    def plan_barrier(self, grid, heap, beyond, taken):
        """Barrier tape on pigtail posts, on a line round the open runs and their spoil (BARRIER_OUT m
        off the lip, BARRIER_SPOIL past the heap's toe, out round the profile boards and the pump).
        It stops either side of the plates and walkway and wherever gear stands in its way; now and
        then a loop is left open for a way in, or a span of tape has snapped."""
        rng = random.Random(self.rng.random())
        res, ny, nx = grid.res, grid.ny, grid.nx
        cells = lambda m: max(int(round(m / res)), 1)
        inside = (beyond < BARRIER_OUT) | plan.dilate((heap > 0.03).reshape(ny, nx), cells(BARRIER_SPOIL)).ravel()
        if self.fill_f is not None and self.fill_f.any():      # and round the fresh fill, not along it
            inside |= plan.dilate((self.fill_f > 0.3).reshape(ny, nx), cells(BARRIER_OUT)).ravel()
        for p, _ in self.boards:
            inside[grid.within(p, 1.2)] = True
        if self.pump:
            inside[grid.within(self.pump["pos"], 1.3)] = True
        F = box_blur(inside.reshape(ny, nx).astype(float), cells(0.3))
        block = plan.dilate((self.clear_f > 0.5).reshape(ny, nx), cells(0.25))
        pegs = np.array([pg[0] for pg in self.pegs]).reshape(-1, 2)

        def on_block(Q):
            i = np.clip(np.round((Q[:, 0] - grid.lo[0]) / res).astype(int), 0, nx - 1)
            j = np.clip(np.round((Q[:, 1] - grid.lo[1]) / res).astype(int), 0, ny - 1)
            return block[j, i]

        def posts(Q):
            """Greedy along the line: each span as long as it may be without cutting a corner."""
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
            idx, i = [0], 0
            while i < len(Q) - 1:
                span, best = rng.uniform(*BARRIER_SPAN), i + 1
                for j in range(i + 2, len(Q)):
                    if s[j] - s[i] > span:
                        break
                    c = Q[j] - Q[i]
                    cn = np.array([-c[1], c[0]]) / (np.linalg.norm(c) + 1e-9)
                    if np.abs((Q[i:j + 1] - Q[i]) @ cn).max() > BARRIER_CHORD:
                        break
                    best = j
                if s[-1] - s[best] < 0.8 and best < len(Q) - 1:   # no stub of a span at the end
                    best = len(Q) - 1 if s[-1] - s[i] <= BARRIER_SPAN[1] + 0.3 else best
                while best > i + 1 and best < len(Q) - 1 and len(pegs) \
                        and np.linalg.norm(pegs - Q[best], axis=1).min() < 0.3:
                    best -= 1                              # not on top of a peg
                idx.append(best)
                i = best
            return Q[idx]

        for loop in contours(F.reshape(ny, nx), 0.5):
            Q = grid.lo + loop * res
            k = max(int(round(0.2 / res)), 1)              # smooth the cell steps out, then even spacing
            Q = np.mean([np.roll(Q, d, axis=0) for d in range(-k, k + 1)], axis=0)
            Q = resample(np.vstack([Q, Q[:1]]), 0.1)[:-1]
            ok = grid.contains(Q, 0.4) & ~on_block(Q)
            if ok.all():
                Q = np.roll(Q, -rng.randrange(len(Q)), axis=0)
                pieces = [(np.vstack([Q, Q[:1]]), True)]
            else:
                shift = -int(np.flatnonzero(~ok)[0])       # start at a break, so no piece wraps round
                Q, ok = np.roll(Q, shift, axis=0), np.roll(ok, shift)
                edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
                pieces = [(Q[a:b], False) for a, b in zip(edges[::2], edges[1::2])]
            for Q, closed in pieces:
                if len(Q) < 2 or np.linalg.norm(np.diff(Q, axis=0), axis=1).sum() < 2.5:
                    continue
                Pp = posts(Q)
                if closed:
                    Pp[-1] = Pp[0]
                    if len(Pp) > 6 and rng.random() < BARRIER_OPEN:   # left open: a way in
                        k = rng.randrange(len(Pp) - 1)
                        Pp, closed = np.vstack([Pp[k + 1:-1], Pp[:k + 1]]), False
                if len(Pp) < 2:
                    continue
                snapped = [k for k in range(len(Pp) - 1) if rng.random() < BARRIER_SNAPPED][:1]
                self.barrier.append({"posts": Pp, "closed": closed, "snapped": snapped})
                taken.extend((p, 0.2) for p in Pp)

    def gear(self, kind, got, put, pick, rng):
        """One lot of kit on a laydown patch got = (c, t): water, empty pallets, drums, a crate or
        cartons, each a different variant and set down a bit differently."""
        if not got:
            return
        c, t = got
        yaw = math.degrees(math.atan2(t[1], t[0])) + rng.choice((0, 90)) + rng.uniform(-12, 12)
        X = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw))])
        Y = np.array([-X[1], X[0]])
        jig = lambda e: c + X * rng.uniform(-e, e) + Y * rng.uniform(-e, e)
        if kind == "ibc":                                  # water for compacting the backfill
            put(pick("ibc"), c, yaw)
        elif kind == "empties":                            # waiting for collection, mostly one sort
            base, z = pick("pallet"), 0.0
            for _ in range(rng.randint(1, 6)):
                v = base if rng.random() < 0.8 else pick("pallet")
                put(v, jig(0.06), yaw + rng.uniform(-8, 8), z)
                z += REF_SIZE[v][1]
        elif kind == "drums" and rng.random() < 0.5:       # small drums on a drum pallet, not always full
            dp = pick("drumpallet")
            put(dp, c, yaw)
            drum = pick("drum", DRUM_ON_PALLET)
            spots = [(u, v) for u in (-0.3, 0.3) for v in (-0.3, 0.3)]
            rng.shuffle(spots)
            for u, v in spots[:rng.randint(1, 4)]:
                dr = drum if rng.random() < 0.75 else pick("drum", DRUM_ON_PALLET)
                put(dr, c + X * (u + rng.uniform(-0.03, 0.03)) + Y * (v + rng.uniform(-0.03, 0.03)),
                    rng.uniform(0, 360), REF_SIZE[dp][1])
        elif kind == "drums":                              # big ones stood on the ground, shoulder to shoulder
            drum = pick("drum")
            r, m = REF_SIZE[drum][0], rng.randint(1, 3)
            ring = 0.0 if m == 1 else r * 1.02 / math.sin(math.pi / m)
            a0 = rng.uniform(0, 2 * math.pi)
            for j in range(m):
                q = a0 + 2 * math.pi * j / m
                put(drum, c + ring * np.array([math.cos(q), math.sin(q)]), rng.uniform(0, 360))
        elif kind == "crate":                              # the gang's tool crate, something left on its lid
            cr = pick("crate")
            put(cr, c, yaw)
            if rng.random() < 0.35:
                put(pick(rng.choice(("carton", "tin"))), jig(0.2), rng.uniform(0, 360), REF_SIZE[cr][1])
        elif kind == "cartons":
            box = pick("carton")
            if rng.random() < 0.6:                         # a delivery on a pallet, part used
                pl = pick("pallet")
                put(pl, c, yaw)
                z0 = REF_SIZE[pl][1]
                for layer in range(rng.randint(1, 2)):
                    slots = [(u, v) for u in (-0.2, 0.2) for v in (-0.3, 0.3)]
                    for u, v in slots[:4 if layer == 0 else rng.randint(1, 4)]:
                        put(box, c + X * u + Y * v + X * rng.uniform(-0.02, 0.02), yaw + 90 + rng.uniform(-5, 5),
                            z0 + layer * REF_SIZE[box][1])
            else:                                          # a few dropped on the ground
                for _ in range(rng.randint(1, 3)):
                    put(box if rng.random() < 0.6 else pick("carton"), jig(0.45), rng.uniform(0, 360))

    def foot_traffic(self, grid, Hs, beyond):
        """The gang on foot: worn lanes from each laydown, the yard and the pump to the nearest lip and
        along the work side, boot prints down them (painted into the ground texture as mud), and wet
        muck where water gets splashed and slopped - round the water tanks, the pump, the drums."""
        rng, N = self.rng, len(grid.P)
        self.muck_f = np.zeros(N)
        self.prints = []
        if "tracks" not in self.want:
            return Hs
        ends = [c for c, _, _ in self.stocks] + [c for c, _ in self.pallets] + [y["c"] - y["n"] * y["r"] for y in self.yard]
        ends += [xy for asset, xy, _, _ in self.ref_plan if KIT_KIND.get(asset) == "ibc"]
        if self.pump:
            ends.append(self.pump["pos"])
        bf = beyond.reshape(grid.ny, grid.nx)
        gy, gx = np.gradient(bf, grid.res)
        gn = np.hypot(gx, gy) + 1e-9
        gx, gy = gx / gn, gy / gn

        def cell(w):
            i = np.clip(np.round((w[:, 0] - grid.lo[0]) / grid.res).astype(int), 0, grid.nx - 1)
            j = np.clip(np.round((w[:, 1] - grid.lo[1]) / grid.res).astype(int), 0, grid.ny - 1)
            return j, i

        def keep_out(w, clear=0.45):
            """Nudge path points out of the trench, up the distance field, till `clear` m past the lip."""
            for _ in range(3):
                c = cell(w)
                push = np.clip(clear - bf[c], 0, None)
                if not push.any():
                    break
                w = w + np.c_[gx[c], gy[c]] * push[:, None]
            return w

        def wander(n, step, sigma):
            """A smooth random offset at n points `step` apart: knots every ~1.5 m, eased between."""
            knots = max(int(n * step / 1.5), 1) + 2
            return np.interp(np.linspace(0, knots - 1, n), np.arange(knots), [rng.gauss(0, sigma) for _ in range(knots)])

        def route(p0, p1):
            """The line people settle on between two places: a bow to one side, a wiggle, never quite straight."""
            L = float(np.linalg.norm(p1 - p0))
            if L < 0.5:
                return None
            n = max(int(L / 0.1), 2) + 1
            u = np.linspace(0, 1, n)[:, None]
            tv = (p1 - p0) / L
            nv = np.array([-tv[1], tv[0]])
            lat = (np.clip(rng.gauss(0, 0.12 * L), -2.0, 2.0) * np.sin(math.pi * u[:, 0])
                   + wander(n, L / (n - 1), min(0.35, 0.04 * L)) * np.sin(math.pi * u[:, 0]) ** 0.5)
            return keep_out(p0 + (p1 - p0) * u + nv * lat[:, None])

        def lip_point(d, s, side):
            i = int(np.argmin(np.abs(d.s - s)))
            return d.centre[i] + d.normal[i] * side * (d.tops[side][i] + rng.uniform(0.4, 0.9))

        walks = []
        for p in ends:                                            # to the nearest lip, and often somewhere else on it
            d = min(self.digs, key=lambda d: np.linalg.norm(d.centre - p, axis=1).min())
            i = int(np.argmin(np.linalg.norm(d.centre - p, axis=1)))
            side = 1 if (p - d.centre[i]) @ d.normal[i] > 0 else -1
            for s in [d.s[i]] + [d.s[i] + rng.uniform(-6, 6) for _ in range(rng.randint(0, 2))]:
                walks.append((p, lip_point(d, float(np.clip(s, 0.3, d.length - 0.3)), side)))
        for _ in range(len(ends) // 2):                           # between laydowns
            a_, b_ = rng.sample(ends, 2) if len(ends) > 1 else (ends[0], ends[0])
            if 1.0 < np.linalg.norm(a_ - b_) < 18.0:
                walks.append((a_, b_))
        routes = [r for r in (route(np.asarray(p0, float), np.asarray(p1, float)) for p0, p1 in walks) if r is not None]
        for d in self.digs:                                       # stretches up and down the work side, by the lip
            for _ in range(max(1, int(d.length / 8))):
                s0 = rng.uniform(0.3, max(0.4, d.length - 4))
                s1 = min(d.length - 0.3, s0 + rng.uniform(4, 12))
                sel = (d.s >= s0) & (d.s <= s1)
                if sel.sum() < 5:
                    continue
                off = d.tops[d.work][sel] + 0.6 + wander(int(sel.sum()), float(np.diff(d.s).mean()), 0.3).clip(-0.3, 0.9)
                routes.append(keep_out(resample(d.centre[sel] + d.normal[sel] * d.work * off[:, None], 0.1)))
        self.walks = routes
        prng = random.Random(rng.random())                        # the prints' own draws: a quick plan skips them
        if not self.quick:
            Hs = self.walk_prints(grid, Hs, routes, bf, cell, keep_out, wander, prng)
        wet = [(xy, 1.4) for asset, xy, _, _ in self.ref_plan if KIT_KIND.get(asset) == "ibc"]
        wet += [(xy, 0.7) for asset, xy, _, dz in self.ref_plan if KIT_KIND.get(asset) == "drumpallet"
                or (KIT_KIND.get(asset) == "drum" and dz == 0)]
        if self.pump:
            wet.append((self.pump["pos"], 1.3))
        for d in self.digs:                                       # slopped out of the trench at the lip
            for s in [rng.uniform(0, d.length) for _ in range(max(1, int(d.length / 6)))]:
                i = int(np.argmin(np.abs(d.s - s)))
                wet.append((d.centre[i] + d.normal[i] * d.work * (d.tops[d.work][i] + 0.4), rng.uniform(0.6, 1.1)))
        muck = self.muck_f.reshape(grid.ny, grid.nx)
        for c, r in wet:                                          # each in its own window of the grid
            (j0, i0), (j1, i1) = (cell(np.array([c + s * 1.6 * r])) for s in (-1, 1))
            j1, i1 = j1[0] + 1, i1[0] + 1
            j0, i0 = j0[0], i0[0]
            if j1 <= j0 or i1 <= i0:
                continue
            if self.quick:
                continue
            Q = np.c_[grid.X[j0:j1, i0:i1].ravel(), grid.Y[j0:j1, i0:i1].ravel()]
            dd = np.linalg.norm(Q - c, axis=1) / r + 0.45 * self.fbm(np.c_[Q * 1.8, np.zeros(len(Q))], 3, 47.0)
            sub = muck[j0:j1, i0:i1]
            muck[j0:j1, i0:i1] = np.maximum(sub, smoothstep(1.0, 0.45, dd).reshape(sub.shape))
        self.muck_f *= beyond > 0.05
        return Hs

    def walk_prints(self, grid, Hs, routes, bf, cell, keep_out, wander, rng):
        """Boot prints down every route and round the work zone, and the lanes they wear in."""
        P = grid.P

        def mill(c, r, k):
            """People standing about: prints every which way."""
            for _ in range(k):
                q = c + np.array([rng.gauss(0, r), rng.gauss(0, r)])
                self.prints.append((q, rng.uniform(-math.pi, math.pi), rng.choice((-1, 1))))

        for w in routes:                                          # trips along each: everyone a bit off the line
            L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(w, axis=0), axis=1))]
            tang = np.gradient(w, axis=0)
            tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-9
            for _ in range(rng.randint(4, 8)):
                drift = wander(len(w), 0.1, rng.uniform(0.12, 0.35))
                drift *= smoothstep(0.0, 1.2, L) * smoothstep(L[-1], L[-1] - 1.2, L) * 0.7 + 0.3
                path = keep_out(w + np.c_[-tang[:, 1], tang[:, 0]] * drift[:, None], 0.35)
                pl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
                pt = np.gradient(path, axis=0)
                stride, s, foot = rng.uniform(0.66, 0.82), rng.uniform(0, 0.4), rng.choice((-1, 1))
                while s < pl[-1]:
                    j = min(int(np.searchsorted(pl, s)), len(path) - 1)
                    hd = math.atan2(pt[j, 1], pt[j, 0])
                    nv = np.array([-math.sin(hd), math.cos(hd)])
                    xy = path[j] + nv * (foot * rng.uniform(0.08, 0.14))
                    if rng.random() < 0.85:                       # some land on others, or on grass
                        self.prints.append((xy, hd + rng.gauss(0, 0.2) - foot * 0.1, foot))
                    s += stride / 2 * rng.uniform(0.8, 1.2)
                    foot = -foot
            for e in (w[0], w[-1]):
                mill(e, 0.35, rng.randint(2, 6))
        for d in self.digs:                                       # the work zone: milling all along the lip
            for _ in range(int(d.length * 2.5)):
                i = rng.randrange(len(d.s))
                q = d.centre[i] + d.normal[i] * d.work * (d.tops[d.work][i] + 0.3 + rng.expovariate(1 / 0.8))
                q = q + d.tangent[i] * rng.gauss(0, 0.3)
                self.prints.append((q, rng.uniform(-math.pi, math.pi), rng.choice((-1, 1))))
        acc = np.zeros((grid.ny, grid.nx))
        if self.prints:
            c = cell(np.array([p[0] for p in self.prints]))
            ok = bf[c] > 0.25
            self.prints = [p for p, k in zip(self.prints, ok) if k]
            np.add.at(acc, (c[0][ok], c[1][ok]), 1.0)            # wear where feet actually fell
        acc = box_blur(acc, max(1, int(round(0.08 / grid.res)))).ravel()
        lane = 1 - np.exp(-acc / 0.09)
        worn = np.nonzero(lane > 0.01)[0]                         # broken up, where there is any
        lane[worn] *= np.clip(0.55 + 0.6 * self.fbm(np.c_[P[worn] * 2.2, np.zeros(len(worn))], 3, 33.0), 0, 1)
        self.track_f = np.maximum(self.track_f, 0.85 * lane)
        return Hs - 0.012 * lane                                  # trodden down a little

    def drive(self, grid, Hs, beyond, heap, taken):
        """Skid-steer traffic: paths come in from off the scene, run to the spoil, the sand, the stock and
        over the plates, back up and spin round, and leave. Ruts with pushed-up berms, wide scuffs where
        it skids round, bucket-pushed soil, torn clods; churned mud for the texture."""
        a, rng = self.a, self.rng
        ny, nx, res = grid.ny, grid.nx, grid.res
        rut, berm, churn = np.zeros((ny, nx)), np.zeros((ny, nx)), np.zeros((ny, nx))
        lo, hi = grid.lo, grid.hi
        span = hi - lo
        plate_f = np.zeros(len(grid.P))
        targets, through = [], []
        for c in self.crossings:
            kind, d, s, half_across, half_along = c[:5]
            i = int(np.argmin(np.abs(d.s - s)))
            sel = np.nonzero(np.linalg.norm(grid.P - d.centre[i], axis=1) < 3.0)[0]
            rel = grid.P[sel] - d.centre[i]
            inside = (np.abs(rel @ d.tangent[i]) < half_along - 0.1) & (np.abs(rel @ d.normal[i]) < half_across + 0.2)
            if kind == "plates":
                plate_f[sel[inside]] = 1.0
                through.append((d.centre[i] + d.normal[i] * (half_across + 1.2), d.centre[i] - d.normal[i] * (half_across + 1.2)))
        for d in self.digs:
            for s in np.linspace(0.15, 0.85, 3) * d.length:
                i = int(np.argmin(np.abs(d.s - s)))
                if d.heap_fp:
                    hs, setback, width = d.heap_fp
                    targets.append(d.centre[i] + d.normal[i] * hs * (d.tops[hs][i] + setback + 0.95 * width))
                targets.append(d.centre[i] + d.normal[i] * d.work * (d.tops[d.work][i] + 1.2))
        for pc, pr in self.piles:
            targets += [pc + np.array([math.cos(q), math.sin(q)]) * (pr * 1.4 + 0.7)
                        for q in (rng.uniform(0, 6.3), rng.uniform(0, 6.3))]
        for c, t, _ in self.stocks:
            targets.append(c + np.array([-t[1], t[0]]) * rng.choice((-1, 1)) * 1.6)
        targets = [t for t in targets if grid.contains(t[None], 0.5).all()]
        if not targets:
            return Hs, np.zeros(len(grid.P))

        def look(q):
            if not grid.contains(q[None], 0.0).all():
                return 99.0, 0.0
            return float(grid.sample(beyond, q[None])[0]), float(grid.sample(plate_f, q[None])[0])

        def edge_point(out=1.5):
            e = rng.randrange(4)
            u = rng.uniform(0.15, 0.85)
            return {0: np.array([lo[0] - out, lo[1] + u * span[1]]), 1: np.array([hi[0] + out, lo[1] + u * span[1]]),
                    2: np.array([lo[0] + u * span[0], lo[1] - out]), 3: np.array([lo[0] + u * span[0], hi[1] + out])}[e]

        n_paths = self.a.machines
        paths, pushes = [], []
        for _ in range(n_paths):
            pos = edge_point()
            goals = rng.sample(targets, min(len(targets), rng.randint(1, 3)))
            if through and rng.random() < 0.6:
                pair = list(rng.choice(through))
                rng.shuffle(pair)
                at = rng.randrange(len(goals) + 1)
                goals[at:at] = pair                             # across the trench on the plates
            goals.append(edge_point(3.0))
            hd = math.atan2(*(goals[0] - pos)[::-1])
            samples = []
            for gi, g in enumerate(goals):
                last = gi == len(goals) - 1
                for _ in range(300):
                    want = math.atan2(g[1] - pos[1], g[0] - pos[0])
                    err = (want - hd + math.pi) % (2 * math.pi) - math.pi
                    hd += float(np.clip(err, -0.22, 0.22)) + rng.gauss(0, 0.06)
                    ahead = pos + 0.9 * np.array([math.cos(hd), math.sin(hd)])
                    b, on_plate = look(ahead)
                    if b < 0.7 and on_plate < 0.5:                      # never into the trench: turn away
                        bl = look(pos + 0.9 * np.array([math.cos(hd + 0.7), math.sin(hd + 0.7)]))[0]
                        br = look(pos + 0.9 * np.array([math.cos(hd - 0.7), math.sin(hd - 0.7)]))[0]
                        hd += 0.45 if bl > br else -0.45
                        samples.append((pos.copy(), hd, 1.0))            # skidding round
                        continue
                    pos = pos + 0.2 * np.array([math.cos(hd), math.sin(hd)])
                    samples.append((pos.copy(), hd, 0.0))
                    if np.linalg.norm(g - pos) < (0.6 if not last else 0.3):
                        break
                    if last and not grid.contains(pos[None], -1.0).all():
                        break
                if last:
                    break
                # at the goal: a bucket push, back up, spin round
                pushes.append(pos + 1.1 * np.array([math.cos(hd), math.sin(hd)]))
                for _ in range(int(rng.uniform(1.5, 3.5) / 0.2)):
                    hd += rng.gauss(0, 0.05)
                    pos = pos - 0.2 * np.array([math.cos(hd), math.sin(hd)])
                    samples.append((pos.copy(), hd, 0.3))
                turn = rng.uniform(1.0, 2.6) * rng.choice((-1, 1))
                for _ in range(14):
                    hd += turn / 14
                    pos = pos + 0.03 * np.array([math.cos(hd), math.sin(hd)])
                    samples.append((pos.copy(), hd, 1.0))
            paths.append(samples)
        # stamp the ruts: two tyres 1.35 m apart; wider and deeper where it skids
        gauge, tyre = 1.35, 0.3
        d0 = 0.03 + 0.05 * a.mess
        avoid = [(tc, tr) for tc, tr in taken] + [(pg[0], 0.35) for pg in self.pegs] + [(b[0], 0.9) for b in self.boards]

        def stamp(c, r, depth, push, spread):
            i0, i1 = int((c[0] - r - 0.3 - lo[0]) / res), int((c[0] + r + 0.3 - lo[0]) / res) + 2
            j0, j1 = int((c[1] - r - 0.3 - lo[1]) / res), int((c[1] + r + 0.3 - lo[1]) / res) + 2
            i0, j0, i1, j1 = max(i0, 0), max(j0, 0), min(i1, nx), min(j1, ny)
            if i1 <= i0 or j1 <= j0:
                return
            X = lo[0] + res * np.arange(i0, i1)
            Y = lo[1] + res * np.arange(j0, j1)
            dist = np.hypot(X[None, :] - c[0], Y[:, None] - c[1])
            prof = smoothstep(r + 0.03, r - 0.05, dist)
            rut[j0:j1, i0:i1] = np.minimum(rut[j0:j1, i0:i1], -depth * prof)
            berm[j0:j1, i0:i1] = np.maximum(berm[j0:j1, i0:i1], push * np.exp(-((dist - r - 0.07) / 0.07) ** 2))
            churn[j0:j1, i0:i1] = np.maximum(churn[j0:j1, i0:i1], smoothstep(r + spread, r * 0.5, dist))

        self.paths = len(paths)
        if self.quick:                                     # the plan shows none of the ground they leave
            return Hs, np.zeros(len(grid.P))
        for pk, samples in enumerate(paths):
            if len(samples) < 2:
                continue
            p = np.array([s[0] for s in samples])
            h, k = np.array([s[1] for s in samples]), np.array([s[2] for s in samples])
            arc = np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1) + 0.02)
            dh = (h[1:] - h[:-1] + math.pi) % (2 * math.pi) - math.pi
            skid = np.maximum(k[:-1], k[1:])
            for f in (0.0, 0.5):
                c = p[:-1] + f * (p[1:] - p[:-1])
                hh = h[:-1] + f * dh
                nrm = np.c_[-np.sin(hh), np.cos(hh)]
                for side in (-1, 1):
                    w = c + nrm * side * gauge / 2
                    ok = np.ones(len(w), bool)
                    for tc, tr in avoid:
                        ok &= np.linalg.norm(w - tc, axis=1) >= tr
                    jit = 1.0 + 0.35 * self.fbm(np.c_[arc * 0.6, np.full(len(w), 7.0 * pk + side), np.zeros(len(w))], 2, 3.0)
                    for i in np.flatnonzero(ok):
                        sk = skid[i]
                        stamp(w[i], tyre / 2 + 0.12 * sk, d0 * jit[i] * (1 + 0.5 * sk), 0.015 + 0.02 * sk, 0.25 + 0.3 * sk)
        # bucket pushes: low lumpy heaps of scraped soil and turf; clods torn up along the ruts
        bump = np.zeros((ny, nx))
        for c in pushes:
            if any(np.linalg.norm(c - tc) < tr + 0.5 for tc, tr in avoid):
                continue
            r, h = rng.uniform(0.45, 0.9), rng.uniform(0.1, 0.25)
            for _ in range(5):
                q = c + np.array([rng.gauss(0, r * 0.4), rng.gauss(0, r * 0.4)])
                rr = r * rng.uniform(0.4, 0.8)
                i0, i1 = max(int((q[0] - rr - lo[0]) / res), 0), min(int((q[0] + rr - lo[0]) / res) + 2, nx)
                j0, j1 = max(int((q[1] - rr - lo[1]) / res), 0), min(int((q[1] + rr - lo[1]) / res) + 2, ny)
                if i1 <= i0 or j1 <= j0:
                    continue
                X = lo[0] + res * np.arange(i0, i1); Y = lo[1] + res * np.arange(j0, j1)
                dist = np.hypot(X[None, :] - q[0], Y[:, None] - q[1]) / rr
                bump[j0:j1, i0:i1] = np.maximum(bump[j0:j1, i0:i1], h * rng.uniform(0.6, 1.0) * np.clip(1 - dist, 0, 1) ** 1.3)
                churn[j0:j1, i0:i1] = np.maximum(churn[j0:j1, i0:i1], np.clip(1.3 - dist, 0, 1))
        cj, ci = np.nonzero(churn > 0.5)
        for k in rng.sample(range(len(cj)), min(len(cj), int(len(cj) * res * res * 4))):
            q = np.array([lo[0] + ci[k] * res, lo[1] + cj[k] * res])
            rr, h = rng.uniform(0.06, 0.16), rng.uniform(0.03, 0.09)
            i0, i1 = max(ci[k] - 4, 0), min(ci[k] + 5, nx)
            j0, j1 = max(cj[k] - 4, 0), min(cj[k] + 5, ny)
            X = lo[0] + res * np.arange(i0, i1); Y = lo[1] + res * np.arange(j0, j1)
            dist = np.hypot(X[None, :] - q[0], Y[:, None] - q[1]) / rr
            bump[j0:j1, i0:i1] = np.maximum(bump[j0:j1, i0:i1], h * np.clip(1 - dist * dist, 0, 1))
        keep = (smoothstep(0.15, 0.5, beyond) * (plate_f < 0.5) * (self.clear_f < 0.5)).reshape(ny, nx)
        dz = (rut + berm * (rut > -0.005) + bump) * keep
        self.paths = len(paths)
        return Hs + dz.ravel(), (churn * keep).ravel()

    def summary(self):
        return {"machine_paths": self.paths, "crossings": [c[0] for c in self.crossings], "pegs": len(self.pegs), "stakes": len(self.stakes), "profile_boards": len(self.boards),
                "string_lines": len(self.strings), "ladders": len(self.ladders),
                "barrier_posts": sum(len(b["posts"]) - b["closed"] for b in self.barrier), "pump": bool(self.pump), "puddle": bool(self.puddle),
                "yard_m3": {y["label"].lower(): round(y["vol"], 1) for y in self.yard},
                "stockpiles": len(self.stocks), "fittings": len(self.pallets),
                "kit": len(self.ref_plan), "footprints": len(self.prints),
                "where": {k: [round(float(x), 1) for x in v] for k, v in (
                    ("pump", self.pump["pos"] if self.pump else None),
                    *[(y["label"].lower(), y["c"]) for y in self.yard],
                    *[(f"stock{k}", p[0]) for k, p in enumerate(self.stocks)],
                    *[(f"pallet{k}", p[0]) for k, p in enumerate(self.pallets)],
                    *[(c[0], c[1].centre[int(np.argmin(np.abs(c[1].s - c[2])))]) for c in self.crossings],
                    *[(f"peg{k}", pg[0]) for k, pg in enumerate(self.pegs[:2])],
                    *[(f"board{k}", b[0]) for k, b in enumerate(self.boards[:2])]) if v is not None}}


def plan_dict(a, digs, pipes, site, grid, fields, heap_f, cut_f):
    """What was read from the drawing and where everything went, in plan metres (plan.json, for
    debug_plan), with the dug and heaped volumes under "volumes"."""
    cell = grid.res ** 2
    dug = np.clip(fields["H"] - cut_f, 0, None) * (cut_f < fields["H"])
    vol = {"dug": round(float(dug.sum() * cell), 2), "spoil": round(float(heap_f.sum() * cell), 2)}
    if site is not None:
        vol.update({y["label"].lower(): round(y["vol"], 2) for y in site.yard})
    xy = lambda p: [round(float(v), 3) for v in np.asarray(p)[:2]]
    pts = lambda arr: [xy(p) for p in np.asarray(arr)]
    D = {"image": str(Path(a.image).resolve()) if a.image else None, "scale": a.scale, "volumes": vol,
         "grid": {"lo": xy(grid.lo), "res": grid.res, "shape": [grid.ny, grid.nx]},
         "scene": scene_plan(fields.get("scene")),
         "runs": [{"centre": pts(d.centre[::4]), "outline": pts(d.outline()), "free": list(map(bool, d.free)),
                   "spoil": int(d.spoil), "work": int(d.work), "length": round(float(d.length), 2),
                   "fill": pts(d.centre[(d.s >= 0) & (d.s <= d.length) & (fill_open(d, d.s) < 0)][::2]) if d.fill else [],
                   "area": round(d.area(), 3)} for d in digs],
         "pipes": [{"role": p["role"], "kind": p["kind"], "path": pts(np.asarray(p["path"])[::2])} for p in pipes if "path" in p]}
    if site is not None:
        frame = lambda c, t: {"c": xy(c), "t": xy(t)}
        D["props"] = {
            "crossings": [dict(frame(c[1].centre[int(np.argmin(np.abs(c[1].s - c[2])))],
                                     c[1].tangent[int(np.argmin(np.abs(c[1].s - c[2])))]),
                               kind=c[0], half_across=round(c[3], 2), half_along=round(c[4], 2)) for c in site.crossings],
            "stocks": [dict(frame(c, t), n=n) for c, t, n in site.stocks],
            "pallets": [frame(c, t) for c, t in site.pallets],
            "piles": [{"c": xy(y["c"]), "t": xy(y["t"]), "r": round(y["r"], 2), "e": round(y["e"], 2),
                       "label": y["label"], "vol": round(y["vol"], 2), "top": round(y.get("top", 0.0), 2)}
                      for y in site.yard],
            "walks": [pts(w[::5]) for w in site.walks],
            "pump": xy(site.pump["pos"]) if site.pump else None,
            "puddle": pts(grid.P[site.puddle["cells"]][::7]) if site.puddle else [],
            "barrier": [{"posts": pts(b["posts"]), "closed": b["closed"], "snapped": b["snapped"]} for b in site.barrier],
            "pegs": [xy(p[0]) for p in site.pegs], "boards": [frame(p, t) for p, t in site.boards],
            "stakes": [xy(p[0]) for p in site.stakes],
            "ladders": [frame(d.centre[i] + d.normal[i] * d.work * d.tops[d.work][i] * 0.6, d.normal[i] * d.work)
                        for d, s in site.ladders for i in [int(np.argmin(np.abs(d.s - s)))]],
            "kit": [{"asset": Path(r[0]).stem, "xy": [round(r[1], 3), round(r[2], 3)]} for r in site.refs]
                   or [{"asset": asset, "xy": xy(p)} for asset, p, *_ in site.ref_plan],   # planned, not yet placed
            "cameras": [{"name": n, "eye": xy(e), "target": xy(t)} for n, e, t in getattr(site, "cameras", [])]}
    return D


def load_drawing(path):
    """A drawing as float RGBA, rows bottom to top (plan.read_plan's order)."""
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGBA"), np.float32)[::-1] / 255


def plan_site(a, rng, rgba=None, res=GRID_RES, site_cls=SitePlan, quick=False, **site_kw):
    """Everything up to meshing: the runs, the site's plan and the ground over a grid at res m.
    quick: only what the plan shows (the same placements, without the ground's finer shaping)."""
    digs, pipe_specs, canvas = make_digs(a, rng, rgba)
    choose_spoil(digs, a.spoil, canvas)
    choose_fill(digs, a)
    site = None
    if a.props != "none":
        site = site_cls(digs, a, rng, **site_kw)
        site.quick = quick
        site.plan_runs()
        site.choose_ahead()
    # the whole surface (ground, spill, spoil and the dug runs) is one height field
    seeds = rng.uniform(0, 100)
    pts = np.vstack([d.outline() for d in digs]
                    + [d.centre[[0, -1]] + d.tangent[[0, -1]] * np.array([[-d.end_top(0)], [d.end_top(1)]]) for d in digs])
    lo, hi = pts.min(0) - a.margin, pts.max(0) + a.margin   # the rounded ends included
    for d in digs:
        if d.spoil:
            heap_side = d.centre + d.normal * d.spoil * 4.5
            lo, hi = np.minimum(lo, heap_side.min(0) - 1.0), np.maximum(hi, heap_side.max(0) + 1.0)
        if site:                                             # room on the work side for the gear
            far = d.centre + d.normal * d.work * (max(d.tops[1].max(), d.tops[-1].max()) + site.work_out(d) + 3.2)
            lo, hi = np.minimum(lo, far.min(0)), np.maximum(hi, far.max(0))
    if site:                                                 # and out over the stakeout ahead
        for q in site.ahead_reach():
            lo, hi = np.minimum(lo, q), np.maximum(hi, q)
    if site:                                                 # and out to the materials yard
        yard = site.plan_yard()
        if yard:
            lo, hi = np.minimum(lo, np.min(yard, 0)), np.maximum(hi, np.max(yard, 0))
    grid = Grid(lo, hi, res)
    fields = plan_fields(grid, digs, a.mess, rng, seeds, a.lip_round)
    fields["scene"] = plan_scene(digs, lo, hi, a, site.crossings if site else ())
    if site:
        site.scene = fields["scene"]
        site.scene_h = scene_fields(fields["scene"], grid.P)["add"]   # true height = flat height + this
        site.fill_f = fields["fill"]                                                 # tracks, the bedding pile, flat bearing for plates
        outside = site.plan_ground(grid, fields["H"], fields["heap"], fields["beyond"], fields["cut"], fields["per"])
    else:
        outside = fields["H"] + fields["heap"]
    return SimpleNamespace(digs=digs, pipe_specs=pipe_specs, site=site, grid=grid, fields=fields, outside=outside,
                           seeds=seeds)


def drawn_pipes(pipe_specs):
    """Pipe paths as drawn, before they are laid (for the plan)."""
    return [{"role": {"lay": "laid", "cross": "crossing"}.get(role, "drawn"), "kind": kind,
             "path": np.asarray(path, float)} for role, kind, path in pipe_specs]


def site_plan(a, rgba=None, res=PLAN_RES):
    """The plan dict (plan.json) with "heap": the spoil heights over the grid."""
    s = plan_site(a, random.Random(a.seed), rgba, res, quick=True)
    D = plan_dict(a, s.digs, drawn_pipes(s.pipe_specs), s.site, s.grid, s.fields, s.fields["heap"], s.fields["cut"])
    D["heap"] = s.fields["heap"].reshape(s.grid.ny, s.grid.nx).astype(np.float32)
    return D
