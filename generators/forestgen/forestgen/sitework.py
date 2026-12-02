"""What a surveyor is sent to this site to measure: where it is and what its true measurements are.

Plain numpy, like `layout` and `features`. The Blender step makes each of these as it would be built
(`blend/make_features.py`); `record` writes their ground truth for `plan.json`, against which a survey
of the site is checked.

- **Trig station**, NZ style: a buried concrete mark with a bronze disc (the station's coordinates), a
  timber beacon over it (four splayed legs, braces, a mast with crossed vanes), and three reference marks
  round it (galvanised pipes with marker posts). Measure: station and reference marks, beacon height,
  how far the mast is out of plumb.
- **Control**: drone ground-control targets on the opening, and a benchmark bolt set in the ruin's
  chimney. Measure: target centres, the benchmark's level.
- **Farm track**: gravel, from the plain across the opening, through a gate in the fence, over the
  stream on a pipe culvert, into the forest; cut and filled into the ground, with a crown, drains and
  batters. Measure: centreline and edges, levels and cross-sections, culvert inverts and diameter,
  the gate's width.
- **Gravel stockpile** beside the track. Measure: its volume, toe and crest.
- **Overhead power line** along the opening: poles, crossarms, two sagging conductors, guy wires.
  Measure: poles, sag, the lowest clearance over the ground.
- **Forestry sample plot**: a centre peg and a 10 m radius of flagged pegs in the forest; every tree in
  it tagged with its number and painted at breast height. Measure: tree positions, DBH, heights.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from envirogen import geom2d
from envirogen.field.noise import smax

# --------------------------------------------------------------------------- the farm track

#: Half the carriageway's width (m), its side drains' width and depth, and the culvert's pipe (m).
HALF, DRAIN, DRAIN_DEPTH, PIPE = 1.6, 0.7, 0.28, 0.6
#: Earth over the culvert's pipe, and the steepest the track climbs onto it.
COVER, APPROACH = 0.45, 0.09


@dataclass
class Track:
    centre: np.ndarray  # [n, 2] every STEP m, from the plain into the forest
    level: np.ndarray  # [n] the carriageway's centre level (m)
    culvert: dict = field(default_factory=dict)

    def nearest(self, x, y):
        """Distance from the centreline (signed: + to its left), and the index of the nearest point."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        best = np.full(x.shape, np.inf)
        idx = np.zeros(x.shape, int)
        for k in range(len(self.centre)):
            d = (x - self.centre[k, 0]) ** 2 + (y - self.centre[k, 1]) ** 2
            closer = d < best
            best = np.where(closer, d, best)
            idx = np.where(closer, k, idx)
        tang = np.gradient(self.centre, axis=0)
        tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
        left = np.c_[-tang[:, 1], tang[:, 0]]
        rel = np.stack([x - self.centre[idx, 0], y - self.centre[idx, 1]], -1)
        side = np.sign(np.sum(rel * left[idx], -1))
        return np.sqrt(best) * np.where(side == 0, 1, side), idx

    def segments(self, half: float):
        """The track as capsules (end, end, radius)."""
        c = self.centre
        return [(c[k], c[min(k + 4, len(c) - 1)], half) for k in range(0, len(c) - 1, 4)]


STEP = 0.5


def _smooth_path(points: np.ndarray, rounds: int = 4) -> np.ndarray:
    """Chaikin's corner cutting, ends kept."""
    p = np.asarray(points, float)
    for _ in range(rounds):
        q = [p[0]]
        for a, b in zip(p[:-1], p[1:]):
            q += [0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b]
        q.append(p[-1])
        p = np.array(q)
    return p


def _resample(path: np.ndarray, step: float) -> np.ndarray:
    return geom2d.resample(path[:, :2], step, keep_end=False)


def plan_track(o, rng, inside, height, stream, ruin, target=None) -> Track | None:
    """A track from the plain's edge, over the stream 10-14 m out from the trees, into the forest (to
    `target`, when there is one: the chapel's porch)."""
    if o.opening != "edge" or stream is None:
        return None
    into_c = inside(stream.centre[:, 0], stream.centre[:, 1])
    ok = np.flatnonzero((into_c < -9) & (into_c > -15) & (np.abs(stream.centre[:, 1]) < o.depth / 2 - 5))
    if not len(ok):
        return None
    k = int(rng.choice(ok))
    c = stream.centre[k]
    tang = stream.centre[min(k + 2, len(stream.centre) - 1)] - stream.centre[max(k - 2, 0)]
    tang /= np.linalg.norm(tang)
    across = np.array([-tang[1], tang[0]])
    # Into the forest on the side nearer the middle of the site, or the side its target is on.
    side = 1 if abs((c + across * 14)[0]) < abs((c - across * 14)[0]) else -1
    if target is not None:
        side = 1 if float(across @ (np.asarray(target) - c)) > 0 else -1
    a = c - side * across * 22
    b = c + side * across * 14
    start = np.array([a[0], -o.depth / 2 - 30.0])  # out onto the plain
    # Into the forest: up from b, to 24 m in, kept well away from the ruin.
    deep = b + np.array([0.0, 1.0]) * 6
    for _ in range(80):
        deep = deep + np.array([0.0, 1.0])
        if inside(*deep) > 24:
            break
    deep[0] = float(np.clip(deep[0], -o.width / 2 + 12, o.width / 2 - 12))
    if ruin is not None and np.linalg.norm(deep - np.asarray(ruin.centre)) < 14:
        deep = deep + np.array([-np.sign(deep[0]) * 16.0, 0.0])
    if target is not None:  # winding up through the trees to it
        deep = np.asarray(target, float)
        mid = b + (deep - b) * 0.5 + np.array([-(deep - b)[1], (deep - b)[0]]) * rng.uniform(-0.12, 0.12)
        path = _resample(_smooth_path(np.array([start, a, c, b, b + (mid - b) * 0.5, mid, deep])), STEP)
    else:
        path = _resample(_smooth_path(np.array([start, a, c, b, b + (deep - b) * 0.45, deep])), STEP)
    ground = height(path[:, 0], path[:, 1])
    # The level: the ground's, evened out over ~12 m, and lifted over the culvert.
    w = np.exp(-0.5 * (np.arange(-24, 25) / 12.0) ** 2)
    level = np.convolve(np.pad(ground, 24, mode="edge"), w / w.sum(), mode="valid")
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    kc = int(np.argmin(np.linalg.norm(path - c, axis=1)))
    surface = float(stream.surface[k])
    invert = surface - stream.depth + 0.05
    need = invert + PIPE + COVER
    level = np.maximum(level, need - APPROACH * np.abs(s - s[kc]))
    track = Track(path, level)
    track.culvert = {"at": kc, "centre": c, "along": tang, "invert": invert, "surface": surface,
                     "road": float(level[kc]), "stream_index": k}
    return track


def carve(track: Track, gx, gy, heights):
    """The ground with the track cut and filled into it: crowned carriageway, side drains, batters at 1:2."""
    x0, x1, y0, y1 = (track.centre[:, 0].min() - 12, track.centre[:, 0].max() + 12,
                      track.centre[:, 1].min() - 12, track.centre[:, 1].max() + 12)
    box = (gx > x0) & (gx < x1) & (gy > y0) & (gy < y1)
    js, is_ = np.nonzero(box)
    off, k = track.nearest(gx[js, is_], gy[js, is_])
    g = heights[js, is_]
    r = track.level[k]
    a = np.abs(off)
    edge = r - 0.03 * HALF
    z = np.where(a <= HALF, r - 0.03 * a, edge - DRAIN_DEPTH * np.sin(np.pi * np.clip((a - HALF) / DRAIN, 0, 1)))
    beyond = a > HALF + DRAIN
    reach = np.maximum(2.0 * np.abs(g - edge), 0.6)
    t = np.clip((a - HALF - DRAIN) / reach, 0, 1)
    z = np.where(beyond, edge + (g - edge) * t, z)
    # Off the ends of the track, the ground as it was.
    ends = (k == 0) | (k == len(track.centre) - 1)
    z = np.where(ends & (a > HALF), g, z)
    out = heights.copy()
    out[js, is_] = z
    c = track.culvert
    if c:
        # The culvert's length: across the embankment, to where its batters meet the stream bed.
        fill = c["road"] - (c["invert"] - 0.05)
        c["length"] = float(2 * (HALF + DRAIN + 2.0 * fill) + 1.0)
    return out


# --------------------------------------------------------------------------- the stockpile


@dataclass
class Stockpile:
    a: np.ndarray  # its ridge, end to end
    b: np.ndarray
    half: float  # half its width at the toe
    height: float
    cell: float = 0.1
    origin: np.ndarray = field(default_factory=lambda: np.zeros(2))
    heights: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))  # above the ground, on a grid
    volume: float = 0.0

    def radius(self) -> float:
        return float(np.linalg.norm(self.b - self.a) / 2 + self.half)


def plan_stockpile(o, rng, noise, track: Track | None, inside, stream=None, power=None, avoid=()) -> Stockpile | None:
    """A heap of gravel tipped beside the track, 8-12 m out in the opening: at its angle of repose
    (about 35 degrees), its ridge slumped, its toe spread a little where the loader pushed it up."""
    if track is None:
        return None
    into = inside(track.centre[:, 0], track.centre[:, 1])
    height = float(rng.uniform(2.0, 2.6))
    half = height / math.tan(math.radians(34)) * 1.05
    length = float(rng.uniform(3.0, 5.0))
    found = None
    # Beside the track, in the paddock or at a landing cleared just inside the forest; clear of the fence by
    # the tree line, the stream and the power line.
    reach = half + length / 2
    for k in np.flatnonzero((into > -32) & (into < 14)):
        tang = track.centre[min(k + 2, len(track.centre) - 1)] - track.centre[max(k - 2, 0)]
        tang /= np.linalg.norm(tang)
        left = np.array([-tang[1], tang[0]])
        for side in rng.permutation([-1, 1]):
            centre = track.centre[k] + side * left * (HALF + DRAIN + 2.5 + half)
            far = stream is None or stream.nearest(np.array([centre[0]]), np.array([centre[1]]))[0][0] > half + length + 4
            if power is not None:
                tops = np.array([q[:2] for q in power.poles])
                far = far and min(_seg_dist_many(centre[None], a, b)[0] for a, b in zip(tops[:-1], tops[1:])) > half + length / 2 + 4
            far = far and all(_seg_dist_many(centre[None], np.asarray(a), np.asarray(b))[0] > r + half + length / 2 + 3
                              for a, b, r in avoid)
            d_in = float(inside(*centre))
            if (far and abs(centre[0]) < o.width / 2 - 8 and abs(centre[1]) < o.depth / 2 - 8
                    and abs(d_in + 4.5) > reach + 1.5 and d_in < 12):
                found = (centre, tang)
                break
        if found:
            break
    if found is None:
        return None
    centre, tang = found
    sp = Stockpile(centre - tang * length / 2, centre + tang * length / 2, half, height)
    # Its heights above the ground, on a 10 cm grid over its footprint.
    r = sp.radius() + 0.5
    xs = np.arange(centre[0] - r, centre[0] + r, sp.cell)
    ys = np.arange(centre[1] - r, centre[1] + r, sp.cell)
    gx, gy = np.meshgrid(xs, ys)
    ab = sp.b - sp.a
    t = np.clip(((gx - sp.a[0]) * ab[0] + (gy - sp.a[1]) * ab[1]) / float(ab @ ab), 0, 1)
    d = np.hypot(gx - (sp.a[0] + t * ab[0]), gy - (sp.a[1] + t * ab[1]))
    wob = 1 + 0.06 * noise.fbm(gx * 0.8 + 3, gy * 0.8 - 5, 3, scale=1.0)
    slope = math.tan(math.radians(34))
    h = np.minimum(height, slope * (half * wob - d))
    # A rounded crest, a slumped toe, and the surface's lumps.
    h = np.where(h > height - 0.35, height - 0.35 + 0.35 * np.tanh((h - height + 0.35) / 0.35), h)
    toe = np.clip(half * wob - d, 0, None)
    h = np.where(h < 0.25, 0.25 * np.tanh(toe / 0.6) * (toe > 0), h)
    # Lumps: where loads were tipped and pushed up, and the scatter of coarse stones on its faces.
    h += (0.22 * noise.fbm(gx * 0.7 + 11, gy * 0.7 - 4, 3, scale=1.0)
          + 0.05 * noise.fbm(gx * 4, gy * 4, 3, scale=1.0)) * np.clip(h / 0.5, 0, 1)
    h = np.clip(h, 0, None)
    h[0, :] = h[-1, :] = h[:, 0] = h[:, -1] = 0
    sp.origin, sp.heights = np.array([xs[0], ys[0]]), h
    # Its volume: the bilinear surface's integral over the grid (exactly the mesh made from it).
    quad = (h[:-1, :-1] + h[1:, :-1] + h[:-1, 1:] + h[1:, 1:]) / 4
    sp.volume = float(quad.sum() * sp.cell * sp.cell)
    return sp


# --------------------------------------------------------------------------- the gate

GATE = 3.6  # a farm gate's width (m)


def plan_gate(sv, track: Track | None, inside, height) -> dict | None:
    """A galvanised farm gate where the track goes through the fence, hung between two strainer posts;
    the fence's wires run on from the strainers to its next posts."""
    if sv is None or track is None or not sv.posts:
        return None
    into = inside(track.centre[:, 0], track.centre[:, 1])
    k = int(np.argmin(np.abs(into + 4.5)))
    if abs(into[k] + 4.5) > 1.0:
        return None
    c = track.centre[k]
    tang = track.centre[min(k + 2, len(track.centre) - 1)] - track.centre[max(k - 2, 0)]
    along = np.array([-tang[1], tang[0]]) / max(np.linalg.norm(tang), 1e-9)  # square across the track
    half = GATE / 2 + 0.15
    ends = []
    for side in (-1, 1):
        q = c + along * side * half
        sv.posts.append((float(q[0]), float(q[1]), float(height(*q)), 1.5, 0.0, 0.0))
        k_new = len(sv.posts) - 1
        ends.append(q)
        # Wire on to the fence's next post that way.
        best, bk = 9.0, None
        for j, post in enumerate(sv.posts[:-1]):
            if post is None:
                continue
            d = np.array(post[:2]) - c
            if float(d @ along) * side > half + 0.5 and np.linalg.norm(np.array(post[:2]) - q) < best:
                best, bk = float(np.linalg.norm(np.array(post[:2]) - q)), j
        if bk is not None:
            sv.spans.append((bk, k_new))
    hinge, latch = ends
    return {"hinge": [round(float(v), 3) for v in (*hinge, height(*hinge))],
            "latch": [round(float(v), 3) for v in (*latch, height(*latch))],
            "width_m": GATE, "opening_m": round(float(np.linalg.norm(latch - hinge)) - 0.2, 3),
            "kind": "galvanised steel pipe farm gate on timber strainers with stays"}


# --------------------------------------------------------------------------- the power line

#: Pole height above ground, crossarm drop below its top, the conductors' spread either side (m).
POLE, ARM_DROP, SPREAD = 9.5, 0.45, 1.05


@dataclass
class PowerLine:
    poles: list  # (x, y, ground z, lean dx, lean dy)
    sag: list  # per span, m at midspan
    heading: float  # radians, along the line
    clearance: dict = field(default_factory=dict)

    def tops(self):
        return [np.array([x + dx, y + dy, z + POLE]) for x, y, z, dx, dy in self.poles]

    def attach(self, k: int, side: int) -> np.ndarray:
        """Where conductor `side` (-1, 1) is tied on pole k (on its pin insulator)."""
        top = self.tops()[k]
        u = np.array([-math.sin(self.heading), math.cos(self.heading), 0.0])
        return top + u * side * SPREAD + np.array([0, 0, -ARM_DROP + 0.16])

    def conductor(self, k: int, side: int, n: int = 24) -> np.ndarray:
        """Span k (pole k to k+1) of a conductor: a catenary, as a parabola at this sag."""
        a, b = self.attach(k, side), self.attach(k + 1, side)
        t = np.linspace(0, 1, n)[:, None]
        return a + (b - a) * t - np.array([0, 0, 1.0]) * self.sag[k] * 4 * t * (1 - t)


def plan_power(o, rng, inside, height, out: float = 19.0) -> PowerLine | None:
    """Poles every ~32 m along the opening, `out` m out from the tree line, across the whole ground."""
    if o.opening != "edge":
        return None
    xs = np.arange(-o.width / 2 - 30, o.width / 2 + 31, 32.0) + rng.uniform(-4, 4)
    poles = []
    for x in xs:
        lo, hi = -o.depth / 2 - 40, o.depth / 2 + 40
        for _ in range(40):  # where `inside = -19` crosses x
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if inside(x, mid) < -out else (lo, mid)
        y = (lo + hi) / 2 + rng.normal(0, 0.6)
        lean = rng.normal(0, 0.06, 2)
        poles.append((float(x), float(y), float(height(x, y)), float(lean[0]), float(lean[1])))
    if len(poles) < 2:
        return None
    heading = math.atan2(poles[-1][1] - poles[0][1], poles[-1][0] - poles[0][0])
    line = PowerLine(poles, [float(rng.uniform(0.55, 0.85)) for _ in poles[:-1]], heading)
    # The lowest clearance over the ground, of either conductor in any span.
    best = (np.inf, None)
    for k in range(len(poles) - 1):
        for side in (-1, 1):
            w = line.conductor(k, side, 60)
            gap = w[:, 2] - height(w[:, 0], w[:, 1])
            j = int(np.argmin(gap))
            if gap[j] < best[0]:
                best = (float(gap[j]), w[j])
    line.clearance = {"metres": round(best[0], 3), "at": [round(float(v), 3) for v in best[1]]}
    return line


# --------------------------------------------------------------------------- trig, control, the plot


@dataclass
class Trig:
    mark: np.ndarray  # the disc's centre: the station
    legs: float  # the beacon's legs' spread at the ground (half the square's side)
    apex: float  # height of the legs' meeting on the mast
    mast_top: np.ndarray  # top of the mast (slightly out of plumb)
    turn: float  # radians
    refs: list = field(default_factory=list)  # reference marks: (x, y, z)


def plan_trig(o, rng, inside, height, avoid) -> Trig | None:
    """On the highest ground of the opening, clear of what is in `avoid` (capsules a, b, r)."""
    xs = np.linspace(-o.width / 2 + 8, o.width / 2 - 8, 70)
    ys = np.linspace(-o.depth / 2 + 8, o.depth / 2 - 8, 60)
    gx, gy = np.meshgrid(xs, ys)
    ok = inside(gx, gy) < -12
    pts = np.c_[gx.ravel(), gy.ravel()]
    for a, b, r in avoid:
        ok &= (_seg_dist_many(pts, np.asarray(a), np.asarray(b)) > r + 3).reshape(gx.shape)
    if not ok.any():
        return None
    h = np.where(ok, height(gx, gy), -np.inf)
    j, i = np.unravel_index(int(np.argmax(h)), h.shape)
    x, y = float(gx[j, i]), float(gy[j, i])
    z = float(height(x, y)) + 0.01
    apex = 3.4
    lean = rng.normal(0, 0.012, 2)
    tr = Trig(np.array([x, y, z]), 1.15, apex, np.array([x + lean[0], y + lean[1], z + 4.6]),
              float(rng.uniform(0, math.pi / 2)))
    # Reference marks: three round it, each where nothing is (not on the track, the stream, the fence).
    start = rng.uniform(0, 2 * math.pi)
    for k in range(3):
        for _ in range(60):
            a = start + 2 * math.pi * k / 3 + rng.normal(0, 0.45)
            d = rng.uniform(5.0, 9.0)
            q = np.array([x + d * math.cos(a), y + d * math.sin(a)])
            if all(_seg_dist_many(q[None], np.asarray(a_), np.asarray(b_))[0] > r_ + 1.2 for a_, b_, r_ in avoid):
                break
        tr.refs.append(np.array([q[0], q[1], float(height(*q)) + 0.03]))
    return tr


_seg_dist_many = geom2d.seg_dist_many


def plan_targets(o, rng, inside, avoid, n: int = 6) -> list[np.ndarray]:
    """Drone ground-control targets, spread over the opening (x, y; their z is where they lie)."""
    out = []
    for _ in range(400):
        if len(out) >= n:
            break
        p = np.array([rng.uniform(-o.width / 2 + 5, o.width / 2 - 5), rng.uniform(-o.depth / 2 + 4, o.depth / 2 - 4)])
        if not -30 < float(inside(*p)) < -6:
            continue
        if any(_seg_dist_many(p[None], np.asarray(a), np.asarray(b))[0] < r + 2.5 for a, b, r in avoid):
            continue
        if any(np.linalg.norm(p - q) < 14 for q in out):
            continue
        out.append(p)
    return out


@dataclass
class Plot:
    centre: np.ndarray
    radius: float
    trees: list  # (tree index in site.trees, tag number)


def plan_plot(o, site, avoid) -> Plot | None:
    """A 10 m (horizontal) plot centred 15-30 m into the forest, away from everything else."""
    best, score = None, -1
    rng = np.random.default_rng(o.seed + 505)
    # Trees only (5 m and taller, not shrubs): a plot measures trees of 10 cm DBH and over.
    trees = np.array([[t.x, t.y, t.dbh if (t.height >= 5 and t.kind.habit != "shrub") else 0.0]
                      for t in site.trees]) if site.trees else np.zeros((0, 3))
    for _ in range(300):
        # anywhere in the site's trees, or just beyond its edge (the surveyor walks out to it)
        p = np.array([rng.uniform(-o.width / 2 - 15, o.width / 2 + 15), rng.uniform(-o.depth / 2 - 15, o.depth / 2 + 15)])
        if not 14 < float(site.inside(*p)) < 32:
            continue
        if any(_seg_dist_many(p[None], np.asarray(a), np.asarray(b))[0] < r + 12 for a, b, r in avoid):
            continue
        inside_ = np.hypot(trees[:, 0] - p[0], trees[:, 1] - p[1]) < 10
        n = int(np.sum(inside_ & (trees[:, 2] >= 0.1)))
        if n > score:
            best, score = p, n
    if best is None:
        return None
    d = np.hypot(trees[:, 0] - best[0], trees[:, 1] - best[1])
    # Numbered clockwise from north, as a crew would go round.
    picked = [k for k in np.flatnonzero((d < 10) & (trees[:, 2] >= 0.1))]
    bearing = [math.atan2(trees[k, 0] - best[0], trees[k, 1] - best[1]) % (2 * math.pi) for k in picked]
    order = [k for _, k in sorted(zip(bearing, picked))]
    return Plot(best, 10.0, [(int(k), n + 1) for n, k in enumerate(order)])


# --------------------------------------------------------------------------- the chapel

T_WALL = 0.45


def _rect(w, sill, top, **k):
    return {"width": w, "sill": sill, "spring": top, "arch": "flat", **k}


def _arch(w, sill, spring, **k):
    return {"width": w, "sill": sill, "spring": spring, "arch": "round", **k}


@dataclass
class Church:
    """A mountain monastery chapel, as the moodboard has it: walls rendered ochre outside and dark brick
    within, a dark slate roof, a round tower at its west corner with an open belfry, a spire and a cross,
    a gabled porch, a nave lit by a row of tall narrow windows with a south aisle behind an arcade, a
    raised chancel under a tall figured window, a sacristy, and a cloister walk round a courtyard. The
    rooms join in a loop (porch, nave, cloister, sacristy, chancel, nave), and a stair climbs the tower.

    Everything is in the chapel's own frame (x along the nave, west door at -x; y across, the cloister at
    +y; z up from `ground`, levelled under it) until `world` places it: `centre` its origin, `yaw` the
    turn of its x axis."""
    centre: np.ndarray
    yaw: float
    ground: float
    thick: float = T_WALL
    floor: float = 0.25
    flip: int = 1  # -1: built mirror-image (its cloister on its left, going east)

    # ---- frame
    def axes(self):
        u = np.array([math.cos(self.yaw), math.sin(self.yaw)])
        return u, np.array([-u[1], u[0]]) * self.flip

    def turn(self, local_turn: float) -> float:
        """A turn about z in the frame, as a yaw in the world."""
        return self.yaw + local_turn * self.flip

    def world(self, x, y):
        u, v = self.axes()
        return self.centre + u * x + v * y

    # ---- what it is
    NAVE = (-9.0, 9.0, -4.2, 4.2)
    AISLE = (-9.0, 7.0, -7.2, -4.2)
    PORCH = (-12.2, -9.0, -1.9, 1.9)
    SACRISTY = (4.2, 9.0, 4.2, 8.4)
    CLOISTER = (-9.0, 4.65, 4.2, 16.0)
    COURT = (-5.75, 1.4, 7.0, 12.75)
    TOWER = (-10.75, -5.7, 2.0)  # centre x, y, outer radius
    EAVE, RIDGE = 7.0, 10.4
    AISLE_LOW, AISLE_HIGH = 4.0, 5.7
    CLOISTER_WALL, ARCADE = 4.55, 2.9
    TOWER_TOP = 10.5
    CHANCEL_X, CHANCEL_Z = 6.0, 0.7

    def walls_local(self) -> list[dict]:
        """Each wall: name, a and b (its middle line, outer corner to outer corner; the outside is on the
        right going from a to b), thickness, top ("flat", h) / ("gable", eave, ridge) / ("lean", h_a, h_b),
        finish outside and in, openings (s along it from a, width, sill, spring, arch, and glass or door)."""
        t, h = self.thick, self.thick / 2
        E, R = self.EAVE, self.RIDGE
        W = []

        def wall(name, a, b, top, out, inside, ops=(), thick=t):
            W.append({"name": name, "a": np.array(a, float), "b": np.array(b, float), "thick": thick, "top": top,
                      "out": out, "in": inside, "openings": [dict(o) for o in ops]})

        arc_x = (-6.6, -3.9, -1.2, 1.5, 4.2)
        # Nave.
        wall("nave_s", (-9, -4.2 + h), (9, -4.2 + h), ("flat", E), "Render", "Brick",
             [_arch(2.0, 0.0, 2.9, s=x + 9) for x in arc_x]
             + [_rect(0.6, 5.95, 6.75, s=x + 9, glass=f"clere_s{k}") for k, x in enumerate(arc_x)]
             + [_rect(0.6, 2.2, 5.0, s=17.1, glass="chancel_s")])
        clere_n = (-6.2, -3.6, -1.0, 1.6)
        wall("nave_n", (9, 4.2 - h), (-9, 4.2 - h), ("flat", E), "Render", "Brick",
             [_rect(0.6, 4.75, 6.6, s=9 - x, glass=f"clere_n{k}") for k, x in enumerate(clere_n)]
             + [_arch(1.3, 0.0, 2.3, s=9 + 7.7, door="cloister"), _arch(1.0, 0.0, 2.2, s=9 - 5.3, door="sacristy")]
             + [_rect(0.6, 4.75, 6.6, s=9 - 3.4, glass="clere_n4")])
        wall("nave_e", (9 - h, -4.2), (9 - h, 4.2), ("gable", E, R), "Render", "Brick",
             # The great east window over the altar: a mural in glass the width of the chancel's middle, so the
             # morning fills the chapel with its colours.
             [_arch(3.0, 2.1, 6.6, s=4.2, glass="figure")])
        wall("nave_w", (-9 + h, 4.2), (-9 + h, -4.2), ("gable", E, R), "Render", "Brick",
             [_arch(1.6, 0.0, 2.7, s=4.2, door="west"), {"width": 2.4, "sill": 0, "spring": 6.1, "arch": "circle",
                                                          "s": 4.2, "glass": "oculus_w"}])
        # The south aisle, behind the arcade: the row of tall windows.
        win_x = (-7.3, -4.8, -2.3, 0.2, 2.7, 5.2)
        wall("aisle_s", (-9, -7.2 + h), (7, -7.2 + h), ("flat", self.AISLE_LOW), "Render", "Brick",
             # The middle one wider, for the robin in it to be seen from the nave.
             [_rect(1.2 if k == 2 else 0.55, 0.95, 3.45, s=x + 9, glass=f"aisle_{k}") for k, x in enumerate(win_x)])
        wall("aisle_e", (7 - h, -7.2), (7 - h, -4.2), ("lean", self.AISLE_LOW, self.AISLE_HIGH), "Render", "Brick",
             [_rect(0.5, 1.4, 3.1, s=1.5, glass="aisle_e")])
        wall("aisle_w", (-9 + h, -4.2), (-9 + h, -7.2), ("lean", self.AISLE_HIGH, self.AISLE_LOW), "Render", "Brick",
             [_arch(1.0, 0.0, 2.2, s=1.5, door="tower")])
        # The porch: the way in through its gable to the west, in line with the nave's west door and
        # open to the track (on its south side it faced the tower across a passage too tight to walk
        # into); an arched window on its south side.
        wall("porch_w", (-12.2 + h, 1.9), (-12.2 + h, -1.9), ("gable", 3.2, 4.9), "Render", "Render",
             [_arch(1.3, 0.0, 2.3, s=1.9, door="porch")])
        wall("porch_s", (-12.2, -1.9 + h), (-9, -1.9 + h), ("flat", 3.2), "Render", "Render",
             [_arch(0.7, 1.15, 2.45, s=1.6, glass="porch")])
        wall("porch_n", (-9, 1.9 - h), (-12.2, 1.9 - h), ("flat", 3.2), "Render", "Render",
             [_rect(0.5, 1.2, 2.4, s=1.6, glass="porch_n")])
        # The sacristy, off the chancel.
        wall("sac_e", (9 - h, 4.2), (9 - h, 8.4), ("lean", 4.4, 3.4), "Render", "Lime")
        wall("sac_n", (9, 8.4 - h), (4.2, 8.4 - h), ("flat", 3.4), "Render", "Lime", [_rect(0.6, 1.2, 2.6, s=2.4, glass="sac")])
        wall("sac_w", (4.2 + h, 8.4), (4.2 + h, 4.2), ("lean", 3.4, 4.4), "Lime", "Lime",
             [_arch(1.0, 0.0, 2.2, s=8.4 - 5.8, door="sac_cloister")])
        # The cloister: outer walls, and the arcades round the courtyard (parapet, then arches).
        cw = self.CLOISTER_WALL
        wall("cl_w", (-9 + h, 16.0), (-9 + h, 4.2), ("flat", cw), "Render", "Lime",
             [_rect(0.5, 1.3, 2.6, s=16.0 - y, glass=f"cl_w{k}") for k, y in enumerate((7.0, 10.0, 13.0))])
        wall("cl_n", (4.65, 16.0 - h), (-9, 16.0 - h), ("flat", cw), "Render", "Lime",
             [_rect(0.5, 1.3, 2.6, s=4.65 - x, glass=f"cl_n{k}") for k, x in enumerate((1.8, -1.2, -4.2, -7.0))])
        wall("cl_e", (4.2 + h, 8.4), (4.2 + h, 16.0), ("flat", cw), "Render", "Lime",
             [_rect(0.5, 1.3, 2.6, s=y - 8.4, glass=f"cl_e{k}") for k, y in enumerate((10.6, 13.6))])
        x0, x1, y0, y1 = self.COURT
        ta = 0.32
        arcs = lambda span, door_at=None: [  # noqa: E731
            _arch(1.1, 0.0 if (door_at is not None and k == door_at) else 0.55, 2.0, s=0.75 + 1.5 * k + (span - 0.75 * 2 - 1.5 * int((span - 1.5) / 1.5)) / 2)
            for k in range(int((span - 1.5) / 1.5) + 1)]
        sx, sy = x1 - x0 + 2 * ta, y1 - y0 + 2 * ta
        wall("arc_s", (x0 - ta, y0 - ta / 2), (x1 + ta, y0 - ta / 2), ("flat", self.ARCADE), "Lime", "Lime", arcs(sx, 2), ta)
        wall("arc_n", (x1 + ta, y1 + ta / 2), (x0 - ta, y1 + ta / 2), ("flat", self.ARCADE), "Lime", "Lime", arcs(sx, 2), ta)
        wall("arc_w", (x0 - ta / 2, y1 + ta), (x0 - ta / 2, y0 - ta), ("flat", self.ARCADE), "Lime", "Lime", arcs(sy), ta)
        wall("arc_e", (x1 + ta / 2, y0 - ta), (x1 + ta / 2, y1 + ta), ("flat", self.ARCADE), "Lime", "Lime", arcs(sy), ta)
        for w in W:
            w["span"] = float(np.linalg.norm(w["b"] - w["a"]))
        return W

    def walls(self) -> list[dict]:
        """The walls in the world (a, b in site coordinates), as the Blender step and the lights take them."""
        out = []
        for w in self.walls_local():
            w2 = dict(w)
            w2["a"], w2["b"] = self.world(*w["a"]), self.world(*w["b"])
            if self.flip < 0:  # mirrored: the outside is on the right going the other way
                w2["a"], w2["b"] = w2["b"], w2["a"]
                w2["openings"] = [{**o, "s": w["span"] - o["s"]} for o in w["openings"]]
                top = w["top"]
                if top[0] == "lean":
                    w2["top"] = ("lean", top[2], top[1])
            w2["gable"] = w["top"][0] == "gable"
            out.append(w2)
        return out

    def tower(self) -> dict:
        tx, ty, r = self.TOWER
        u, v = self.axes()
        out = {"centre": self.world(tx, ty), "r": r, "thick": self.thick, "top": self.TOWER_TOP,
               "landing": 8.0, "openings": [
                    {"angle": 0.0, **_arch(1.0, 0.0, 2.2, door="tower")},
                    {"angle": math.pi, "width": 0.55, "sill": 0, "spring": 3.6, "arch": "circle", "glass": "tower_o1"},
                    {"angle": math.pi * 0.55, "width": 0.6, "sill": 0, "spring": 8.9, "arch": "circle", "glass": "tower_o2"},
                    {"angle": math.pi * 1.45, "width": 0.6, "sill": 0, "spring": 8.9, "arch": "circle", "glass": "tower_o3"},
                    {"angle": math.pi, "width": 0.6, "sill": 0, "spring": 8.9, "arch": "circle", "glass": "tower_o4"}]}
        for o in out["openings"]:  # its direction in the world
            o["dir"] = u * math.cos(o["angle"]) + v * math.sin(o["angle"])
        return out

    def door(self):
        """The west door's middle on the ground, and the way out of it."""
        u, _ = self.axes()
        return self.world(-12.2, 0.0), -u

    def footprint_local(self) -> list[tuple]:
        return [self.NAVE, self.AISLE, self.PORCH, self.SACRISTY, self.CLOISTER,
                (self.TOWER[0] - 2.0, self.TOWER[0] + 2.0, self.TOWER[1] - 2.0, self.TOWER[1] + 2.0)]

    def footprint_corners(self) -> np.ndarray:
        pts = []
        for x0, x1, y0, y1 in self.footprint_local():
            pts += [self.world(x, y) for x in (x0, x1) for y in (y0, y1)]
        return np.array(pts)

    def capsules(self, pad: float = 0.0) -> list:
        """Each block of it as a capsule (end, end, radius), grown by `pad`: to keep other things off it (its
        churchyard too)."""
        out = []
        for x0, x1, y0, y1 in self.footprint_local() + [self.YARD]:
            if x1 - x0 >= y1 - y0:
                r = (y1 - y0) / 2
                out.append((self.world(x0 + r, (y0 + y1) / 2), self.world(x1 - r, (y0 + y1) / 2), r + pad))
            else:
                r = (x1 - x0) / 2
                out.append((self.world((x0 + x1) / 2, y0 + r), self.world((x0 + x1) / 2, y1 - r), r + pad))
        return out

    def clear_capsules(self) -> list:
        """Where no grass grows: under its roofs (the courtyard keeps its grass)."""
        out = [c for c in self.capsules(0.3)[:4]]
        x0, x1, y0, y1 = self.CLOISTER
        cx0, cx1, cy0, cy1 = self.COURT
        for a, b in (((x0, y0 + 1.4), (x1, y0 + 1.4)), ((x0, y1 - 1.4), (x1, y1 - 1.4)),
                     ((x0 + 1.4, y0), (x0 + 1.4, y1)), ((x1 - 1.4, y0), (x1 - 1.4, y1))):
            out.append((self.world(*a), self.world(*b), 1.6))
        tx, ty, r = self.TOWER
        out.append((self.world(tx, ty), self.world(tx, ty), r + 0.3))
        return out

    def clearance(self, q) -> float:
        """How far a point (in the world) is outside the building (negative inside it)."""
        u, v = self.axes()
        rel = np.asarray(q, float) - self.centre
        x, y = float(rel @ u), float(rel @ v)
        best = 1e9
        for x0, x1, y0, y1 in self.footprint_local():
            dx, dy = max(x0 - x, 0, x - x1), max(y0 - y, 0, y - y1)
            d = math.hypot(dx, dy) if (dx or dy) else -min(x - x0, x1 - x, y - y0, y1 - y)
            best = min(best, d)
        return best

    def bare(self, xy: np.ndarray, margin: float = 0.5) -> np.ndarray:
        """Which points (world, [n, 2]) lie on the building or within `margin` of it: no grass there (the
        courtyard aside)."""
        u, v = self.axes()
        rel = np.asarray(xy, float) - self.centre
        x, y = rel @ u, rel @ v
        out = np.zeros(len(xy), bool)
        for x0, x1, y0, y1 in self.footprint_local()[:5]:
            out |= (x > x0 - margin) & (x < x1 + margin) & (y > y0 - margin) & (y < y1 + margin)
        tx, ty, r = self.TOWER
        out |= np.hypot(x - tx, y - ty) < r + margin
        cx0, cx1, cy0, cy1 = self.COURT
        court = (x > cx0 + margin) & (x < cx1 - margin) & (y > cy0 + margin) & (y < cy1 - margin)
        return out & ~court

    YARD = (10.6, 17.2, -6.4, 3.6)

    def yard_local(self, rng) -> dict:
        """The churchyard east of the chancel: its low wall's box, its gate's span on the west side, and its
        graves in rows: (x, y, headstone or cross, lean)."""
        x0, x1, y0, y1 = self.YARD
        graves = []
        for x in (12.0, 13.6, 15.2):
            for y in np.arange(y0 + 1.0, y1 - 0.6, 1.45):
                if rng.random() < 0.15:
                    continue
                graves.append((x + float(rng.normal(0, 0.08)), float(y + rng.normal(0, 0.08)),
                               "cross" if rng.random() < 0.3 else "stone", float(rng.normal(0, 0.05))))
        return {"box": self.YARD, "gate": (-1.2, 0.4), "graves": graves}

    def path_local(self) -> list[tuple]:
        """Flagstones from the end of the track to the porch's door in its west gable."""
        return [(-19.0, -0.8), (-16.6, -0.5), (-14.2, -0.2), (-12.7, 0.0)]

    def plants_local(self) -> list[tuple]:
        """Where tall spruces stand close round it (x, y), as round a mountain chapel."""
        return [(-16.0, -9.6), (-16.8, 4.0), (-6.2, -11.8), (2.6, -12.0), (12.2, -10.0), (16.0, 7.8),
                (13.0, 13.6), (-14.0, 13.4), (-3.0, 20.6), (6.4, 20.2), (-15.6, 19.0), (19.6, -2.0)]

    def destinations_local(self) -> list[tuple]:
        """Where a crew goes inside it: the nave, the courtyard, the sacristy, the tower's foot."""
        return [(0.0, 0.0), (-2.2, 9.9), (6.6, 6.3), (self.TOWER[0], self.TOWER[1])]

    def barriers(self) -> list:
        """The walls as capsules a walker cannot cross, open where a door or an arch comes down to the floor."""
        out = []
        for w in self.walls():
            a, b = w["a"], w["b"]
            u = (b - a) / np.linalg.norm(b - a)
            r = w["thick"] / 2
            gaps = sorted((o["s"] - o["width"] / 2, o["s"] + o["width"] / 2) for o in w["openings"] if o["sill"] < 0.3
                          and o["arch"] != "circle")
            s0 = 0.0
            for lo, hi in gaps + [(w["span"], w["span"])]:
                if lo - r > s0 + 0.01:
                    out.append((a + u * (s0 + r), a + u * (lo - r), r))
                s0 = hi + r
        x0, x1, y0, y1 = self.YARD
        for a_, b_ in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, 0.4)),
                       ((x0, -1.2), (x0, y0))):
            out.append((self.world(*a_), self.world(*b_), 0.25))
        tw = self.tower()
        c, rr = tw["centre"], tw["r"] - self.thick / 2
        u, v = self.axes()
        for k in range(24):
            a0, a1 = 2 * math.pi * k / 24, 2 * math.pi * (k + 1) / 24
            if a0 < 0.25 or a1 > 2 * math.pi - 0.25:
                continue  # its doorway, towards the aisle
            out.append((c + (u * math.cos(a0) + v * math.sin(a0)) * rr, c + (u * math.cos(a1) + v * math.sin(a1)) * rr,
                        self.thick / 2))
        return out

    # ---- inside
    def chairs_local(self, rng=None) -> list[tuple]:
        """The seating: (kind, x, y, z, turn, fall). Kind "pew" (length 2.6) or "chair"; fall 0 standing, 3
        upside down on top of another (z its base). Pews in the front rows, chairs in rows behind, all a
        little out of true as they are left after use; a stack of spare chairs by the west wall; the choir's
        chairs facing across the chancel."""
        rng = rng or np.random.default_rng(5)
        out = []
        f = self.floor
        j = lambda s_: float(rng.normal(0, s_))  # noqa: E731
        for x in (4.4, 3.45, 2.5, 1.55, 0.6):
            for side in (-1, 1):
                out.append(("pew", x + j(0.025), side * 2.1 + j(0.02), f, j(0.012), 0))
        for row in range(6):
            x = -5.9 + row * 0.95
            for side in (-1, 1):
                for k in range(5):
                    out.append(("chair", x + j(0.03), side * (0.75 + k * 0.54 + 0.27) + j(0.025), f, j(0.05), 0))
        for sy in (-3.25, -2.7):  # spare chairs stacked by the west wall
            t0 = j(0.04)
            out.append(("chair", -8.15, sy, f, t0, 0))
            out.append(("chair", -8.15, sy, f + 0.47, t0 + j(0.03), 3))
        for side in (-1, 1):
            for k in range(4):
                out.append(("chair", 6.5 + k * 0.56 + j(0.02), side * 2.9, self.CHANCEL_Z, -side * math.pi / 2 + j(0.04), 0))
        return out

    def debris_local(self, rng) -> list[tuple]:
        """Fallen plaster and brick along the walls inside: (x, y, z, size)."""
        out = []
        for _ in range(10):
            side = rng.choice([-1, 1])
            x = float(rng.uniform(-8.4, 8.4))
            y = side * float(rng.uniform(3.2, 3.7)) if rng.random() < 0.6 else float(rng.uniform(-6.7, -6.2))
            z = self.CHANCEL_Z if x > self.CHANCEL_X else self.floor
            out.append((x, y, z, float(rng.uniform(0.04, 0.16))))
        return out

    def paintings(self) -> list[dict]:
        """The paintings on the walls, in the world: each its name, its canvas's middle (on the wall's inner
        face), the direction along the wall, the one out into the room, and its canvas's width and height."""
        u, v = self.axes()
        out = []
        # An Ecce Homo on the nave's north wall, between the sacristy's door and the cloister's, at eye level
        # for someone walking up the nave.
        for name, x, z, w, h in (("ecce_homo", -1.0, 2.35, 0.8, 1.05),):
            q = self.world(x, 4.2 - self.thick)
            out.append({"name": name, "centre": [float(q[0]), float(q[1]), float(self.ground + self.floor + z)],
                        # Along: to the right of someone facing it (the frame may be mirrored, so not just -u).
                        "along": [float(v[1]), float(-v[0])], "into": [float(-v[0]), float(-v[1])],
                        "width": w, "height": h})
        return out

    def candles_local(self, rng) -> tuple[list, list]:
        """Candles (x, y, z, height, radius) and lanterns (x, y, z, hung from z or 0), in the frame."""
        candles = []
        for _ in range(9):  # on the altar
            candles.append((8.0 + rng.normal(0, 0.12), rng.normal(0, 0.55), self.CHANCEL_Z + 1.0,
                            float(rng.uniform(0.08, 0.36)), float(rng.uniform(0.018, 0.034))))
        for _ in range(7):  # guttering on the chancel step
            candles.append((self.CHANCEL_X + rng.uniform(0.05, 0.3), rng.uniform(-3.2, 3.2), self.CHANCEL_Z,
                            float(rng.uniform(0.05, 0.22)), float(rng.uniform(0.02, 0.032))))
        for _ in range(5):  # before the side altar at the aisle's east end
            candles.append((6.2 + rng.normal(0, 0.15), -5.7 + rng.normal(0, 0.35), self.floor + 0.95,
                            float(rng.uniform(0.06, 0.25)), float(rng.uniform(0.018, 0.03))))
        lanterns = [(-10.6, 0.0, self.floor, 0.0), (6.2, -6.6, self.floor, 0.0), (7.5, 7.0, self.floor + 0.8, 0.0),
                    (0.0, 0.0, self.EAVE - 1.6, self.EAVE + 0.2)]
        for x in (-6.4, -3.2, 3.2, 6.4):  # and more hung down the nave, over the middle walk, from the trusses
            lanterns.append((x, 0.0, self.EAVE - 1.6 + 0.25 * math.sin(x), self.EAVE + 0.2))
        for x, y in ((-7.6, 5.5), (-7.6, 10.0), (-7.6, 14.6), (-2.2, 14.6), (2.9, 14.6), (2.9, 10.0), (-2.2, 5.5)):
            lanterns.append((x, y, 2.85, 3.78))  # hung down the walks, from the roof's underside
        lanterns.append((self.TOWER[0], self.TOWER[1] - 0.7, 8.0 + 0.06, 0.0))  # on the tower's landing
        for k in range(4):  # on the tower stair's treads, every few turns, up to the landing
            step = 8 + 10 * k
            a = 0.55 + 0.26 * step
            lanterns.append((self.TOWER[0] + 1.05 * math.cos(a), self.TOWER[1] + 1.05 * math.sin(a),
                             self.floor + 0.18 * (step + 1), 0.0))
        for k in range(3):  # and hung in the stairwell from the landing, on long chains
            a = 2.1 * k
            lanterns.append((self.TOWER[0] + 0.3 * math.cos(a), self.TOWER[1] + 0.3 * math.sin(a),
                             2.4 + 2.0 * k, 8.0 - 0.05))
        lanterns += [(5.9, -6.6, self.floor, 0.0), (-6.0, -6.6, self.floor, 0.0)]  # down the aisle
        for dx in (-0.95, 0.95):  # either side of the porch's door, hung from iron brackets
            lanterns.append((-10.6 + dx, -2.35, 2.05, 2.55))
        for _ in range(5):  # at the foot of the tower's stair
            candles.append((self.TOWER[0] + rng.normal(0, 0.35), self.TOWER[1] + rng.normal(0, 0.35), self.floor,
                            float(rng.uniform(0.06, 0.3)), float(rng.uniform(0.02, 0.032))))
        return candles, lanterns


#: The chapel's clearing: open ground this far round its middle, and the knoll it stands on.
CLEARING, HILL, HILL_TOP, HILL_FOOT = 26.0, 2.6, 19.0, 38.0


def church_job(ch: Church, rng) -> dict:
    """Everything the Blender step needs to build the chapel, in the world (walls, tower, candles) or in the
    chapel's frame (roofs, floors, trusses, furniture: `chapel.ch_world` places them)."""
    E, R, t = ch.EAVE, ch.RIDGE, ch.thick
    k = (R - E) / 4.2
    roofs = []

    def plane(e0, e1, t0, t1):
        roofs.append({"kind": "plane", "corners": [e0, e1, t0, t1]})

    for sgn in (-1, 1):  # the nave
        ye, ze = sgn * 4.65, E + 0.15 - k * 0.45
        plane((-9.35, ye, ze), (9.35, ye, ze), (-9.35, 0.0, R + 0.15), (9.35, 0.0, R + 0.15))
        roofs[-1]["gutter"] = True
    ka = (ch.AISLE_HIGH - ch.AISLE_LOW) / 3.0
    plane((-9.35, -7.65, ch.AISLE_LOW + 0.12 - ka * 0.45), (7.35, -7.65, ch.AISLE_LOW + 0.12 - ka * 0.45),
          (-9.35, -4.2, ch.AISLE_HIGH + 0.12), (7.35, -4.2, ch.AISLE_HIGH + 0.12))
    roofs[-1]["gutter"] = True
    kp = (4.9 - 3.2) / 1.9
    for sgn in (-1, 1):  # the porch
        plane((-12.55, sgn * 2.25, 3.32 - kp * 0.35), (-9.0, sgn * 2.25, 3.32 - kp * 0.35), (-12.55, 0, 5.02), (-9.0, 0, 5.02))
    ks = (4.4 - 3.4) / 4.2
    plane((4.0, 8.8, 3.52 - ks * 0.4), (9.35, 8.8, 3.52 - ks * 0.4), (4.0, 4.2, 4.52), (9.35, 4.2, 4.52))
    roofs[-1]["gutter"] = True
    x0, x1, y0, y1 = ch.COURT
    ta, cw, ar = 0.32, ch.CLOISTER_WALL, ch.ARCADE

    # The cloister's walks: four lean-to roofs of one height and pitch, each cut as a trapezoid mitred at
    # 45 degrees at the corners, so neighbours meet along the corners' diagonals (valleys) as they do built.
    ox0, ox1, oy0, oy1 = -8.55, 4.2, 4.2, 15.55  # the walks' outer faces
    d_arc = (y0 - ta / 2) - oy0  # out to the arcades' middle lines (the same all round)
    z_top, z_arc = cw - 0.1, ar + 0.1
    slope = (z_top - z_arc) / d_arc
    de = d_arc + ta / 2 + 0.3
    ze = z_top - slope * de
    plane((ox0 + de, oy0 + de, ze), (ox1 - de, oy0 + de, ze), (ox0, oy0, z_top), (ox1, oy0, z_top))  # south
    plane((ox1 - de, oy1 - de, ze), (ox0 + de, oy1 - de, ze), (ox1, oy1, z_top), (ox0, oy1, z_top))  # north
    plane((ox0 + de, oy1 - de, ze), (ox0 + de, oy0 + de, ze), (ox0, oy1, z_top), (ox0, oy0, z_top))  # west
    plane((ox1 - de, oy0 + de, ze), (ox1 - de, oy1 - de, ze), (ox1, oy0, z_top), (ox1, oy1, z_top))  # east
    tx, ty, tr = ch.TOWER
    roofs.append({"kind": "cone", "centre": (tx, ty), "r0": tr + 0.3, "z0": ch.TOWER_TOP - 0.05, "r1": 1.3, "z1": 12.4})
    roofs.append({"kind": "cone", "centre": (tx, ty), "r0": 1.55, "z0": 14.15, "r1": 0.12, "z1": 15.35})
    floors = [("FloorBrick", (-8.55, 8.55, -3.75, 3.75, ch.floor)), ("FloorBrick", (5.6, 6.0, -3.75, 3.75, 0.475)),
              ("FloorBrick", (6.0, 8.55, -3.75, 3.75, ch.CHANCEL_Z)), ("FloorBrick", (-8.55, 6.55, -6.75, -3.75, ch.floor)),
              ("FloorBrick", (-11.75, -9.0, -1.45, 1.45, ch.floor)), ("FloorBrick", (4.65, 8.55, 4.2, 7.95, ch.floor)),
              ("FloorBrick", (tx - 1.1, tx + 1.1, ty - 1.1, ty + 1.1, ch.floor)),
              ("FloorStone", (-8.55, 4.2, 4.2, y0 - ta, 0.15)), ("FloorStone", (-8.55, 4.2, y1 + ta, 15.55, 0.15)),
              ("FloorStone", (-8.55, x0 - ta, y0 - ta, y1 + ta, 0.15)), ("FloorStone", (x1 + ta, 4.2, y0 - ta, y1 + ta, 0.15))]
    trusses = []
    for x in np.linspace(-7.6, 7.6, 7):
        for sgn in (-1, 1):
            trusses.append(((x, sgn * 3.75, E + 0.1), (x, 0.0, R - 0.1), 0.2, 0.08))
        trusses.append(((x, -3.75, E + 0.06), (x, 3.75, E + 0.06), 0.22, 0.12))
        trusses.append(((x, 0.0, E + 0.12), (x, 0.0, R - 0.12), 0.14, 0.14))
        cz = E + 1.8
        cd = (R - cz) / k
        trusses.append(((x, -cd, cz), (x, cd, cz), 0.16, 0.07))
    for sgn in (-1, 1):
        for d in (1.3, 2.7):
            trusses.append(((-9.0, sgn * d, R + 0.15 - k * d - 0.12), (9.0, sgn * d, R + 0.15 - k * d - 0.12), 0.1, 0.14))
    trusses.append(((-9.0, 0.0, R + 0.02), (9.0, 0.0, R + 0.02), 0.12, 0.2))
    for x in np.arange(-8.2, 6.6, 1.6):  # the aisle's rafters
        trusses.append(((x, -6.75, ch.AISLE_LOW + 0.05), (x, -4.2, ch.AISLE_HIGH + 0.02), 0.15, 0.07))
    for x in np.arange(ox0 + d_arc + 0.4, ox1 - d_arc, 1.5):  # the cloister's, short of the mitred corners
        trusses.append(((x, oy0, z_top - 0.06), (x, y0 - ta, z_arc - 0.05), 0.13, 0.06))
        trusses.append(((x, oy1, z_top - 0.06), (x, y1 + ta, z_arc - 0.05), 0.13, 0.06))
    for y in np.arange(oy0 + d_arc + 0.4, oy1 - d_arc, 1.5):
        trusses.append(((ox0, y, z_top - 0.06), (x0 - ta, y, z_arc - 0.05), 0.13, 0.06))
        trusses.append(((ox1, y, z_top - 0.06), (x1 + ta, y, z_arc - 0.05), 0.13, 0.06))
    furniture = [("altar", (8.0, 0.0, ch.CHANCEL_Z, 0.85, 2.0, 1.0)), ("wood", (6.4, -2.3, ch.CHANCEL_Z, 0.4, 0.45, 1.15)),
                 ("altar", (6.25, -5.7, ch.floor, 0.55, 1.3, 0.92)), ("wood", (6.6, 7.0, ch.floor, 0.8, 1.6, 0.78)),
                 ("wood", (8.25, 5.4, ch.floor, 0.5, 1.4, 2.0)), ("wood", (-2.2, 4.95, 0.15, 1.8, 0.38, 0.45)),
                 ("wood", (-7.95, 10.0, 0.15, 0.38, 1.8, 0.45)), ("wood", (-10.6, 1.15, ch.floor, 2.0, 0.34, 0.45)),
                 ("well", ((x0 + x1) / 2, (y0 + y1) / 2, 0.0, 1.4, 1.4, 0.7))]  # the courtyard's well
    candles, lanterns = ch.candles_local(rng)
    G = ch.ground

    def w3(x, y, z):
        q = ch.world(x, y)
        return [float(q[0]), float(q[1]), float(G + z)]

    return {"centre": ch.centre, "yaw": ch.yaw, "flip": ch.flip, "ground": ch.ground, "floor": ch.floor,
            "chancel_x": ch.CHANCEL_X, "chancel_z": ch.CHANCEL_Z, "walls": ch.walls(), "tower": ch.tower(),
            "roofs": roofs, "floors": floors, "trusses": trusses, "furniture": furniture,
            "belfry": {"base": 12.45, "top": 14.05, "ring": 1.0, "spire": (15.2, 17.6)},
            # Vines: (face, colonies, reach, ivy or creeper, climbing or trailing from the eaves), spread round.
            "ivy": {"porch_w": [(1, 1, 0.8, "ivy", "climb")], "porch_s": [(1, 1, 0.6, "creeper", "climb")],
                    "aisle_s": [(1, 2, 0.5, "creeper", "climb"), (1, 2, 0.4, "ivy", "hang")],
                    "nave_w": [(1, 2, 0.5, "ivy", "climb"), (1, 1, 0.3, "ivy", "hang")],
                    "nave_e": [(1, 2, 0.6, "ivy", "climb")], "sac_n": [(1, 2, 0.7, "creeper", "climb")],
                    "cl_w": [(1, 2, 0.5, "ivy", "climb"), (1, 1, 0.35, "creeper", "hang")],
                    "cl_n": [(1, 2, 0.6, "ivy", "climb")], "cl_e": [(1, 1, 0.5, "creeper", "climb")],
                    "arc_n": [(1, 1, 0.8, "ivy", "climb")], "arc_e": [(1, 1, 0.8, "creeper", "climb")],
                    "arc_s": [(1, 1, 0.9, "ivy", "hang")]},
            "seating": ch.chairs_local(np.random.default_rng(int(rng.integers(1 << 30)))),
            "debris": ch.debris_local(rng), "boarded": [],
            "grounded": ["nave_e", "nave_w", "aisle_s", "aisle_e", "aisle_w", "porch_w", "porch_s", "porch_n", "sac_e",
                         "sac_n", "cl_w", "cl_n", "cl_e"],
            "upper": ["nave_s", "nave_n"],
            "yard": ch.yard_local(rng), "path": ch.path_local(),
            "paintings": ch.paintings(),
            "candles": [[*w3(x, y, z), h, r] for x, y, z, h, r in candles],
            "lanterns": [[*w3(x, y, z), (G + hz) if hz else 0.0] for x, y, z, hz in lanterns]}


def plan_church(o, rng, inside, height, stream, ruin) -> Church:
    """Deep in the forest, well away from the stream and the ruin, its porch towards the way out of the
    trees: a site for a clearing on a knoll. `inside` is how far into the forest a point is. Every
    forest has its chapel (and the great east window): where no place is that deep in and that far
    from the rest (a forest round a clearing), the nearest to it that is."""
    # (how far into the forest, how far from the stream and ruin): as asked, then less and less
    for band, apart in (((CLEARING + 7, CLEARING + 22), CLEARING + 6), ((2.0, np.inf), CLEARING + 6),
                        ((-np.inf, np.inf), CLEARING), ((-np.inf, np.inf), -np.inf)):  # fmt: skip
        found = _church_site(o, rng, inside, stream, ruin, band, apart)
        if found is not None:
            return found
    raise RuntimeError("no room for the chapel on the site")


def _church_site(o, rng, inside, stream, ruin, band, apart) -> Church | None:
    best = None
    for _ in range(600):
        c = np.array([rng.uniform(-o.width / 2 + 14, o.width / 2 - 14), rng.uniform(-o.depth / 2, o.depth / 2 - 14)])
        d_in = float(inside(*c))
        if not band[0] < d_in < band[1]:
            continue
        e = 0.5
        g = np.array([inside(c[0] + e, c[1]) - inside(c[0] - e, c[1]), inside(c[0], c[1] + e) - inside(c[0], c[1] - e)])
        g /= max(np.linalg.norm(g), 1e-9)
        u = g  # its x (west door to east end) into the forest: the porch faces out
        yaw = math.atan2(u[1], u[0])
        for flip in (1, -1):
            ch = Church(np.zeros(2), yaw, 0.0, flip=flip)
            off = ch.world(-1.75, 4.35)  # the middle of its footprint, from its origin
            ch.centre = c - off
            pts = ch.footprint_corners()
            if np.any(np.abs(pts[:, 0]) > o.width / 2 + o.backdrop - 22) or np.any(pts[:, 1] > o.depth / 2 + o.backdrop - 22):
                continue
            clear = 1e9
            if stream is not None:
                clear = float(np.min(np.linalg.norm(stream.centre - c, axis=1)))
            if ruin is not None:
                clear = min(clear, float(np.linalg.norm(np.asarray(ruin.centre) - c)) - 4)
            if clear < apart:
                continue
            score = clear - 0.6 * abs(d_in - 30) - 0.05 * abs(c[0]) + rng.uniform(0, 2)
            if best is None or score > best[0]:
                best = (score, ch, c)
    if best is None:
        return None
    ch, c = best[1], best[2]
    ch.clearing = c
    return ch


def raise_knoll(ch: Church, gx, gy, heights, into):
    """The knoll under the chapel and the clearing round it: the ground raised, levelled under the
    building, and the forest pushed back (`into`, how far into the forest each point is)."""
    c = ch.clearing
    d = np.hypot(gx - c[0], gy - c[1])
    t = np.clip((HILL_FOOT - d) / (HILL_FOOT - HILL_TOP), 0, 1)
    heights = heights + HILL * t * t * (3 - 2 * t)
    into = np.minimum(into, d - CLEARING)
    return heights, into


# --------------------------------------------------------------------------- the adit

#: An old gold-mine adit's tunnel: floor width, wall height and crown height (m): room for a surveyor
#: carrying a pole and receiver upright (2.2 m with the receiver) under its timber sets, with strider's
#: walker's 0.25 m from anything, where the rough rock comes in most; the floor's rise inward (so water
#: drains out); the shaft's side (m).
ADIT_W, ADIT_WALL, ADIT_H = 2.6, 2.2, 3.0
ADIT_RISE = 1 / 80
ADIT_SHAFT = 1.3
#: The lighting cable: across from the crown (m, to the left going in), and the bulbs' height over the floor.
BULB_T, BULB_Z = 0.35, 2.6
#: The cavern the tunnel opens into at its end, an old stope where the reef was worked out: its half
#: length (on along the tunnel), half width, and height over its floor (m).
CAVE_RX, CAVE_RY, CAVE_RZ = 4.2, 3.4, 4.5
#: The hill raised over it: height over the floor at the tunnel and how far it spreads (m).
HILL_H, HILL_R = 7.5, 11.0
CUT_LEN, CUT_HALF = 10.0, 1.6  # the cutting that leads in: length, floor half-width (m)


@dataclass
class Adit:
    """An old gold-mine adit: a level tunnel driven into a hillside, its mouth framed in timber at the
    end of a cutting, rails running out to a spoil heap. It bends, so the daylight is lost behind
    whoever walks in; a shaft rises from it to the hilltop. Its survey marks are spads (pins) in the
    roof, as underground surveys are marked where no GNSS reaches. `centre` runs from the mouth to the
    face, on the floor's centre; `heading` is into the hill."""

    portal: np.ndarray
    heading: float
    floor: float
    centre: np.ndarray
    shaft_at: int
    spoil: np.ndarray
    turn: float
    marks: list = field(default_factory=list)  # (name, x, y): spads in the roof over these points
    #: The lights, bulbs hung from a cable along the roof: (x, y, z of the bulb's middle, lit or broken).
    bulbs: list = field(default_factory=list)
    #: Survey control in open sky for a traverse in: (name, x, y), a brass disc in concrete each, CP1 by the
    #: cutting, CP2 well out from it to orient on.
    control: list = field(default_factory=list)
    #: Settlement points on the hill over the tunnel: (name, x, y), a nail in a peg.
    settlement: list = field(default_factory=list)
    #: Convergence monitoring: a ring of prisms every few metres in, (m in, how far it has closed since
    #: the prisms were put in, mm).
    rings: list = field(default_factory=list)
    spoil_volume: float = 0.0  # m3 of spoil heaped (as the ground has it)
    #: The cavern at the tunnel's end: (x, y of its middle, heading of its length, floor height).
    cavern: tuple | None = None

    def cave_axes(self):
        h = self.cavern[2]
        return np.array([math.cos(h), math.sin(h)]), np.array([-math.sin(h), math.cos(h)])

    def axes(self):
        u = np.array([math.cos(self.heading), math.sin(self.heading)])
        return u, np.array([-u[1], u[0]])

    def along(self) -> np.ndarray:
        return np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.centre, axis=0), axis=1))]

    def floor_at(self) -> np.ndarray:
        """The floor's height along the centreline: rising gently inward."""
        return self.floor + self.along() * ADIT_RISE

    def shaft(self) -> np.ndarray:
        return self.centre[self.shaft_at]

    def length(self) -> float:
        return float(self.along()[-1])

    def capsules(self, pad: float = 0.0) -> list:
        """What is kept clear of trees and everything else: the cutting, the spoil heap, the shaft's
        collar, open sky round the control marks (GNSS), the settlement points. The hill over the
        tunnel keeps its trees."""
        u, v = self.axes()
        out = [(self.portal - u * (CUT_LEN + 1.5), self.portal + u * 0.5, CUT_HALF + 2.5 + pad),
               (self.spoil, self.spoil, 5.0 + pad), (self.shaft(), self.shaft(), 2.6 + pad)]
        out += [(np.array([x, y]), np.array([x, y]), 7.0 + pad) for _, x, y in self.control]
        out += [(np.array([x, y]), np.array([x, y]), 0.8) for _, x, y in self.settlement]
        return out


def _adit_centre(portal, heading, turn, straight=(8.0, 9.0), radius=7.0, step=0.25) -> np.ndarray:
    """In from the mouth along `heading`, round a bend of `turn` radians, on to the face."""
    u = np.array([math.cos(heading), math.sin(heading)])
    pts = [portal + u * t for t in np.arange(0, straight[0], step)]
    p0 = pts[-1] + u * step
    side = 1.0 if turn > 0 else -1.0
    v = np.array([-u[1], u[0]]) * side
    c = p0 + v * radius
    n = max(2, int(abs(turn) * radius / step))
    for a in np.linspace(0, abs(turn), n):
        pts.append(c - v * radius * math.cos(a) + u * radius * math.sin(a))
    h2 = heading + turn
    u2 = np.array([math.cos(h2), math.sin(h2)])
    end = pts[-1]
    pts += [end + u2 * t for t in np.arange(step, straight[1] + step / 2, step)]
    return np.array(pts)


def _capsule_gap(p, caps) -> float:
    """How far a point is outside the nearest of some (end, end, radius) capsules (inf for none)."""
    best = np.inf
    for a, b, r in caps:
        best = min(best, geom2d.seg_dist(np.asarray(p, float), np.asarray(a, float)[:2], np.asarray(b, float)[:2]) - r)
    return best


def plan_adit(o, rng, inside, height, avoid) -> Adit:
    """Where the adit goes: in the trees, its mouth facing out of them (towards the opening) at the end
    of a cutting, well clear of everything else (`avoid`: (end, end, radius) capsules). Every forest
    has one: where nowhere is that clear, the clearest place found."""
    best = None
    for _ in range(500):
        # anywhere in the site's trees, or just beyond its edge (the surveyor walks out to it)
        p = np.array([rng.uniform(-o.width / 2 - 15, o.width / 2 + 15), rng.uniform(-o.depth / 2 - 15, o.depth / 2 + 15)])
        d_in = float(inside(*p))
        e = 0.5
        g = np.array([inside(p[0] + e, p[1]) - inside(p[0] - e, p[1]), inside(p[0], p[1] + e) - inside(p[0], p[1] - e)])
        if np.linalg.norm(g) < 1e-6:
            continue
        heading = math.atan2(g[1], g[0]) + rng.uniform(-0.6, 0.6)  # into the trees: the mouth faces out
        turn = float(rng.choice([-1, 1]) * rng.uniform(1.0, 1.4))
        centre = _adit_centre(p, heading, turn)
        u = np.array([math.cos(heading), math.sin(heading)])
        cut = p - u * CUT_LEN
        lim = np.array([o.width / 2 + o.backdrop - 14, o.depth / 2 + o.backdrop - 14])
        if np.any(np.abs(centre) > lim) or np.any(np.abs(cut) > lim):
            continue
        clear = min(_capsule_gap(q, avoid) for q in (*centre[::8], cut, p))
        # Its hill spreads HILL_R from the tunnel: room for that first, then some way into the trees.
        score = min(clear, HILL_R + 10.0) - 0.15 * abs(d_in - 16.0) + rng.uniform(0, 1.5)
        if best is None or score > best[0]:
            best = (score, p, heading, turn, centre)
    if best is None:
        raise RuntimeError("no room for the adit on the site")
    _, p, heading, turn, centre = best
    u = np.array([math.cos(heading), math.sin(heading)])
    v = np.array([-u[1], u[0]])
    floor = float(height(*p)) - 0.15
    shaft_at = int(len(centre) * 0.72)
    spoil = p - u * (CUT_LEN + 4.5) + v * (2.0 if turn < 0 else -2.0)  # tipped where the rails end
    marks = []
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(centre, axis=0), axis=1))]
    for k, at in enumerate(np.arange(3.0, s[-1] - 0.5, 5.0)):  # a spad every 5 m, the first by the mouth
        i = int(np.argmin(np.abs(s - at)))
        marks.append((f"A{k + 1}", float(centre[i, 0]), float(centre[i, 1])))
    # A cable along the roof, a little to the left of its crown, a bulb hung from it every 3.5 m;
    # one in five broken.
    tang = np.gradient(centre, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    bulbs = []
    for at in np.arange(2.0, s[-1] - 0.8, 3.5):
        i = int(np.argmin(np.abs(s - at)))
        q = centre[i] + np.array([-tang[i, 1], tang[i, 0]]) * BULB_T
        bulbs.append((float(q[0]), float(q[1]), floor + float(s[i]) * ADIT_RISE + BULB_Z, bool(rng.random() > 0.2)))
    # Control: CP1 beside the cutting's start, on the side away from the spoil; CP2 out of the trees along
    # the cutting's line, 30 m or more off, for a traverse's orientation.
    side = -1.0 if turn < 0 else 1.0
    cp1 = p - u * (CUT_LEN + 2.5) + v * side * (CUT_HALF + 4.5)
    cp2 = p - u * 60.0
    for d in np.arange(30.0, 60.0, 2.0):
        q = p - u * d + v * side * 3.0
        if float(inside(*q)) < -4.0:
            cp2 = q
            break
    control = [("CP1", float(cp1[0]), float(cp1[1])), ("CP2", float(cp2[0]), float(cp2[1]))]
    settlement = [(f"S{k + 1}", float(centre[int(np.argmin(np.abs(s - at)))][0]), float(centre[int(np.argmin(np.abs(s - at)))][1]))
                  for k, at in enumerate(np.arange(4.0, s[-1] - 1.5, 4.0))]
    # The rings: one squeezed hard (where the rock is weakest, near the bend), the others a little or not.
    rings = [(float(at), round(float(rng.uniform(0.0, 4.0)), 1)) for at in np.arange(4.0, s[-1] - 1.5, 6.0)]
    if rings:
        k = int(np.argmin([abs(at - 9.0) for at, _ in rings]))
        rings[k] = (rings[k][0], round(float(rng.uniform(11.0, 16.0)), 1))
    # The cavern: on from the tunnel's end, its middle CAVE_RX less half a metre beyond (the tunnel's
    # mouth opening into its wall); a spad in its crown and two bulbs hung from its roof.
    end_dir = centre[-1] - centre[-5]
    end_dir /= np.linalg.norm(end_dir)
    cave_c = centre[-1] + end_dir * (CAVE_RX - 0.5)
    cave_floor = floor + float(s[-1]) * ADIT_RISE
    cavern = (float(cave_c[0]), float(cave_c[1]), math.atan2(end_dir[1], end_dir[0]), cave_floor)
    marks.append((f"A{len(marks) + 1}", float(cave_c[0]), float(cave_c[1])))
    cl = np.array([-end_dir[1], end_dir[0]])
    for off in (-1.6, 1.4):
        q = cave_c + end_dir * off + cl * 0.6
        bulbs.append((float(q[0]), float(q[1]), cave_floor + 3.0, True))
    ad = Adit(p, heading, floor, centre, shaft_at, spoil, turn, marks, bulbs, control, settlement, rings)
    ad.cavern = cavern
    return ad


def _bell(t):
    t = np.clip(t, 0, 1)
    return (1 - t * t) ** 2


def adit_ground(a: Adit, gx, gy, heights) -> np.ndarray:
    """The hill over the adit (a ridge along its tunnel, rising from the mouth), the cutting into it
    (its floor level with the tunnel's, its sides steep where they are rock, near the mouth), and the
    spoil heap beside the cutting's end. Only near the adit: the rest of the ground as it was."""
    u, v = a.axes()
    lo = np.minimum(a.centre.min(0), a.portal - u * (CUT_LEN + 4)) - HILL_R - 2
    hi = np.maximum(a.centre.max(0), a.portal - u * (CUT_LEN + 4)) + HILL_R + 2
    js = np.flatnonzero((gy[:, 0] >= lo[1]) & (gy[:, 0] <= hi[1]))
    is_ = np.flatnonzero((gx[0] >= lo[0]) & (gx[0] <= hi[0]))
    if len(js) == 0 or len(is_) == 0:
        return heights
    win = (slice(js[0], js[-1] + 1), slice(is_[0], is_[-1] + 1))
    X, Y = gx[win], gy[win]
    h = heights[win].copy()
    P = np.stack([X.ravel(), Y.ravel()], -1)
    # The hill: over the tunnel from 2.5 m in, and 3 m past its face, so all of it is deep under ground.
    end_dir = (a.centre[-1] - a.centre[-5]) / np.linalg.norm(a.centre[-1] - a.centre[-5])
    reach = (2 * CAVE_RX + 3.0) if a.cavern else 3.0  # over the cavern too, and past it
    ridge_line = np.vstack([a.centre[10:], a.centre[-1] + end_dir * reach])
    d, _ = geom2d.polyline_dist(P, ridge_line)
    ridge = a.floor + HILL_H * _bell(d / HILL_R)
    # A hillside with the mouth at its toe: rising from about 1.5 m over the crown at the portal, not
    # a cliff the full height of the hill.
    into = (P - a.portal) @ u
    ridge = np.minimum(ridge, a.floor + ADIT_H + 1.5 + 0.6 * np.maximum(into, 0)).reshape(h.shape)
    h = smax(h, ridge, 1.5)  # rising out of the ground round it smoothly
    # The cutting: its floor level with the tunnel's (falling a little outward), its sides steep rock
    # by the mouth and easing to earth banks at its outer end.
    rel = P - a.portal
    s, t = rel @ u, rel @ v
    inside = (s > -CUT_LEN - 3) & (s < 0.3)
    steep = 1.2 + 2.3 * np.clip((s + CUT_LEN) / CUT_LEN, 0, 1)  # rise per metre out from the floor's edge
    fade = np.clip((s + CUT_LEN + 3) / 3, 0, 1)  # out of the ground at the cutting's outer end
    floor = a.floor + 0.02 * np.minimum(s, 0)
    cut = floor + np.maximum(np.abs(t) - CUT_HALF, 0) * steep
    cut = cut + (1 - fade) * 6.0
    h = np.where(inside.reshape(h.shape), np.minimum(h, cut.reshape(h.shape)), h)
    # The spoil heap: what came out of the tunnel, tipped from the rails' end beside the cutting.
    ds = np.linalg.norm(P - a.spoil, axis=1)
    heap = (1.8 * _bell(ds / 5.0)).reshape(h.shape) * ~inside.reshape(h.shape)
    h = h + heap
    cell = float(gx[0, 1] - gx[0, 0])
    a.spoil_volume = float(heap.sum() * cell * cell)
    out = heights.copy()
    out[win] = h
    return out


def adit_job(a: Adit, height) -> dict:
    """What Blender builds of the adit, from the ground as it is now (the hill and the cutting in it)."""
    u, v = a.axes()
    sh = a.shaft()
    return {"portal": [float(a.portal[0]), float(a.portal[1]), a.floor], "heading": a.heading,
            "centre": a.centre.tolist(), "floor": a.floor_at().tolist(), "shaft_at": a.shaft_at,
            "shaft_top": float(height(*sh)), "spoil": [float(a.spoil[0]), float(a.spoil[1]), float(height(*a.spoil))],
            "marks": a.marks, "bulbs": a.bulbs, "cable": [BULB_T, BULB_Z], "control": a.control,
            "settlement": a.settlement, "rings": a.rings, "cavern": list(a.cavern) if a.cavern else None,
            "cave_size": [CAVE_RX, CAVE_RY, CAVE_RZ], "size": [ADIT_W, ADIT_WALL, ADIT_H], "shaft_side": ADIT_SHAFT, "cut_half": CUT_HALF,
            "cut_len": CUT_LEN, "turn": a.turn,
            # where the ground's own surface is cut away: across the mouth (the portal's rock face stands
            # there instead) and over the shaft
            "holes": [[(a.portal + u * su + v * sv).tolist() for su, sv in ((0.05, -4.2), (1.0, -4.2), (1.0, 4.2), (0.05, 4.2))],
                      [(sh + u * su * ADIT_SHAFT * 0.62 + v * sv * ADIT_SHAFT * 0.62).tolist()
                       for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))]]}


# --------------------------------------------------------------------------- the ore shed

#: The ore shed by the adit: a large open-sided roof on steel columns, a barrel vault (curved, like a
#: Dutch barn), over a stockpile of ore. Its length (along the ridge), span, eaves and crown (m), the
#: columns' spacing, corrugated sheets' cover width and length.
SHED_L, SHED_D = 32.0, 20.0
EAVE, CROWN = 5.5, 9.5
BAY = 6.4
SHEET_W, SHEET_LEN = 0.762, 3.0


#: How far round the shed its worked ground runs, blending into the grass at its edge (m).
APRON = 3.0
DIRT_CELL = 0.05


@dataclass
class Shed:
    """A large open-sided shed roof over a stockpile of ore, its sky cut off (no GNSS under it): rusty
    steel columns and curved trusses, purlins, curved corrugated sheets, some gone, some newer
    galvanised patches, a tarp over a hole; one end half clad. Under it and round it, worked ground
    and the stockpile, made as envirogen's worksites make theirs (`_dirt`): heights over the floor's
    level (`dirt_z`, a world-aligned grid from `dirt_lo`), the surfaces painted on it, the stones on
    it. `centre` is the floor's middle, `along` the ridge's direction."""

    centre: np.ndarray
    along: np.ndarray
    ground: float
    columns: list  # (along, across, lean along, lean across): the steel columns' feet, how far their tops lean (m)
    missing: list  # (strip, sheet) roof sheets gone: strip along the ridge, sheet up the arch
    patched: list
    tarp: tuple
    clad_end: int  # which end is half clad (-1 or +1)
    dirt_z: np.ndarray | None = None
    dirt_lo: np.ndarray | None = None
    dirt_mask: np.ndarray | None = None  # cells the worked ground covers (the rest: the site's own ground)
    dirt_layers: dict = field(default_factory=dict)
    dirt_stones: np.ndarray | None = None  # [n, 4]: x, y, height over the floor's level, size
    seed: int = 0  # its ground's random numbers

    def axes(self):
        a = self.along
        return a, np.array([-a[1], a[0]])

    def to_world(self, a_, c_):
        al, ac = self.axes()
        return self.centre + al * a_ + ac * c_

    def frame_of(self, x, y):
        """World points in the shed's frame: (along, across)."""
        al, ac = self.axes()
        dx, dy = np.asarray(x) - self.centre[0], np.asarray(y) - self.centre[1]
        return dx * al[0] + dy * al[1], dx * ac[0] + dy * ac[1]

    def pile_volume(self) -> float:
        """What lies above the floor's level under the roof and round it (the stockpiles, mostly), m3."""
        z = np.where(self.dirt_mask, np.maximum(self.dirt_z, 0), 0)
        return float(z.sum() * DIRT_CELL ** 2)

    def corners(self) -> np.ndarray:
        return np.array([self.to_world(sa * SHED_L / 2, sc * SHED_D / 2) for sa, sc in ((-1, -1), (1, -1), (1, 1), (-1, 1))])

    def capsule(self, pad: float = 0.0):
        return (self.to_world(-SHED_L / 2, 0.0), self.to_world(SHED_L / 2, 0.0), SHED_D / 2 + 2.0 + pad)

    @staticmethod
    def roof_z(c_):
        """The roof's height over the floor at `c_` m across from the ridge: the arch, an ellipse's top."""
        t = np.clip(np.asarray(c_, float) / (SHED_D / 2), -1, 1)
        return EAVE + (CROWN - EAVE) * np.sqrt(1 - t * t)


def _dirt(sh: Shed, seed: int) -> None:
    """The shed's ground and its stockpiles, made with envirogen's Site as its worksites are: the floor
    worked for years and in the weeks before (old passes, filled holes, scrapes, tipped loads, dried
    puddles); the ore pile along it, inside the columns, flat-topped with a lip, a ramp up its one end,
    pushed up from the floor round it, loads tipped in rows across its top, weathered (its crests
    crumbled, rills down its sides), a dozer over it since; a loader's runs in from the open side to its
    foot; a cone of finer stuff at the other end; stones and clods. Blending into the grass at the
    apron's edge."""
    from envirogen.site import Site

    al, ac = sh.axes()
    half = np.abs(al) * (SHED_L / 2 + APRON) + np.abs(ac) * (SHED_D / 2 + APRON)
    site = Site(tuple(2 * half), seed=seed, cell=DIRT_CELL, centre=tuple(sh.centre))
    site.ground(cover="fill", relief=0.05, scale=20, roughness=0.025, patches={"loose_fill": 0.15, "dirt": 0.1})
    site.worked(passes=24, age=(0.2, 0.6))
    site.history(passes=2.0, filled=1.0, scrapes=1.5, dumps=3.0, puddles=2.0, keep_out=1.0)
    heading = math.atan2(al[1], al[0])
    # Kept inside the columns with room to drive round it: 3.6 m high, its flat top 12 m by 4, a ramp up
    # its one end, the rest at the ore's angle of repose; to one end of the shed, the cone at the other.
    H, L, W, ramps, angle = 3.6, 12.0, 4.0, (28, 34), 35
    along = -1.8
    pile = site.stockpile(sh.to_world(along, 0.0), height=H, length=L, width=W, heading=heading, angle=angle,
                          ramps=ramps, surface="loose_fill", lumps=0.03, lip=0.3, lip_width=1.3, crown=0.2,
                          stone_look="DirtRock", stone_size=(0.1, 0.4), toe_stones=120, clods=20.0)  # fmt: skip
    site.pushed_up(pile, pushes=10, reach=(3.0, 6.0), weeks=4.0)
    site.ridges(pile, height=(0.3, 0.4), spacing=1.5, width=1.3, turn=math.pi / 2 + 0.1, wander=0.25)
    site.weather(crumble=18)
    site.dozer_work(pile, passes=4, side_passes=3, strength=(0.4, 0.8), groove_surface="dirt", level=0.7)
    # A loader's runs in from the open side to the pile's foot and back out, many times.
    rng = np.random.default_rng(seed + 7)
    foot = W / 2 + H / math.tan(math.radians(angle))  # the pile's foot, across from its middle line
    for _ in range(9):
        x = along + rng.uniform(-L / 2, L / 2)
        start = sh.to_world(x + rng.uniform(-3, 3), SHED_D / 2 + APRON + 4)
        mid = sh.to_world(x + rng.uniform(-1, 1), SHED_D / 2 - 1.5)
        end = sh.to_world(x + rng.uniform(-0.5, 0.5), foot + 0.6)
        site.drive([start, mid, end], vehicle="loader", strength=float(rng.uniform(0.4, 0.8)), groove_surface="dirt")
    site.stockpile(sh.to_world(11.8, -2.5), height=1.6, angle=33, surface="sandy_fill", lumps=0.04, toe_stones=30,
                   stone_look="DirtRock", stone_size=(0.06, 0.25))  # fmt: skip
    site.stones(0.25, size=(0.04, 0.2), on=("fill", "loose_fill"), look="DirtRock")
    site.surface_relief()
    hf = site.hf
    # Out to the apron's edge, then into the grass: heights easing to the floor's level, grass painted in.
    pa, pc = sh.frame_of(hf.X, hf.Y)
    d = np.minimum(SHED_L / 2 + APRON - np.abs(pa), SHED_D / 2 + APRON - np.abs(pc))
    fade = np.clip(d / 1.5, 0, 1)
    fade = fade * fade * (3 - 2 * fade)
    hf.z = hf.z * fade
    site.paint("grass", (1 - fade) * 0.95)
    sh.dirt_z = hf.z.astype(np.float32)
    sh.dirt_lo = np.asarray(hf.lo[:2], float)
    sh.dirt_mask = d > 0
    sh.dirt_layers = {n: np.asarray(w, np.float32) for n, w in site.layers.items()}
    stones = []
    for sc in site.scatters:
        if sc.kind == "rocks" and len(sc.xy):
            stones.append(np.c_[sc.xy, hf.sample(sc.xy), np.asarray(sc.data["size"], float)])
    sh.dirt_stones = np.vstack(stones) if stones else np.zeros((0, 4))


def _shed_spot(o, rng, a: Adit, avoid) -> tuple[np.ndarray, np.ndarray]:
    """Out from the cutting into the open, as near it as there is room (its own clearing in the
    trees if it must), its ridge along the way out."""
    u, v = a.axes()
    best = None
    for _ in range(300):
        d, t = rng.uniform(CUT_LEN + 14, CUT_LEN + 70), rng.uniform(-35, 35)
        c = a.portal - u * d + v * t
        lim = np.array([o.width / 2 + o.backdrop - 20, o.depth / 2 + o.backdrop - 20])
        if np.any(np.abs(c) > lim):
            continue
        heading = math.atan2(-u[1], -u[0]) + rng.uniform(-0.4, 0.4)
        along = np.array([math.cos(heading), math.sin(heading)])
        probe = Shed(c, along, 0.0, [], [], [], (0, 0), 1)
        pts = [*probe.corners(), c]
        clear = min(_capsule_gap(q, avoid) for q in pts)
        if clear < 1.0:
            continue
        score = min(clear, 6.0) - 0.2 * d + rng.uniform(0, 1)  # near the adit, given room
        if best is None or score > best[0]:
            best = (score, c, along)
    if best is None:
        return a.portal - u * (CUT_LEN + 30), -u
    return best[1], best[2]


def plan_shed(o, a: Adit, rng, avoid) -> Shed:
    centre, along = _shed_spot(o, rng, a, avoid)
    cols = []
    for k, x in enumerate(np.arange(-SHED_L / 2, SHED_L / 2 + 0.01, BAY)):
        for side in (-1, 1):
            lean = rng.normal(0, 0.03, 2)
            if (k, side) == (2, 1):
                lean += (0.22, 0.05)  # hit by a loader once, never straightened
            cols.append((float(x), float(side * SHED_D / 2), float(lean[0]), float(lean[1])))
    strips = int(math.ceil(SHED_L / SHEET_W))
    arc = _arc_length()
    sheets = int(math.ceil(arc / (SHEET_LEN - 0.15)))
    cells = [(i, j) for i in range(strips) for j in range(sheets)]
    pick = rng.permutation(len(cells))
    missing = [cells[k] for k in pick[:7]]
    patched = [cells[k] for k in pick[7:30]]
    tarp = cells[pick[30]]
    sh = Shed(centre, along, 0.0, cols, missing, patched, tarp, int(rng.choice([-1, 1])))
    sh.seed = int(rng.integers(1 << 30))  # its ground's: shed_ground makes it, once the floor's level is known
    return sh


def _arc_length() -> float:
    t = np.linspace(-SHED_D / 2, SHED_D / 2, 400)
    z = Shed.roof_z(t)
    return float(np.sum(np.hypot(np.diff(t), np.diff(z))))


def shed_ground(sh: Shed, gx, gy, heights) -> np.ndarray:
    """A level floor under the shed and round it (its ground's mean), blending out over 4 m; `sh.ground` set."""
    al, ac = sh.axes()
    rel = np.stack([gx - sh.centre[0], gy - sh.centre[1]], -1)
    pa, pc = rel @ al, rel @ ac
    d = np.hypot(np.maximum(np.abs(pa) - SHED_L / 2 - 2.0, 0), np.maximum(np.abs(pc) - SHED_D / 2 - 3.0, 0))
    inside = d == 0
    sh.ground = float(np.median(heights[inside])) if inside.any() else 0.0
    _dirt(sh, sh.seed)
    w = np.clip(1 - d / 4.0, 0, 1)
    w = w * w * (3 - 2 * w)
    return heights * (1 - w) + sh.ground * w


def shed_winter_mask(sh: Shed) -> np.ndarray:
    """Where the shed's worked ground shows in winter: under its roof and just past its edge (the snow,
    and the bank slid off the roof, lie beyond)."""
    X = sh.dirt_lo[0] + np.arange(sh.dirt_z.shape[1]) * DIRT_CELL
    Y = sh.dirt_lo[1] + np.arange(sh.dirt_z.shape[0]) * DIRT_CELL
    a, c = sh.frame_of(*np.meshgrid(X, Y))
    return (np.abs(a) < SHED_L / 2 + 0.6) & (np.abs(c) < SHED_D / 2 + 0.6)


def shed_job(sh: Shed, winter: bool = False) -> dict:
    al, ac = sh.axes()
    edge = 0.3 if winter else APRON - 0.3  # the ground cut away inside the worked ground's own edge
    return {"centre": [float(sh.centre[0]), float(sh.centre[1]), sh.ground], "along": al.tolist(), "across": ac.tolist(),
            "size": [SHED_L, SHED_D, EAVE, CROWN, BAY, SHEET_W, SHEET_LEN], "dirt_lo": sh.dirt_lo.tolist(),
            "dirt_cell": DIRT_CELL, "columns": sh.columns, "missing": sh.missing, "patched": sh.patched,
            "tarp": sh.tarp, "clad_end": sh.clad_end,
            # the ground's own surface cut away under the shed's worked ground (which overlaps the cut's edge)
            "holes": [[sh.to_world(sa * (SHED_L / 2 + edge), sc * (SHED_D / 2 + edge)).tolist()
                       for sa, sc in ((-1, -1), (1, -1), (1, 1), (-1, 1))]]}


# --------------------------------------------------------------------------- the woodcutter's hut

#: The hut: along its front, front to back, its floor over the ground (on piles), walls' height to the
#: eaves, roof pitch (degrees), eaves' overhang (m).
HUT_W, HUT_D, HUT_FLOOR, HUT_WALL, HUT_PITCH, HUT_EAVES = 4.2, 3.2, 0.35, 2.3, 30.0, 0.35


@dataclass
class Hut:
    """A woodcutter's hut at the forest's edge, facing out over the opening: weatherboards on a timber
    frame, up on piles, a corrugated-iron gable roof (its ridge along the front), a stovepipe; a door in
    its front, windows of pale green leaded quarries (as the chapel's plain windows) in its front and
    one end; a lantern lit inside. A woodpile along its side, a chopping block with an axe in it, a
    sawhorse, a rain barrel. `centre` is its floor's middle, `front` the unit vector out of its front."""

    centre: np.ndarray
    front: np.ndarray
    ground: float
    windows: list  # (wall, along it from its left end facing out, sill, width, height, glass key)
    door: tuple  # (wall, along, width, height)
    side: int  # which end the woodpile is on (-1 left, +1 right, facing out)

    def axes(self):
        f = self.front
        return np.array([f[1], -f[0]]), f  # along its front (to the right facing out), out

    def to_world(self, a_, o_):
        al, out = self.axes()
        return self.centre + al * a_ + out * o_

    def corners(self) -> np.ndarray:
        return np.array([self.to_world(sa * HUT_W / 2, so * HUT_D / 2) for sa, so in ((-1, -1), (1, -1), (1, 1), (-1, 1))])

    def floor_z(self) -> float:
        return self.ground + HUT_FLOOR

    def ridge_z(self) -> float:
        return self.floor_z() + HUT_WALL + (HUT_D / 2) * math.tan(math.radians(HUT_PITCH))

    def capsule(self, pad: float = 0.0):
        return (self.to_world(-HUT_W / 2, 0.0), self.to_world(HUT_W / 2, 0.0), HUT_D / 2 + 1.0 + pad)


def plan_hut(o, rng, inside, height, avoid) -> Hut:
    """Just inside the tree line, facing out over the opening; in the site, clear of everything else."""
    best = None
    for _ in range(600):
        p = np.array([rng.uniform(-o.width / 2 + 6, o.width / 2 - 6), rng.uniform(-o.depth / 2 + 6, o.depth / 2 - 6)])
        d_in = float(inside(*p))
        if not 1.0 < d_in < 4.0:
            continue
        e = 0.5
        g = np.array([inside(p[0] + e, p[1]) - inside(p[0] - e, p[1]), inside(p[0], p[1] + e) - inside(p[0], p[1] - e)])
        if np.linalg.norm(g) < 1e-6:
            continue
        front = -g / np.linalg.norm(g)  # out of the trees
        probe = Hut(p, front, 0.0, [], (), 1)
        clear = min(_capsule_gap(q, avoid) for q in (*probe.corners(), p + front * 3.0, p - front * 2.0))
        if clear < 1.0:
            continue
        score = min(clear, 8.0) - 0.4 * abs(d_in - 2.2) + rng.uniform(0, 1)
        if best is None or score > best[0]:
            best = (score, p, front)
    if best is None:
        raise RuntimeError("no room for the hut at the forest's edge")
    _, p, front = best
    side = int(rng.choice([-1, 1]))
    # Walls: "front", "back" (positions along them from the left end, facing out of the front), "left",
    # "right" (from the back). The door to one side of the front, a window to the other; a window in the
    # end away from the woodpile.
    windows = [("front", HUT_W / 2 + side * 1.15, 0.95, 0.7, 0.9, "hut_front"),
               ("right" if side < 0 else "left", HUT_D / 2, 1.0, 0.6, 0.8, "hut_end")]
    door = ("front", HUT_W / 2 - side * 0.9, 0.85, 1.95)
    return Hut(p, front, 0.0, windows, door, side)


def hut_ground(hut: Hut, gx, gy, heights) -> np.ndarray:
    """Its ground levelled (the mean under it), blending out over 1.5 m; `hut.ground` set."""
    al, out = hut.axes()
    rel = np.stack([gx - hut.centre[0], gy - hut.centre[1]], -1)
    pa, po = rel @ al, rel @ out
    d = np.hypot(np.maximum(np.abs(pa) - HUT_W / 2 - 0.6, 0), np.maximum(np.abs(po) - HUT_D / 2 - 0.6, 0))
    inside = d == 0
    hut.ground = float(heights[inside].mean()) if inside.any() else 0.0
    w = np.clip(1 - d / 1.5, 0, 1)
    w = w * w * (3 - 2 * w)
    return heights * (1 - w) + hut.ground * w


def hut_job(hut: Hut) -> dict:
    al, out = hut.axes()
    return {"centre": [float(hut.centre[0]), float(hut.centre[1]), hut.ground], "along": al.tolist(), "out": out.tolist(),
            "size": [HUT_W, HUT_D, HUT_FLOOR, HUT_WALL, HUT_PITCH, HUT_EAVES], "windows": hut.windows,
            "door": list(hut.door), "side": hut.side}



# --------------------------------------------------------------------------- ground truth


def _r(v, n=3):
    return [round(float(x), n) for x in v]


def record(site, measured: dict | None = None) -> dict:
    """What a survey of the site is checked against. `measured` is what the Blender step measured on the
    surfaces it made (where the targets lie, the benchmark's level)."""
    measured = measured or {}
    out = {}
    tr = site.trig
    if tr is not None:
        out["trig"] = {
            "station": _r(tr.mark), "mast_top": _r(tr.mast_top),
            "mast_out_of_plumb_m": round(float(np.hypot(*(tr.mast_top[:2] - tr.mark[:2]))), 4),
            "beacon_height_m": round(float(tr.mast_top[2] + 0.45 - tr.mark[2]), 3),
            "reference_marks": [{"name": f"RM{k + 1}", "mark": _r(p),
                                 "distance_m": round(float(np.hypot(*(p[:2] - tr.mark[:2]))), 3),
                                 "bearing_deg": round(math.degrees(math.atan2(p[0] - tr.mark[0], p[1] - tr.mark[1])) % 360, 3)}
                                for k, p in enumerate(tr.refs)],
        }
    if measured.get("targets"):
        out["control_targets"] = [{"name": f"GCP{k + 1}", "centre": _r(p), "size_m": 0.6}
                                  for k, p in enumerate(measured["targets"])]
    if measured.get("benchmark"):
        out["benchmark"] = {"bolt_top": _r(measured["benchmark"]), "on": "the base of the ruin's chimney"}
    ad = getattr(site, "adit", None)
    if ad is not None:
        eyes = {m["name"]: m["eye"] for m in measured.get("adit_marks", [])}
        out["adit"] = {
            "portal": _r([*ad.portal, ad.floor]), "heading_deg": round(math.degrees(ad.heading) % 360, 2),
            "length_m": round(ad.length(), 2), "turn_deg": round(math.degrees(ad.turn), 1),
            "centreline": [_r([*p, z]) for p, z in zip(ad.centre[::4], ad.floor_at()[::4])],
            "section_m": {"width": ADIT_W, "wall": ADIT_WALL, "crown": ADIT_H},
            "shaft": {"at": _r(ad.shaft()), "side_m": ADIT_SHAFT, "top": round(float(site.height(*ad.shaft())), 3)},
            # spads: the eye of each pin in the roof (as Blender set it), or the point under it if not measured
            "spads": [{"name": n, "eye": eyes.get(n, _r([x, y]))} for n, x, y in ad.marks],
            "bulbs": [{"at": _r([x, y, z]), "lit": lit} for x, y, z, lit in ad.bulbs],
            # For a survey of it: control in open sky to start a traverse from (GNSS), the spads above to carry
            # it in, convergence prisms (where they were put and where they are: the ring's closure), the
            # sections as dug against the design (over- and underbreak), settlement points over it, the reef's
            # orientation, and the spoil heap's volume.
            "control": measured.get("adit_control") or [{"name": n, "disc": _r([x, y])} for n, x, y in ad.control],
            "convergence_prisms": measured.get("adit_prisms", []),
            "design": {"centreline": [_r([*p, z]) for p, z in zip(ad.centre[::4], ad.floor_at()[::4])],
                       "section": {"width_m": ADIT_W, "wall_m": ADIT_WALL, "crown_m": ADIT_H, "crown": "half ellipse"},
                       "grade": ADIT_RISE},
            "as_dug": measured.get("adit_sections", {}),
            "settlement_points": measured.get("adit_settlement") or [{"name": n, "nail": _r([x, y])} for n, x, y in ad.settlement],
            "quartz_vein": measured.get("adit_vein", {}),
            "spoil_heap_m3": round(ad.spoil_volume, 2),
            "cavern": ({"middle": _r([ad.cavern[0], ad.cavern[1], ad.cavern[3]]),
                        "length_m": 2 * CAVE_RX, "width_m": 2 * CAVE_RY, "height_m": CAVE_RZ,
                        "heading_deg": round(math.degrees(ad.cavern[2]) % 360, 2), **measured.get("adit_cavern", {})}
                       if ad.cavern else None),
        }
    if getattr(site, "snow", None):  # winter: the snow as the wind left it (depth over the bare ground)
        out["snow"] = site.snow
    hut = getattr(site, "hut", None)
    if hut is not None:  # a building pickup: its corners at floor level, floor, eaves, ridge
        al, fo = hut.axes()
        out["hut"] = {"corners": [_r([*q, hut.floor_z()]) for q in hut.corners()], "floor": round(hut.floor_z(), 3),
                      "eaves": round(hut.floor_z() + HUT_WALL, 3), "ridge": round(hut.ridge_z(), 3),
                      "facing_deg": round(math.degrees(math.atan2(fo[0], fo[1])) % 360, 2),
                      "windows": [{"wall": w[0], "glass": w[5], "sill": round(hut.floor_z() + w[2], 3)} for w in hut.windows]}
    sh = getattr(site, "shed", None)
    if sh is not None:
        al, ac = sh.axes()
        out["ore_shed"] = {
            "footprint": [_r([*q, sh.ground]) for q in sh.corners()], "floor": round(sh.ground, 3),
            "ridge_azimuth_deg": round(math.degrees(math.atan2(al[0], al[1])) % 360, 2),
            "length_m": SHED_L, "span_m": SHED_D, "eave_m": EAVE, "crown_m": CROWN, "bay_m": BAY,
            "columns": [{"foot": _r([*sh.to_world(a_, c_), sh.ground]),
                         "top": _r([*sh.to_world(a_ + la, c_ + lc), sh.ground + EAVE - 0.05]),
                         "out_of_plumb_mm": round(1000 * math.hypot(la, lc), 1)} for a_, c_, la, lc in sh.columns],
            "roof_sheets_missing": len(sh.missing), "roof_sheets_replaced": len(sh.patched),
            # the stockpile under it: what a scan of it is checked against
            "stockpile": {"volume_m3": round(sh.pile_volume(), 2), "above": "the shed floor's level, over its worked ground",
                          "top_m": round(float(sh.dirt_z.max()) + sh.ground, 3),
                          "footprint_m2": round(float((sh.dirt_z > 0.1).sum()) * DIRT_CELL ** 2, 1)},
        }
    t = site.track
    if t is not None:
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(t.centre, axis=0), axis=1))]
        rows = []
        for k in range(0, len(t.centre), 20):  # cross-sections every 10 m
            tang = t.centre[min(k + 1, len(t.centre) - 1)] - t.centre[max(k - 1, 0)]
            tang /= np.linalg.norm(tang)
            left = np.array([-tang[1], tang[0]])
            offs = np.arange(-6.0, 6.01, 0.5)
            pts = t.centre[k] + offs[:, None] * left
            rows.append({"chainage_m": round(float(s[k]), 2), "centre": _r([*t.centre[k], t.level[k]]),
                         "offsets_m": _r(offs, 2), "levels": _r(site.height(pts[:, 0], pts[:, 1]))})
        out["track"] = {"centreline": [_r([*p, z]) for p, z in zip(t.centre[::2], t.level[::2])],
                        "carriageway_width_m": 2 * HALF, "crossfall": 0.03, "drain_depth_m": DRAIN_DEPTH,
                        "cross_sections": rows}
        c = t.culvert
        if c:
            along = np.asarray(c["along"])
            half = c["length"] / 2
            out["culvert"] = {"diameter_m": PIPE, "length_m": round(c["length"], 3),
                              "inlet_invert": _r([*(c["centre"] - along * half), c["invert"]]),
                              "outlet_invert": _r([*(c["centre"] + along * half), c["invert"] - 0.02]),
                              "road_level_over_it": round(c["road"], 3)}
    if getattr(site, "gate", None):
        out["gate"] = site.gate
    sp = site.stockpile
    if sp is not None:
        out["stockpile"] = {"volume_m3": round(sp.volume, 3), "crest_height_m": round(float(sp.heights.max()), 3),
                            "ridge": [_r(sp.a), _r(sp.b)], "toe_half_width_m": round(sp.half, 3),
                            "grid_origin": _r(sp.origin), "grid_cell_m": sp.cell,
                            "note": "volume above the natural ground, of the heap as modelled"}
    pl = site.power
    if pl is not None:
        out["power_line"] = {
            "poles": [{"name": f"P{k + 1}", "base": _r(p[:3]), "top": _r(top)} for k, (p, top) in
                      enumerate(zip(pl.poles, pl.tops()))],
            "conductor_spread_m": 2 * SPREAD, "sag_m": _r(pl.sag), "lowest_clearance": pl.clearance}
    ch = getattr(site, "church", None)
    if ch is not None:
        G = ch.ground
        walls = []
        for w in ch.walls():
            wu = (w["b"] - w["a"]) / np.linalg.norm(w["b"] - w["a"])
            top = w["top"]
            walls.append({"wall": w["name"], "from": _r(w["a"]), "to": _r(w["b"]), "thickness_m": w["thick"],
                          "top": [top[0], *[round(G + v_, 3) for v_ in top[1:]]],
                          "openings": [{"kind": o.get("door") and "door" or ("window" if o.get("glass") else "arch"),
                                        "centre": _r([*(w["a"] + wu * o["s"]), G]), "width_m": o["width"],
                                        "sill_level": round(G + o["sill"], 3), "spring_level": round(G + o["spring"], 3),
                                        "arch": o["arch"]} for o in w["openings"]]})
        tw = ch.tower()
        u_, _ = ch.axes()
        out["church"] = {
            "kind": "chapel with south aisle, porch, round tower, sacristy and cloister",
            "ground_level": round(G, 3), "floor_level": round(G + ch.floor, 3),
            "chancel_floor_level": round(G + ch.CHANCEL_Z, 3), "eave_level": round(G + ch.EAVE, 3),
            "ridge_level": round(G + ch.RIDGE, 3),
            "axis_bearing_deg": round(math.degrees(math.atan2(u_[0], u_[1])) % 360, 2),
            "rooms": {name: [_r(ch.world(x0, y0)), _r(ch.world(x1, y0)), _r(ch.world(x1, y1)), _r(ch.world(x0, y1))]
                      for name, (x0, x1, y0, y1) in (("nave", ch.NAVE), ("aisle", ch.AISLE), ("porch", ch.PORCH),
                                                     ("sacristy", ch.SACRISTY), ("cloister", ch.CLOISTER),
                                                     ("courtyard", ch.COURT))},
            "tower": {"centre": _r(tw["centre"]), "outer_radius_m": tw["r"], "wall_top_level": round(G + tw["top"], 3),
                      "landing_level": round(G + tw["landing"], 3), "cross_top_level": round(G + 18.4, 3)},
            "seating": [{"kind": k, "at": _r([*ch.world(x, y), G + z]), "fallen": bool(fall)}
                        for k, x, y, z, _, fall in ch.chairs_local(np.random.default_rng(5))],
            "walls": walls}
    pt = site.plot
    if pt is not None:
        out["sample_plot"] = {"centre": _r([*pt.centre, site.height(*pt.centre)]), "radius_m": pt.radius,
                              "trees": [{"tag": n, "tree": f"T{k:04d}", "dbh_m": round(site.trees[k].dbh, 3),
                                         "height_m": round(site.trees[k].height, 2)} for k, n in pt.trees]}
    return out
