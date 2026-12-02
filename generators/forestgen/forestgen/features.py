"""Things in the forest a surveyor comes to measure: a stream, a ruined cottage, and survey marks.

Plain numpy, like `layout`: what each is and where, and the meshes that make it.

- The stream comes down out of the forest and runs on across the opening, cut into
  the ground in a channel with banks, its water always running downhill. A footbridge
  crosses it a little way into the trees, and stones lie in its bed.
- The ruin is a settler's stone cottage deep in the trees: rubble walls fallen to
  different heights, a doorway, a window, a chimney still standing at one gable end,
  stones fallen round about. Trees may have grown up inside it.
- Survey marks: an old post-and-wire fence along the tree line, broken where the ways
  into the forest go through it; a trig beacon on the highest ground of the opening;
  boundary pegs with flagging tape at the corners of the site.

Each records its geometry exactly (`record`), for plan.json: the ground truth a survey
of the site is checked against.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from envirogen import geom2d

# --------------------------------------------------------------------------- the stream


@dataclass
class Stream:
    centre: np.ndarray  # [n, 2], upstream first, every STEP m
    bed: np.ndarray  # [n] half width of its flat bed (m)
    surface: np.ndarray  # [n] the water's level (m)
    depth: float = 0.3  # of water over the bed
    #: The footbridge: index along `centre` it crosses at, its two ends [2, 2], deck level, width.
    bridge_at: int = -1
    bridge: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    deck: float = 0.0
    bridge_width: float = 1.1

    def water_half(self) -> np.ndarray:
        """Where the water's surface meets the banks, each side of the centre (m)."""
        return self.bed + self.depth / BANK

    def nearest(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Distance (m) of points from the centre line, and the index of the nearest centre point."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        best = np.full(x.shape, np.inf)
        idx = np.zeros(x.shape, int)
        for k in range(0, len(self.centre)):
            d = (x - self.centre[k, 0]) ** 2 + (y - self.centre[k, 1]) ** 2
            closer = d < best
            best = np.where(closer, d, best)
            idx = np.where(closer, k, idx)
        return np.sqrt(best), idx


STEP = 0.5
#: How steeply the banks rise from the bed (rise over run).
BANK = 0.6


def plan_stream(o, rng, noise, gx: np.ndarray, gy: np.ndarray, heights: np.ndarray,
                inside) -> tuple[Stream | None, np.ndarray]:
    """A stream down across the ground, and the ground with its channel cut. `inside(x, y)` is how far
    into the forest a point is. None in a clearing too small for one."""
    half_d = float(gy.max())
    # From the far side of the forest down through the opening, wandering.
    x0 = float(rng.choice([-1, 1]) * rng.uniform(0.08, 0.2) * o.width)
    # It rises 16 m in from the ground's far edge, where the ground is levelled out to meet the plain
    # (`layout._ground`), and runs on to the near edge.
    ys = np.arange(half_d - 16, -half_d, -STEP)
    phase = rng.uniform(0, 2 * math.pi)
    xs = x0 + 5.0 * np.sin(ys / 13.0 + phase) + 7.0 * noise.fbm(ys / 30.0, np.full_like(ys, 41.0), 2, scale=1.0)
    centre = np.c_[xs, ys]
    # Even spacing along the bends.
    seg = np.linalg.norm(np.diff(centre, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    at = np.arange(0, s[-1], STEP)
    centre = np.c_[np.interp(at, s, centre[:, 0]), np.interp(at, s, centre[:, 1])]
    bed = 0.45 + 0.3 * (0.5 + 0.5 * noise.fbm(at / 20.0, np.full_like(at, 7.0), 2, scale=1.0))
    stream = Stream(centre, bed, np.zeros(len(centre)))

    # The water's level: below the lowest ground across the channel, never rising downstream.
    dist, idx = stream.nearest(gx, gy)
    near = dist < (bed[idx] + 1.5)
    low = np.full(len(centre), np.inf)
    np.minimum.at(low, idx[near], heights[near])
    low = np.where(np.isfinite(low), low, np.interp(np.arange(len(low)), np.flatnonzero(np.isfinite(low)),
                                                    low[np.isfinite(low)]))
    # Smooth it (a running mean over ~6 m), then let it only fall.
    k = 12
    smooth = np.convolve(np.pad(low, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), mode="valid")
    surface = np.minimum(smooth, low) - 0.12
    for i in range(1, len(surface)):
        surface[i] = min(surface[i], surface[i - 1] - 0.002 * STEP)
    stream.surface = surface

    # The channel: a flat bed, banks rising at BANK, never raising the ground.
    floor = surface[idx] - stream.depth
    cut = floor + np.maximum(dist - bed[idx], 0) * BANK
    # A little unevenness along the banks.
    cut += 0.04 * noise.fbm(gx * 1.3, gy * 1.3, 2, scale=1.0) * (dist > bed[idx])
    heights = np.minimum(heights, cut)

    # The footbridge: where the stream is 6 to 12 m into the forest, the straightest place there.
    into = inside(centre[:, 0], centre[:, 1])
    ok = np.flatnonzero((into > 6) & (into < 14) & (np.abs(centre[:, 0]) < o.width / 2 - 4))
    if len(ok):
        tang = np.gradient(centre, axis=0)
        turn = np.abs(np.gradient(np.arctan2(tang[:, 1], tang[:, 0])))
        b = int(ok[np.argmin(turn[ok])])
        t = tang[b] / np.linalg.norm(tang[b])
        across = np.array([-t[1], t[0]])
        span = float(stream.water_half()[b] + 1.6)
        stream.bridge_at = b
        stream.bridge = np.array([centre[b] - span * across, centre[b] + span * across])
    return stream, heights


def settle_bridge(stream: Stream, height) -> None:
    """The deck's level: on the higher bank, and well over the water."""
    if stream.bridge_at < 0:
        return
    ends = [float(height(*p)) for p in stream.bridge]
    stream.deck = max(max(ends) + 0.12, float(stream.surface[stream.bridge_at]) + 0.55)


def stream_stones(stream: Stream, rng, files: list[str]):
    """Stones in and along the bed: (file, x, y, z, scale, turn), lying half in the water."""
    out = []
    n = len(stream.centre)
    tang = np.gradient(stream.centre, axis=0)
    for k in range(0, n, 3):
        if rng.random() < 0.45:
            continue
        t = tang[k] / max(np.linalg.norm(tang[k]), 1e-6)
        across = np.array([-t[1], t[0]])
        side = rng.uniform(-1, 1)
        p = stream.centre[k] + across * side * stream.water_half()[k] + t * rng.uniform(-0.6, 0.6)
        scale = float(rng.uniform(1.0, 3.0) * (1.3 if abs(side) > 0.7 else 1.0))
        z = float(stream.surface[k] - stream.depth + 0.04 * scale * rng.uniform(0.6, 1.6))
        out.append((str(rng.choice(files)), float(p[0]), float(p[1]), z, scale, float(rng.uniform(0, 360))))
    return out


def water_mesh(stream: Stream):
    """The water's surface: a strip along the centre, reaching into the banks. Points, counts,
    indices, st (u across in metres, v along in metres)."""
    c = stream.centre
    tang = np.gradient(c, axis=0)
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
    across = np.c_[-tang[:, 1], tang[:, 0]]
    half = stream.water_half() + 0.35
    n = len(c)
    left = c + across * half[:, None]
    right = c - across * half[:, None]
    pts = np.vstack([np.c_[left, stream.surface], np.c_[right, stream.surface]])
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    st = np.vstack([np.c_[half, along], np.c_[-half, along]])
    quads = [(k, k + 1, n + k + 1, n + k) for k in range(n - 1)]
    return pts, np.full(len(quads), 4), np.array(quads).ravel(), st


# --------------------------------------------------------------------------- boxes


class Boxes:
    """Many boxes (and tubes) in one mesh, for timber and stone."""

    def __init__(self, texel: float = 1.0):
        self.pts, self.st, self.counts, self.idx = [], [], [], []
        self.texel = texel  # metres per texture repeat

    def box(self, centre, size, yaw: float = 0.0, tilt: np.ndarray | None = None) -> None:
        """An axis-aligned box of `size` (x, y, z) about `centre`, turned `yaw` radians about Z, and
        then by the 3x3 `tilt` about its centre."""
        sx, sy, sz = np.asarray(size, float) / 2
        corners = np.array([[x, y, z] for z in (-sz, sz) for y in (-sy, sy) for x in (-sx, sx)])
        c, s = math.cos(yaw), math.sin(yaw)
        rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        if tilt is not None:
            rot = tilt @ rot
        p = corners @ rot.T + np.asarray(centre, float)
        faces = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
        for f in faces:
            q = p[list(f)]
            o = len(self.pts)
            self.pts += list(q)
            # Planar projection on the face's own two longest axes.
            e1, e2 = q[1] - q[0], q[3] - q[0]
            l1, l2 = np.linalg.norm(e1), np.linalg.norm(e2)
            self.st += [(0, 0), (l1 / self.texel, 0), (l1 / self.texel, l2 / self.texel), (0, l2 / self.texel)]
            self.counts.append(4)
            self.idx += [o, o + 1, o + 2, o + 3]

    def tube(self, a, b, radius: float, sides: int = 6) -> None:
        """A thin round bar from a to b."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        u = b - a
        length = np.linalg.norm(u)
        if length < 1e-6:
            return
        u /= length
        side = np.cross(u, [0, 0, 1.0])
        if np.linalg.norm(side) < 1e-3:
            side = np.cross(u, [1.0, 0, 0])
        side /= np.linalg.norm(side)
        up = np.cross(side, u)
        ang = np.linspace(0, 2 * np.pi, sides, endpoint=False)
        ring = np.cos(ang)[:, None] * side + np.sin(ang)[:, None] * up
        o = len(self.pts)
        self.pts += list(a + radius * ring) + list(b + radius * ring)
        self.st += [(k / sides, 0) for k in range(sides)] + [(k / sides, length / self.texel) for k in range(sides)]
        for k in range(sides):
            k1 = (k + 1) % sides
            self.counts.append(4)
            self.idx += [o + k, o + k1, o + sides + k1, o + sides + k]

    def arrays(self):
        if not self.pts:
            return None
        return np.array(self.pts), np.array(self.counts), np.array(self.idx), np.array(self.st)


def bridge_meshes(stream: Stream, rng):
    """The footbridge: two log stringers, a deck of planks across them, and a rail on one side.
    Returns (logs, planks) Boxes."""
    logs, planks = Boxes(0.9), Boxes(1.2)
    if stream.bridge_at < 0:
        return logs, planks
    a, b = stream.bridge
    u = (b - a) / np.linalg.norm(b - a)
    side = np.array([-u[1], u[0]])
    length = float(np.linalg.norm(b - a))
    yaw = math.atan2(u[1], u[0])
    z = stream.deck
    w = stream.bridge_width
    for s in (-1, 1):
        p0 = np.r_[a + side * s * (w / 2 - 0.12) - u * 0.3, z - 0.16]
        p1 = np.r_[b + side * s * (w / 2 - 0.12) + u * 0.3, z - 0.16]
        logs.tube(p0, p1, 0.13, 10)
    # Planks across, 15 cm wide with gaps, a little uneven.
    t = 0.0
    while t < length:
        c = a + u * (t + 0.075)
        jitter = rng.normal(0, 0.012)
        planks.box(np.r_[c + side * rng.normal(0, 0.02), z + jitter], (0.15, w + rng.uniform(-0.04, 0.06), 0.045),
                   yaw + rng.normal(0, 0.015))
        t += 0.15 + rng.uniform(0.01, 0.03)
    # A hand rail on the downstream side: posts and a pole.
    rs = -1
    posts = [a + u * 0.25, a + u * (length / 2), b - u * 0.25]
    for p in posts:
        q = p + side * rs * (w / 2 - 0.05)
        logs.box(np.r_[q, z + 0.45], (0.09, 0.09, 1.0), yaw)
    q0, q1 = posts[0] + side * rs * (w / 2 - 0.05), posts[-1] + side * rs * (w / 2 - 0.05)
    logs.tube(np.r_[q0, z + 0.92], np.r_[q1, z + 0.92], 0.045, 8)
    return logs, planks


# --------------------------------------------------------------------------- the ruin


@dataclass
class Ruin:
    centre: tuple[float, float]
    yaw: float  # radians: the long walls run along it
    length: float  # outside, along the long walls
    width: float
    floor: float  # ground level inside
    thick: float = 0.5
    #: Each wall: its two ends (outer corner to outer corner, on the wall's middle line) and
    #: heights along it every COLUMN m (0 where a doorway is).
    walls: list = field(default_factory=list)
    chimney: dict = field(default_factory=dict)  # centre x, y, size along/across, height

    def corners(self) -> np.ndarray:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        u, v = np.array([c, s]), np.array([-s, c])
        h, w = self.length / 2 - self.thick / 2, self.width / 2 - self.thick / 2
        return np.array([self.centre + u * a + v * b for a, b in ((-h, -w), (h, -w), (h, w), (-h, w))])


COLUMN = 0.25


def plan_ruin(o, rng, noise, gx, gy, heights, inside, stream: Stream | None) -> tuple[Ruin | None, np.ndarray]:
    """Where the ruin is (the flattest ground deep in the forest, away from the stream), its walls,
    and the ground levelled under it."""
    length, width = float(rng.uniform(7.0, 8.6)), float(rng.uniform(4.6, 5.6))
    best, best_score = None, np.inf
    for _ in range(400):
        x = rng.uniform(-o.width / 2 + 9, o.width / 2 - 9)
        y = rng.uniform(-o.depth / 2 + 9, o.depth / 2 - 9)
        d_in = float(inside(x, y))
        if not 12 < d_in < 34:
            continue
        if stream is not None:
            d, _ = stream.nearest(np.array([x]), np.array([y]))
            if d[0] < 10:
                continue
        r = (np.hypot(gx - x, gy - y) < length / 2 + 1)
        if not r.any():
            continue
        score = float(np.ptp(heights[r])) + 0.02 * abs(d_in - 20)
        if score < best_score:
            best, best_score = (x, y), score
    if best is None:
        return None, heights
    yaw = float(rng.uniform(0, math.pi))
    x, y = best
    r = np.hypot(gx - x, gy - y)
    floor = float(np.mean(heights[r < length / 2]))
    # Level the ground under it, blending out over 3 m.
    w = np.clip(1 - (r - length / 2) / 3.0, 0, 1)
    w = w * w * (3 - 2 * w)
    heights = heights * (1 - w) + floor * w
    ruin = Ruin((x, y), yaw, length, width, floor)

    c = ruin.corners()
    # Front (a long wall, with the doorway), right gable (the chimney), back (the window), left gable.
    names = ("front", "gable_chimney", "back", "gable")
    tall = {"front": rng.uniform(1.1, 1.8), "gable_chimney": rng.uniform(2.4, 3.2), "back": rng.uniform(0.8, 1.6),
            "gable": rng.uniform(1.0, 2.0)}
    for k, name in enumerate(names):
        a, b = c[k], c[(k + 1) % 4]
        span = float(np.linalg.norm(b - a)) + ruin.thick  # outer corner to outer corner
        u = (b - a) / np.linalg.norm(b - a)
        a2 = a - u * ruin.thick / 2
        cols = int(span / COLUMN)
        s = (np.arange(cols) + 0.5) * COLUMN
        h = tall[name] * (0.7 + 0.3 * noise.fbm(s / 2.0 + 10 * k, np.full(cols, 3.0 * k), 3, scale=1.0))
        # Corners hold up longest; a gable rises to its middle.
        h += 0.35 * np.exp(-np.minimum(s, span - s) / 0.8)
        if name.startswith("gable"):
            h *= 0.75 + 0.35 * (1 - np.abs(s / span - 0.5) * 2)
        # A collapsed stretch or two.
        for _ in range(int(rng.integers(0, 3))):
            m = rng.uniform(1.0, span - 1.0)
            h = np.minimum(h, 0.25 + 0.6 * np.clip(np.abs(s - m) / rng.uniform(0.6, 1.3), 0, 1) ** 2 * h.max())
        if name == "front":  # the doorway, 1 m, off centre
            m = span * rng.uniform(0.35, 0.65)
            h[np.abs(s - m) < 0.5] = 0.0
        if name == "back" and h.max() > 1.2:  # a window: a notch down to the sill
            m = span * rng.uniform(0.3, 0.7)
            h[np.abs(s - m) < 0.45] = np.minimum(h[np.abs(s - m) < 0.45], 0.9)
        h = np.round(h / 0.12) * 0.12 + rng.uniform(-0.03, 0.03, cols)  # in courses of stone
        h = np.where(h < 0.06, 0.0, np.maximum(h, 0.12))
        ruin.walls.append({"name": name, "a": a2, "b": a2 + u * span, "heights": h})
    # The chimney: outside the gable's middle, standing to 4-5 m.
    g = ruin.walls[1]
    u = (g["b"] - g["a"]) / np.linalg.norm(g["b"] - g["a"])
    out = np.array([u[1], -u[0]])  # outward from the house (corners run anticlockwise)
    mid = (g["a"] + g["b"]) / 2
    ruin.chimney = {"centre": mid + out * (ruin.thick / 2 + 0.4), "along": float(rng.uniform(1.4, 1.8)), "across": 0.8,
                    "height": float(rng.uniform(4.2, 5.2)), "yaw": math.atan2(u[1], u[0])}
    return ruin, heights


def ruin_meshes(ruin: Ruin, rng):
    """The walls (columns of stone with a ragged top), the chimney, and stones fallen round about:
    (Boxes of the stonework, [(x, y, scale, turn), ...] of fallen stones)."""
    stone = Boxes(1.6)
    fallen = []
    base = ruin.floor - 0.25
    for wall in ruin.walls:
        a, b, h = np.asarray(wall["a"]), np.asarray(wall["b"]), wall["heights"]
        u = (b - a) / np.linalg.norm(b - a)
        yaw = math.atan2(u[1], u[0])
        for k, hk in enumerate(h):
            if hk <= 0:
                continue
            c = a + u * (k + 0.5) * COLUMN
            top = ruin.floor + hk
            stone.box(np.r_[c, (base + top) / 2], (COLUMN + 0.002, ruin.thick + rng.uniform(-0.03, 0.03), top - base), yaw)
        # Stones fallen from it, most where it is lowest.
        n = int(len(h) * 0.6)
        lost = np.clip(h.max() + 0.3 - h, 0, None)
        p = lost / max(lost.sum(), 1e-6)
        for k in rng.choice(len(h), size=n, p=p):
            side = rng.choice([-1, 1])
            v = np.array([-u[1], u[0]]) * side * (ruin.thick / 2 + abs(rng.normal(0.25, 0.4)))
            q = a + u * (k + 0.5) * COLUMN + v + u * rng.normal(0, 0.2)
            fallen.append((float(q[0]), float(q[1]), float(rng.uniform(0.8, 2.0)), float(rng.uniform(0, 360))))
    ch = ruin.chimney
    if ch:
        h = ch["height"]
        stone.box(np.r_[ch["centre"], base + (h + 0.25) / 2], (ch["along"], ch["across"], h + 0.25), ch["yaw"])
        # Its stack narrows above the roof line, with a cap.
        stone.box(np.r_[ch["centre"], ruin.floor + h + 0.3], (ch["along"] * 0.7, ch["across"] * 0.8, 0.6), ch["yaw"])
        stone.box(np.r_[ch["centre"], ruin.floor + h + 0.66], (ch["along"] * 0.78, ch["across"] * 0.9, 0.12), ch["yaw"])
    return stone, fallen


def ruin_barriers(ruin: Ruin) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """The walls as capsules (end, end, radius), broken at the doorway; and the chimney."""
    out = []
    for wall in ruin.walls:
        a, b, h = np.asarray(wall["a"]), np.asarray(wall["b"]), wall["heights"]
        u = (b - a) / np.linalg.norm(b - a)
        run = None
        for k, hk in enumerate(list(h) + [0.0]):
            if hk > 0 and run is None:
                run = k
            elif hk <= 0 and run is not None:
                out.append((a + u * run * COLUMN, a + u * k * COLUMN, ruin.thick / 2))
                run = None
    ch = ruin.chimney
    if ch:
        c = np.asarray(ch["centre"])
        u = np.array([math.cos(ch["yaw"]), math.sin(ch["yaw"])])
        out.append((c - u * (ch["along"] / 2 - 0.4), c + u * (ch["along"] / 2 - 0.4), 0.45))
    return out


# --------------------------------------------------------------------------- survey marks


@dataclass
class Survey:
    #: Fence posts: x, y, ground z, height, lean (radians), lean direction (radians); None where a
    #: post is missing.
    posts: list = field(default_factory=list)
    #: Runs of wire between consecutive posts: (post index, post index).
    spans: list = field(default_factory=list)
    trig: tuple | None = None  # x, y, ground z
    pegs: list = field(default_factory=list)  # x, y, ground z, name


WIRES = (0.42, 0.78, 1.12)


def plan_survey(o, rng, inside, height, ways, stream: Stream | None) -> Survey:
    sv = Survey()
    # The fence: along the tree line, 4.5 m out into the opening, every 3 m (an edge only).
    if o.opening == "edge":
        xs = np.arange(-o.width / 2, o.width / 2 + 0.01, 3.0)
        prev = None
        for x in xs:
            # Where the line `inside = -4.5` crosses x (inside rises with y).
            lo, hi = -o.depth / 2 - 40, o.depth / 2 + 40
            for _ in range(40):
                mid = (lo + hi) / 2
                if inside(x, mid) < -4.5:
                    lo = mid
                else:
                    hi = mid
            y = (lo + hi) / 2
            if abs(y) > o.depth / 2:
                prev = None
                continue
            p = np.array([x, y])
            gap = any(_seg_dist(p, a, b) < half + 0.8 for a, b, half in ways)
            if stream is not None:
                d, i = stream.nearest(np.array([x]), np.array([y]))
                gap = gap or d[0] < stream.water_half()[i[0]] + 1.2
            if gap:
                prev = None
                continue
            missing = rng.random() < 0.06
            if missing:
                sv.posts.append(None)
                prev = None
                continue
            sv.posts.append((float(x), float(y), float(height(x, y)), float(rng.uniform(1.15, 1.3)),
                             float(abs(rng.normal(0, 0.05))), float(rng.uniform(0, 2 * math.pi))))
            k = len(sv.posts) - 1
            if prev is not None:
                sv.spans.append((prev, k))
            prev = k
    # The trig: on the highest ground in the opening, clear of the trees.
    xs = np.linspace(-o.width / 2 + 6, o.width / 2 - 6, 60)
    ys = np.linspace(-o.depth / 2 + 6, o.depth / 2 - 6, 50)
    gx, gy = np.meshgrid(xs, ys)
    ok = inside(gx, gy) < -12
    if stream is not None:
        d, _ = stream.nearest(gx, gy)
        ok &= d > 6
    if ok.any():
        h = np.where(ok, height(gx, gy), -np.inf)
        j, i = np.unravel_index(int(np.argmax(h)), h.shape)
        sv.trig = (float(gx[j, i]), float(gy[j, i]), float(h[j, i]))
    # Boundary pegs at the site's corners.
    for name, (sx, sy) in (("SW", (-1, -1)), ("SE", (1, -1)), ("NE", (1, 1)), ("NW", (-1, 1))):
        x, y = sx * (o.width / 2 - 0.5), sy * (o.depth / 2 - 0.5)
        sv.pegs.append((float(x), float(y), float(height(x, y)), name))
    return sv


_seg_dist = geom2d.seg_dist


def _lean(post) -> np.ndarray:
    x, y, z, h, lean, d = post
    return np.array([math.sin(lean) * math.cos(d), math.sin(lean) * math.sin(d), math.cos(lean)])


def fence_meshes(sv: Survey, rng):
    """Posts (Boxes of wood) and wires (Boxes of thin tubes), sagging between posts and broken here
    and there."""
    posts, wires = Boxes(1.0), Boxes(1.0)
    for post in sv.posts:
        if post is None:
            continue
        x, y, z, h, lean, d = post
        up = _lean(post)
        axis = up / np.linalg.norm(up)
        # A box along `axis`: tilt it from vertical.
        tilt = _rotation_to(axis)
        posts.box(np.array([x, y, z]) + axis * (h / 2 - 0.2), (0.1, 0.1, h + 0.4), rng.uniform(0, math.pi), tilt)
    for i, j in sv.spans:
        a, b = sv.posts[i], sv.posts[j]
        for w, hw in enumerate(WIRES):
            if rng.random() < 0.08:  # a broken strand
                continue
            pa = np.array(a[:3]) + _lean(a) * hw
            pb = np.array(b[:3]) + _lean(b) * hw
            sag = rng.uniform(0.02, 0.08)
            pts = [pa + (pb - pa) * t - np.array([0, 0, sag * 4 * t * (1 - t)]) for t in np.linspace(0, 1, 5)]
            for p0, p1 in zip(pts[:-1], pts[1:]):
                wires.tube(p0, p1, 0.0025, 4)
    return posts, wires


def _rotation_to(axis: np.ndarray) -> np.ndarray:
    """The rotation taking +Z to `axis` (unit)."""
    z = np.array([0, 0, 1.0])
    v = np.cross(z, axis)
    s, c = np.linalg.norm(v), float(np.dot(z, axis))
    if s < 1e-9:
        return np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k * ((1 - c) / (s * s))


def trig_meshes(sv: Survey):
    """The trig beacon: a concrete block with the mark in it, three timber legs to an apex, a mast,
    and white vanes with a black band on top. (timber, concrete, white, black) Boxes."""
    timber, concrete, white, black = Boxes(1.0), Boxes(0.8), Boxes(1.0), Boxes(1.0)
    if sv.trig is None:
        return timber, concrete, white, black
    x, y, z = sv.trig
    c = np.array([x, y, z])
    concrete.box(c + [0, 0, 0.05], (0.45, 0.45, 0.3))
    apex = c + [0, 0, 2.7]
    for k in range(3):
        a = 2 * math.pi * k / 3 + 0.3
        foot = c + [1.05 * math.cos(a), 1.05 * math.sin(a), -0.15]
        timber.tube(foot, apex, 0.045, 6)
        # A brace a third of the way up.
        b = 2 * math.pi * (k + 1) / 3 + 0.3
        foot2 = c + [1.05 * math.cos(b), 1.05 * math.sin(b), -0.15]
        timber.tube(foot + (apex - foot) * 0.33, foot2 + (apex - foot2) * 0.33, 0.025, 5)
    timber.box(c + [0, 0, 2.95], (0.08, 0.08, 1.1))
    # Two crossed vanes, white, with a black band across the middle.
    for yaw in (0.0, math.pi / 2):
        white.box(c + [0, 0, 3.2], (0.7, 0.03, 0.55), yaw)
        black.box(c + [0, 0, 3.2], (0.71, 0.034, 0.14), yaw)
    return timber, concrete, white, black


def peg_meshes(sv: Survey, rng):
    """Boundary pegs: 50 mm square timber, 0.45 m out of the ground, blue tops, and a strip of pink
    flagging tape tied on each, hanging. (timber, blue, tape) Boxes."""
    timber, blue, tape = Boxes(0.5), Boxes(0.5), Boxes(0.5)
    for x, y, z, _ in sv.pegs:
        c = np.array([x, y, z])
        timber.box(c + [0, 0, 0.12], (0.05, 0.05, 0.66))
        blue.box(c + [0, 0, 0.46], (0.052, 0.052, 0.03))
        a = rng.uniform(0, 2 * math.pi)
        d = np.array([math.cos(a), math.sin(a), 0])
        tape.box(c + [0, 0, 0.36] + d * 0.03 - [0, 0, 0.12], (0.004, 0.025, 0.28), a)
        tape.box(c + [0, 0, 0.36] + d * 0.05 + [0.0, 0.0, -0.1], (0.004, 0.025, 0.22), a + 0.5)
    return timber, blue, tape


def record(stream: Stream | None, ruin: Ruin | None, sv: Survey | None) -> dict:
    """The features as plan.json keeps them."""
    out = {}
    if stream is not None:
        out["stream"] = {
            "centre": [[round(float(x), 3), round(float(y), 3), round(float(z), 3)]
                       for (x, y), z in zip(stream.centre, stream.surface)],
            "water_half_width": [round(float(w), 3) for w in stream.water_half()],
            "depth": stream.depth,
            "flows": "from the first point of centre to the last",
        }
        if stream.bridge_at >= 0:
            out["footbridge"] = {"ends": [[round(float(v), 3) for v in p] for p in stream.bridge],
                                 "deck": round(stream.deck, 3), "width": stream.bridge_width}
    if ruin is not None:
        out["ruin"] = {
            "centre": [round(float(v), 3) for v in ruin.centre], "floor": round(ruin.floor, 3),
            "length": round(ruin.length, 3), "width": round(ruin.width, 3), "thickness": ruin.thick,
            "yaw_degrees": round(math.degrees(ruin.yaw), 2),
            "walls": [{"name": w["name"], "a": [round(float(v), 3) for v in w["a"]],
                       "b": [round(float(v), 3) for v in w["b"]], "column": COLUMN,
                       "heights": [round(float(h), 3) for h in w["heights"]]} for w in ruin.walls],
            "chimney": {"centre": [round(float(v), 3) for v in ruin.chimney["centre"]],
                        "along": ruin.chimney["along"], "across": ruin.chimney["across"],
                        "height": round(ruin.chimney["height"], 3)} if ruin.chimney else None,
        }
    if sv is not None:
        out["fence"] = {"posts": [None if p is None else [round(v, 3) for v in p[:4]] for p in sv.posts],
                        "wires": list(WIRES)}
        if sv.trig:
            out["trig"] = {"mark": [round(v, 3) for v in sv.trig], "vane_height": 3.2}
        out["pegs"] = [{"name": n, "mark": [round(x, 3), round(y, 3), round(z, 3)]} for x, y, z, n in sv.pegs]
    return out
