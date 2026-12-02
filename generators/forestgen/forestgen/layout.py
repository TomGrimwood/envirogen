"""Where everything in the forest goes: the ground's shape, the tree line, every tree, log and rock.

Plain numpy; nothing here writes USD. `plan(options)` gives a `Site`.

The site is `width` x `depth` metres, Z up, the origin on the ground at the middle.
The opening is either the half of it below a wavering tree line (`edge`: forest to
+Y, open ground to -Y, running on past the site) or a glade in the middle with
forest all round (`clearing`). `inside(x, y)` is how far a point is into the forest
from the tree line, in metres (negative out in the opening).

Everything that stands in a walker's way (trunks, the branches of a tree at
walking height, shrubs, logs, stumps, boulders) is a disc or a capsule, and any
two of them are kept at least `gap` metres apart, edge to edge. The space between
discs and capsules that do not touch is connected, so a surveyor can always walk
from anywhere to anywhere in the forest without pushing through anything. That is
checked, and a route walked, on a grid (`walk`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from envirogen import geom2d
from envirogen.field import ValueNoise, smoothstep
from envirogen.scatter import Occupancy, astar, chamfer_distance

from . import features, grass, sitework
from . import species as sp
from .measure import Plant, plant

SEASONS = ("summer", "autumn", "winter")
OPENINGS = ("edge", "clearing")


@dataclass
class Options:
    season: str = "summer"
    forest: str = "mixed"
    opening: str = "edge"
    width: float = 100.0
    depth: float = 80.0
    #: How closely trees stand: 1 a closed stand with room between crowns, 2 twice as many.
    density: float = 1.0
    #: The least clear width between any two things in a walker's way (m).
    gap: float = 1.2
    #: Shrubs and young trees, and logs and rocks, as shares of the usual (0 for none).
    understorey: float = 1.0
    deadwood: float = 1.0
    rocks: float = 1.0
    #: How much the ground rises and falls (m, about), and grass in the opening (instances per m^2).
    relief: float = 2.0
    grass: float = 5000.0
    #: Trees round the site so it does not end in open ground (m).
    backdrop: float = 45.0
    #: Drawn shafts of sunlight through the canopy, x the usual (0 for none: the haze lights its own).
    shafts: float = 0.0
    #: Things to survey (`features`): a stream with a footbridge, a ruined cottage, survey marks.
    stream: bool = True
    ruin: bool = True
    survey: bool = True
    seed: int = 1
    #: Where winter's snow came on the wind from (degrees from north, clockwise): Canterbury's south-westerlies.
    wind: float = 215.0


# --------------------------------------------------------------------------- noise


Noise = ValueNoise  # forestgen's own value noise, now envirogen's


# --------------------------------------------------------------------------- things


@dataclass
class Tree:
    kind: sp.Kind
    role: str  # interior, edge, under, meadow, backdrop
    x: float
    y: float
    size: float  # times the kind's own scale
    turn: float  # degrees about Z
    walk: float  # how far it reaches at walking height (m)
    crown: float  # how far its leaves reach (m)
    height: float
    dbh: float
    z: float = 0.0

    @property
    def scale(self) -> float:
        return self.kind.scale * self.size


@dataclass
class Log:
    a: tuple[float, float]
    b: tuple[float, float]
    radius: float
    decay: float  # 0 fresh, 1 rotten and sunk
    za: float = 0.0
    zb: float = 0.0


@dataclass
class Stump:
    x: float
    y: float
    radius: float
    height: float
    z: float = 0.0


@dataclass
class Rock:
    file: str
    x: float
    y: float
    scale: float
    turn: float
    sink: float
    z: float = 0.0


@dataclass
class Scatter:
    """Many small plants of a few kinds: drawn by one point instancer."""

    kinds: list[sp.Kind]
    xy: np.ndarray
    index: np.ndarray
    size: np.ndarray
    turn: np.ndarray
    z: np.ndarray = field(default_factory=lambda: np.zeros(0))


@dataclass
class Site:
    options: Options
    #: The ground: heights on a grid of `cell` metres from `origin` (x, y).
    origin: tuple[float, float]
    cell: float
    heights: np.ndarray  # [ny, nx]
    #: How far into the forest each point of the grid is (m).
    into: np.ndarray
    trees: list[Tree]
    logs: list[Log]
    stumps: list[Stump]
    rocks: list[Rock]
    ferns: Scatter
    grass: Scatter
    clumps: Scatter
    stones: list[Rock]
    route: np.ndarray  # a walk from the opening deep into the forest, [n, 2]
    walkable: float  # share of the forest's open ground reachable from the opening
    notes: list[str]
    floor_grass: Scatter = field(default_factory=lambda: Scatter([], np.zeros((0, 2)), np.zeros(0, int), np.zeros(0), np.zeros(0)))
    stream: features.Stream | None = None
    ruin: features.Ruin | None = None
    survey: features.Survey | None = None
    #: What else is in a walker's way: (end, end, radius, keeps small plants off).
    barriers: list = field(default_factory=list)
    #: What a surveyor is here to measure (`sitework`).
    track: sitework.Track | None = None
    stockpile: sitework.Stockpile | None = None
    power: sitework.PowerLine | None = None
    trig: sitework.Trig | None = None
    church: sitework.Church | None = None
    adit: sitework.Adit | None = None
    shed: sitework.Shed | None = None
    hut: sitework.Hut | None = None
    #: Winter: the snow as the wind left it (build.site_map), for the truth.
    snow: dict | None = None
    plot: sitework.Plot | None = None
    targets: list = field(default_factory=list)
    gate: dict | None = None
    #: How far into the forest each point is from the main tree line, before any clearing was cut.
    into0: np.ndarray | None = None
    #: Ground kept clear of small plants but walked on: (end, end, radius).
    clear: list = field(default_factory=list)
    #: Ways people walk besides the route: from the opening to the ruin's doorway, over the
    #: footbridge, to the trig ([n, 2] each). Trodden into the snow in winter.
    paths: list = field(default_factory=list)

    def _grid(self, x, y):
        gx = (np.asarray(x, float) - self.origin[0]) / self.cell
        gy = (np.asarray(y, float) - self.origin[1]) / self.cell
        ny, nx = self.heights.shape
        return np.clip(gx, 0, nx - 1.001), np.clip(gy, 0, ny - 1.001)

    def _bilinear(self, grid: np.ndarray, x, y):
        gx, gy = self._grid(x, y)
        i, j = gx.astype(int), gy.astype(int)
        fx, fy = gx - i, gy - j
        g = grid
        return (
            g[j, i] * (1 - fx) * (1 - fy)
            + g[j, i + 1] * fx * (1 - fy)
            + g[j + 1, i] * (1 - fx) * fy
            + g[j + 1, i + 1] * fx * fy
        )

    def height(self, x, y):
        return self._bilinear(self.heights, x, y)

    def inside(self, x, y):
        return self._bilinear(self.into, x, y)

    def inside0(self, x, y):
        """How far into the forest from the main tree line, clearings aside."""
        return self._bilinear(self.into0 if self.into0 is not None else self.into, x, y)

    def normal(self, x, y):
        e = self.cell
        dx = (self.height(np.asarray(x) + e, y) - self.height(np.asarray(x) - e, y)) / (2 * e)
        dy = (self.height(x, np.asarray(y) + e) - self.height(x, np.asarray(y) - e)) / (2 * e)
        n = np.stack([-dx, -dy, np.ones_like(dx)], axis=-1)
        return n / np.linalg.norm(n, axis=-1, keepdims=True)

    @property
    def extent(self) -> tuple[float, float, float, float]:
        ny, nx = self.heights.shape
        return self.origin[0], self.origin[1], self.origin[0] + (nx - 1) * self.cell, self.origin[1] + (ny - 1) * self.cell


# --------------------------------------------------------------------------- the tree line


def _into(o: Options, noise: Noise, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """How far into the forest a point is (m), from a tree line that wavers and has bays."""
    if o.opening == "clearing":
        r = np.hypot(x, y)
        theta = np.arctan2(y, x)
        r0 = 0.3 * min(o.width, o.depth)
        wob = 0.18 * noise.fbm(np.cos(theta) * 2.2 + 5, np.sin(theta) * 2.2 + 5, 3)
        return r - r0 * (1 + wob)
    # The line runs along X a little below the middle, wandering 4-8 m and with a bay or two.
    line = -0.1 * o.depth + 6.0 * noise.fbm(x, np.full_like(x, 3.7), 3, scale=28.0)
    line += 2.0 * noise.fbm(x, np.full_like(x, 11.2), 2, scale=7.0)
    return y - line


def _ground(o: Options, noise: Noise, x: np.ndarray, y: np.ndarray, into: np.ndarray) -> np.ndarray:
    """Heights: a gentle swell and slope, hummocky under the trees, smoothed out far off."""
    h = o.relief * (0.8 * noise.fbm(x, y, 4, scale=45.0) + 0.25 * noise.fbm(x, y, 3, scale=14.0))
    h += o.relief * 0.012 * y  # rising gently into the forest
    # Hummocks and root mounds in the forest, a few centimetres in the open.
    rough = 0.03 + 0.1 * smoothstep(-2, 6, into)
    h += rough * noise.fbm(x * 1.0, y * 1.0, 3, scale=1.8)
    # Level out towards the edge of the ground, where it meets the plain beyond.
    half_w, half_d = o.width / 2 + o.backdrop, o.depth / 2 + o.backdrop
    edge = np.maximum(np.abs(x) - (half_w - 15), 0) + np.maximum(np.abs(y) - (half_d - 15), 0)
    return h * (1 - smoothstep(0, 15, edge))


# --------------------------------------------------------------------------- placing


class _Placed(Occupancy):
    """What is in a walker's way so far: discs and capsules, kept `gap` apart (envirogen's Occupancy),
    with forestgen's own rules for trees: trees of the tree line keep only their trunks apart among
    themselves (`core`), and canopy trees keep `crowding` x their crowns apart."""

    def __init__(self, gap: float):
        super().__init__(gap=gap, cell=2.0)
        self.max_crown = 0.0

    @property
    def ways(self):
        return self.clear

    @ways.setter
    def ways(self, value):
        self.clear = list(value)

    def free(self, x: float, y: float, r: float, crown: float = 0.0, crowding: float = 0.0,
             gap: float | None = None, core: float | None = None) -> bool:  # fmt: skip
        gap = self.gap if gap is None else gap
        if core is None and not crowding:
            return super().free(x, y, r, gap)
        p = (x, y)
        if any(geom2d.seg_dist(p, a, b) < half + r for a, b, half in self.clear):
            return False
        reach = max(r + gap + self.max_r, crowding * (crown + self.max_crown))
        idx, d = self.near(x, y, reach)
        if len(idx):
            data = self.data
            need = self.r[idx] + r + gap
            if core is not None:
                need = np.where(data["edge"][idx], data["core"][idx] + core + 0.3, need)
            if np.any(d < need):
                return False
            if crowding and np.any(data["canopy"][idx] & (d < crowding * (data["crown"][idx] + crown))):
                return False
        return all(geom2d.seg_dist(p, a, b) >= rr + r + gap for a, b, rr in self.segs)

    def add(self, x: float, y: float, r: float, crown: float = 0.0, canopy: bool = False,
            core: float | None = None) -> int:  # fmt: skip
        self.max_crown = max(self.max_crown, crown)
        return super().add(x, y, r, crown=float(crown), canopy=bool(canopy), core=float(r if core is None else core),
                           edge=core is not None)


layout_seg = geom2d.seg_dist
_seg_dist = geom2d.seg_dist
_seg_dist_many = geom2d.seg_dist_many
_segs_dist = geom2d.segs_dist
_cross = geom2d.segments_cross


def _pick(rng: np.random.Generator, table: dict) -> sp.Kind:
    kinds = list(table)
    w = np.array([table[k] for k in kinds], float)
    return kinds[rng.choice(len(kinds), p=w / w.sum())]


_MEASURED: dict[tuple, Plant] = {}


def measured(kind: sp.Kind) -> Plant:
    key = (kind.file, kind.scale, kind.prune)
    if key not in _MEASURED:
        _MEASURED[key] = plant(kind.path, None if kind.prune is None else kind.prune / kind.scale)
    return _MEASURED[key]


def _tree(kind: sp.Kind, role: str, x: float, y: float, size: float, rng) -> Tree:
    m = measured(kind)
    s = kind.scale * size
    walk = max(m.reach(s), m.dbh(s) / 2, 0.1)
    return Tree(kind, role, x, y, size, float(rng.uniform(0, 360)), walk, m.crown * s, m.height * s, m.dbh(s))


def _throw(rng, placed: _Placed, trees: list, count: int, tries: int, sample, table, role: str,
           sizes, crowding: float, canopy: bool, gap: float | None = None) -> None:
    """Dart throwing: `sample()` gives a candidate point or None; up to `count` placed."""
    made = 0
    for _ in range(tries):
        if made >= count:
            break
        at = sample()
        if at is None:
            continue
        kind = _pick(rng, table)
        size = sizes()
        t = _tree(kind, role, at[0], at[1], size, rng)
        core = max(t.dbh / 2, 0.15) + 0.4 if role == "edge" else None
        if placed.free(t.x, t.y, t.walk, t.crown, crowding, gap, core):
            placed.add(t.x, t.y, t.walk, t.crown, canopy, core)
            trees.append(t)
            made += 1


def plan(o: Options) -> Site:
    rng = np.random.default_rng(o.seed)
    noise = Noise(o.seed)
    notes: list[str] = []
    half_w, half_d = o.width / 2 + o.backdrop, o.depth / 2 + o.backdrop
    cell = 0.5
    xs = np.arange(-half_w, half_w + cell / 2, cell)
    ys = np.arange(-half_d, half_d + cell / 2, cell)
    gx, gy = np.meshgrid(xs, ys)
    into = _into(o, noise, gx, gy)
    heights = _ground(o, noise, gx, gy, into)
    site = Site(o, (float(xs[0]), float(ys[0])), cell, heights, into, [], [], [], [],
                Scatter([], np.zeros((0, 2)), np.zeros(0, int), np.zeros(0), np.zeros(0)),
                Scatter([], np.zeros((0, 2)), np.zeros(0, int), np.zeros(0), np.zeros(0)),
                Scatter([], np.zeros((0, 2)), np.zeros(0, int), np.zeros(0), np.zeros(0)),
                [], np.zeros((0, 2)), 0.0, notes)
    # The stream and the ruin shape the ground, so come first; with a generator of their own, so
    # the forest round them is planned as it would be without them.
    frng = np.random.default_rng(o.seed + 500)
    if o.stream:
        site.stream, site.heights = features.plan_stream(o, frng, noise, gx, gy, site.heights, site.inside)
    if o.ruin:
        site.ruin, site.heights = features.plan_ruin(o, frng, noise, gx, gy, site.heights, site.inside, site.stream)
    # The farm track, cut into the ground; the power line and the stockpile beside the track.
    # The chapel deep in the forest, on a knoll in its own clearing; the track winds up to its porch.
    site.into0 = site.into.copy()
    site.church = sitework.plan_church(o, frng, site.inside0, site.height, site.stream, site.ruin)
    target = None
    if site.church is not None:
        site.heights, site.into = sitework.raise_knoll(site.church, gx, gy, site.heights, site.into)
        dm, out_ = site.church.door()
        target = dm + out_ * 7.0
    site.track = sitework.plan_track(o, frng, site.inside0, site.height, site.stream, site.ruin, target)
    if site.church is not None:
        site.church.ground = float(np.mean([site.height(*q) for q in site.church.footprint_corners()]))
        # Level the ground under it, blending out over 3 m.
        ch = site.church
        u, v = ch.axes()
        rel = np.stack([gx - ch.centre[0], gy - ch.centre[1]], -1)
        lx, ly = rel @ u, rel @ v
        dx = np.maximum(np.maximum(-12.8 - lx, lx - 9.3), 0)
        dy = np.maximum(np.maximum(-7.6 - ly, ly - 16.3), 0)
        d = np.hypot(dx, dy)
        w = np.clip(1 - d / 3.0, 0, 1)
        w = w * w * (3 - 2 * w)
        site.heights = site.heights * (1 - w) + ch.ground * w
    if site.track is not None:
        site.heights = sitework.carve(site.track, gx, gy, site.heights)
    site.power = sitework.plan_power(o, frng, site.inside0, site.height, 19.0)
    church_caps = site.church.capsules(2.0) if site.church is not None else []
    site.stockpile = sitework.plan_stockpile(o, frng, noise, site.track, site.inside0, site.stream, site.power, church_caps)
    # The old gold-mine adit: a hill raised over its tunnel and a cutting into it, clear of all the rest.
    # Its own random numbers, so the rest of the forest is planned as it would be without it.
    avoid = []
    if site.track is not None:
        avoid += site.track.segments(sitework.HALF + 6.0)
    if site.church is not None:
        avoid += site.church.capsules(6.0)
    if site.stockpile is not None:
        avoid.append((site.stockpile.a, site.stockpile.b, site.stockpile.half + 6.0))
    if site.power is not None:
        tops = [np.array(q[:2]) for q in site.power.poles]
        avoid += [(a_, b_, 5.0) for a_, b_ in zip(tops[:-1], tops[1:])]
    if site.ruin is not None:
        avoid.append((np.array(site.ruin.centre), np.array(site.ruin.centre), 12.0))
    if site.stream is not None:
        sc, hw = site.stream.centre, site.stream.water_half()
        avoid += [(sc[k], sc[min(k + 6, len(sc) - 1)], float(hw[k]) + 6.0) for k in range(0, len(sc) - 1, 6)]
    site.adit = sitework.plan_adit(o, np.random.default_rng(o.seed + 1300), site.inside0, site.height, avoid)
    site.heights = sitework.adit_ground(site.adit, gx, gy, site.heights)
    # The ore shed: a big open roof over a stockpile, out from the adit in the open, its floor levelled.
    site.shed = sitework.plan_shed(o, site.adit, np.random.default_rng(o.seed + 1400), avoid + site.adit.capsules(4.0))
    site.heights = sitework.shed_ground(site.shed, gx, gy, site.heights)
    # The woodcutter's hut, at the forest's edge looking out over the opening.
    site.hut = sitework.plan_hut(o, np.random.default_rng(o.seed + 1500), site.inside0, site.height,
                                 avoid + site.adit.capsules(2.0) + [site.shed.capsule(3.0)])
    site.heights = sitework.hut_ground(site.hut, gx, gy, site.heights)
    if site.stream is not None and site.stream.bridge_at >= 0:
        features.settle_bridge(site.stream, site.height)

    def in_site(x, y, margin=0.0):
        return abs(x) <= o.width / 2 + margin and abs(y) <= o.depth / 2 + margin

    def sampler(lo: float, hi: float, margin: float = 0.0, outside: bool = False):
        def sample():
            x = rng.uniform(-o.width / 2 - margin, o.width / 2 + margin)
            y = rng.uniform(-o.depth / 2 - margin, o.depth / 2 + margin)
            if outside and in_site(x, y):
                return None
            d = float(site.inside(x, y))
            return (x, y) if lo <= d <= hi else None

        return sample

    area = o.width * o.depth
    placed = _Placed(o.gap)
    trees: list[Tree] = []
    crowd = 0.66 / math.sqrt(max(o.density, 0.05))

    def canopy_size():
        """Trees of every age: a few emergents over the canopy, the canopy, a mid layer, young trees."""
        r = rng.random()
        if r < 0.08:
            return float(rng.uniform(1.15, 1.4))
        if r < 0.5:
            return float(rng.uniform(0.85, 1.15))
        if r < 0.82:
            return float(rng.uniform(0.6, 0.85))
        return float(rng.uniform(0.35, 0.6))

    # Ways in through the tree line, every 12 to 18 m along it, clear of everything.
    placed.ways = _ways(o, site, rng)
    works = []  # what is to be kept clear of trees and everything else
    if site.track is not None:
        works += site.track.segments(sitework.HALF + sitework.DRAIN + 2.5)
        c = site.track.centre
        tang = np.gradient(c, axis=0)
        tang /= np.linalg.norm(tang, axis=1, keepdims=True)
        left = np.c_[-tang[:, 1], tang[:, 0]]
        for side in (-1, 1):  # bare wheel ruts; grass in the strip between and on the shoulders
            rut = c + left * side * 0.85
            site.clear += [(rut[k], rut[min(k + 4, len(c) - 1)], 0.42) for k in range(0, len(c) - 1, 4)]
    if site.power is not None:
        tops = [np.array(q[:2]) for q in site.power.poles]
        works += [(a, b, 2.5) for a, b in zip(tops[:-1], tops[1:])]
    if site.stockpile is not None:
        works.append((site.stockpile.a, site.stockpile.b, site.stockpile.half + 1.5))
    if site.adit is not None:
        works += site.adit.capsules()
    if site.hut is not None:
        works.append(site.hut.capsule(0.6))
        site.clear.append(site.hut.capsule(2.5))  # its yard, trodden: no tall plants
        door = site.hut.to_world(0.0, sitework.HUT_D / 2)
        site.clear.append((door, door + site.hut.front * 9.0, 1.4))  # and a path out to the opening
    if site.shed is not None:
        works.append(site.shed.capsule(1.0))
        site.clear.append(site.shed.capsule(6.0))  # an apron of bare, driven ground round it
    if site.church is not None:
        works += site.church.capsules(3.0)
        site.clear += site.church.clear_capsules()
        pth = [site.church.world(*q) for q in site.church.path_local()]
        site.clear += [(a_, b_, 0.6) for a_, b_ in zip(pth[:-1], pth[1:])]
    placed.ways = placed.ways + works
    if o.survey:
        site.survey = features.plan_survey(o, frng, site.inside0, site.height, placed.ways, site.stream)
        stream_caps = []
        if site.stream is not None:
            c, hw = site.stream.centre, site.stream.water_half()
            stream_caps = [(c[k], c[min(k + 6, len(c) - 1)], float(hw[k])) for k in range(0, len(c) - 1, 6)]
        site.trig = sitework.plan_trig(o, frng, site.inside0, site.height, works + stream_caps)
        if site.trig is not None:
            site.survey.trig = tuple(float(v) for v in site.trig.mark)
            placed.add(float(site.trig.mark[0]), float(site.trig.mark[1]), 1.6)
            for q in site.trig.refs:
                site.clear.append((q[:2], q[:2], 0.5))
            site.clear.append((site.trig.mark[:2], site.trig.mark[:2], 2.2))  # grazed close round the beacon
        site.gate = sitework.plan_gate(site.survey, site.track, site.inside0, site.height)
    _barriers(site)
    for a, b, r, _ in site.barriers:
        placed.segs.append((a, b, r))
    if site.survey is not None and site.survey.trig is not None:
        placed.add(site.survey.trig[0], site.survey.trig[1], 1.1)
    # The tree line first: the edge trees, branches to the ground, crowding each other.
    _throw(rng, placed, trees, 10**6, int(area * 3), sampler(-1.5, 5.0), sp.EDGE[o.forest], "edge",
           lambda: float(rng.uniform(0.5, 1.15)), 0.55 * crowd, True)
    # The canopy behind it.
    _throw(rng, placed, trees, 10**6, int(area * 1.2), sampler(3.0, 1e9), sp.INTERIOR[o.forest], "interior",
           canopy_size, crowd, True)
    # Round the site, so its forest runs on (no shrubs or logs out there).
    if o.backdrop > 0:
        _throw(rng, placed, trees, 10**6, int(area * 1.5), sampler(0.0, 1e9, o.backdrop - 4, outside=True),
               sp.INTERIOR[o.forest], "backdrop", canopy_size, 1.1 * crowd, True)
        # And young trees and shrubs under them, so the forest does not open out behind.
        _throw(rng, placed, trees, int(o.understorey * area / 10000 * 200), int(area * 1.5),
               sampler(2.0, 1e9, o.backdrop - 4, outside=True), sp.UNDER[o.forest], "backdrop",
               lambda: float(rng.uniform(0.8, 1.4)), 0.0, False)
    # Young trees out in the opening, in ones, twos and threes.
    meadow_area = float(np.mean(site.inside(rng.uniform(-o.width / 2, o.width / 2, 2000),
                                            rng.uniform(-o.depth / 2, o.depth / 2, 2000)) < 0)) * area
    groups = int(rng.poisson(meadow_area / 900 * o.understorey))
    for _ in range(groups):
        at = next((a for a in (sampler(-30, -4)() for _ in range(200)) if a is not None), None)
        if at is None:
            continue
        n = int(rng.choice([1, 1, 2, 3]))
        cx, cy = at
        _throw(rng, placed, trees, n, 30,
               lambda cx=cx, cy=cy: (cx + rng.normal(0, 2.5), cy + rng.normal(0, 2.5)),
               sp.MEADOW_TREES, "meadow", lambda: float(rng.uniform(0.6, 1.2)), 0.0, False)
    # Shrubs and young trees under the canopy, most along the tree line.
    under = int(o.understorey * area / 10000 * 280)
    def under_sample():
        at = sampler(-0.5, 1e9)()
        if at is None:
            return None
        d = float(site.inside(*at))
        keep = 0.35 + 0.65 * math.exp(-max(d, 0) / 8)  # thicker at the edge, where the light is
        return at if rng.random() < keep else None
    _throw(rng, placed, trees, under, under * 40, under_sample, sp.UNDER[o.forest], "under",
           lambda: float(rng.uniform(0.7, 1.3)), 0.0, False)

    # Tall spruces close round the chapel.
    if site.church is not None:
        spruce = sp.DOUGLAS_FIR_EDGE  # a narrow cone of a tree, branches to the ground
        for x, y in site.church.plants_local():
            q = site.church.world(x, y)
            if abs(q[0]) > o.width / 2 + o.backdrop - 5:
                continue
            t = _tree(spruce, "meadow", float(q[0]), float(q[1]), float(rng.uniform(0.85, 1.05)), rng)
            if site.church.clearance(q) > t.walk + 0.4:
                placed.add(t.x, t.y, t.walk, t.crown, True)
                trees.append(t)
    # Fallen logs and stumps.
    logs: list[Log] = []
    want = int(o.deadwood * area / 10000 * 45)
    for _ in range(want * 30):
        if len(logs) >= want:
            break
        at = sampler(1.0, 1e9)()
        if at is None:
            continue
        length = float(rng.uniform(3, 11))
        radius = float(np.clip(rng.lognormal(math.log(0.17), 0.35), 0.08, 0.38))
        ang = rng.uniform(0, math.pi)
        a = np.array(at) - 0.5 * length * np.array([math.cos(ang), math.sin(ang)])
        b = np.array(at) + 0.5 * length * np.array([math.cos(ang), math.sin(ang)])
        if not (in_site(*a, -1) and in_site(*b, -1)) or site.inside(*a) < 0 or site.inside(*b) < 0:
            continue
        # A log thin enough to step over needs less room round it.
        gap = o.gap if radius > 0.22 else 0.4
        if placed.free_capsule(a, b, radius, gap):
            placed.segs.append((a, b, radius))
            logs.append(Log(tuple(a), tuple(b), radius, float(rng.uniform(0, 1))))
    stumps: list[Stump] = []
    want = int(o.deadwood * area / 10000 * 30)
    for _ in range(want * 20):
        if len(stumps) >= want:
            break
        at = sampler(-0.5, 1e9)()
        if at is None:
            continue
        r = float(rng.uniform(0.15, 0.45))
        if placed.free(at[0], at[1], r):
            placed.add(at[0], at[1], r)
            stumps.append(Stump(at[0], at[1], r, float(rng.uniform(0.25, 0.9)) * (0.6 + r)))

    # Boulders (NVIDIA's small rocks, made big) and stones.
    rocks: list[Rock] = []
    files = [f"Rocks/rock_small_{i:02d}" for i in range(1, 16)]
    want = int(o.rocks * area / 10000 * 18)
    for _ in range(want * 20):
        if len(rocks) >= want:
            break
        at = sampler(-12, 1e9)()
        if at is None:
            continue
        scale = float(rng.uniform(2.5, 7.5))
        r = 0.13 * scale
        if placed.free(at[0], at[1], r):
            placed.add(at[0], at[1], r)
            rocks.append(Rock(rng.choice(files), at[0], at[1], scale, float(rng.uniform(0, 360)),
                              float(rng.uniform(0.15, 0.45)) * 0.2 * scale))
    stones = []
    for _ in range(int(o.rocks * area / 10000 * 250)):
        at = sampler(-40, 1e9)()
        if at is not None:
            stones.append(Rock(rng.choice(files), at[0], at[1], float(rng.uniform(0.6, 1.8)),
                               float(rng.uniform(0, 360)), 0.03))

    site.trees, site.logs, site.stumps, site.rocks, site.stones = trees, logs, stumps, rocks, stones
    # The sample plot, among the trees as planted; the drone targets, kept clear of grass.
    keep_off = list(works)
    if site.ruin is not None:
        keep_off.append((np.asarray(site.ruin.centre), np.asarray(site.ruin.centre), site.ruin.length / 2 + 2))
    if site.stream is not None:
        c = site.stream.centre
        keep_off += [(c[k], c[min(k + 6, len(c) - 1)], 2.0) for k in range(0, len(c) - 1, 6)]
    site.plot = sitework.plan_plot(o, site, keep_off)
    fence_line = []
    if site.survey is not None:
        sv = site.survey
        fence_line = [(np.array(sv.posts[i][:2]), np.array(sv.posts[j][:2]), 0.5) for i, j in sv.spans]
    trig_caps = [] if site.trig is None else [(site.trig.mark[:2], site.trig.mark[:2], 3.0)]
    site.targets = sitework.plan_targets(o, frng, site.inside0, keep_off + fence_line + trig_caps)
    site.clear += [(p, p, 0.7) for p in site.targets]
    _scatter(site, rng, noise)
    if site.church is not None:  # nothing grows on its floors or through its walls
        for name in ("grass", "floor_grass", "clumps", "ferns"):
            sc = getattr(site, name)
            if len(sc.xy):
                keep = ~site.church.bare(sc.xy, 0.45)
                setattr(site, name, Scatter(sc.kinds, sc.xy[keep], sc.index[keep], sc.size[keep], sc.turn[keep]))
        site.stones = [r for r in site.stones if not site.church.bare(np.array([[r.x, r.y]]), 0.6)[0]]
        site.rocks = [r for r in site.rocks if site.church.clearance((r.x, r.y)) > 1.5]
        site.logs = [lg for lg in site.logs if min(site.church.clearance(lg.a), site.church.clearance(lg.b)) > 1.5]
        site.stumps = [st for st in site.stumps if site.church.clearance((st.x, st.y)) > 1.0]
    _settle(site)
    # Stones in the stream's bed, and fallen from the ruin's walls (on the ground as it now is).
    if site.stream is not None:
        for f, x, y, z, scale, turn in features.stream_stones(site.stream, frng, files):
            site.stones.append(Rock(f, x, y, scale, turn, 0.0, z))
    if site.ruin is not None:
        _, fallen = features.ruin_meshes(site.ruin, np.random.default_rng(o.seed + 501))
        for x, y, scale, turn in fallen:
            site.stones.append(Rock(str(frng.choice(files)), x, y, scale, turn, 0.0,
                                    float(site.height(x, y)) - 0.03 * scale))
    site.route, site.walkable = walk(site)
    counts: dict[str, int] = {}
    for t in trees:
        counts[t.role] = counts.get(t.role, 0) + 1
    notes.append("trees: " + ", ".join(f"{n} {r}" for r, n in counts.items()))
    notes.append(f"{len(logs)} logs, {len(stumps)} stumps, {len(rocks)} boulders, {len(stones)} stones")
    if site.stream is not None:
        notes.append(f"a stream {_length(site.stream.centre):.0f} m long, "
                     f"{'a footbridge over it' if site.stream.bridge_at >= 0 else 'no footbridge'}")
    if site.ruin is not None:
        notes.append(f"a ruined cottage at ({site.ruin.centre[0]:.1f}, {site.ruin.centre[1]:.1f}), "
                     f"{site.ruin.length:.1f} x {site.ruin.width:.1f} m, its chimney "
                     f"{site.ruin.chimney['height']:.1f} m")
    if site.church is not None:
        c = site.church.clearing
        notes.append(f"a chapel and cloister on a knoll in a clearing deep in the forest, at ({c[0]:.1f}, {c[1]:.1f}), "
                     f"{site.church.ground:.1f} m up; the track winds up to its porch")
    if site.adit is not None:
        ad = site.adit
        notes.append(f"an old gold-mine adit into a hill at ({ad.portal[0]:.1f}, {ad.portal[1]:.1f}), {ad.length():.0f} m "
                     f"long, bending {abs(math.degrees(ad.turn)):.0f} degrees, a shaft to the hilltop, "
                     f"{len(ad.marks)} spads in its roof")
    if site.hut is not None:
        c = site.hut.centre
        notes.append(f"a woodcutter's hut at the forest's edge at ({c[0]:.1f}, {c[1]:.1f}), green leaded windows")
    if site.shed is not None:
        c = site.shed.centre
        notes.append(f"an ore shed at ({c[0]:.1f}, {c[1]:.1f}), {sitework.SHED_L:.0f} x {sitework.SHED_D:.0f} m under a "
                     f"curved roof {sitework.CROWN:.1f} m up, over {site.shed.pile_volume():.0f} m3 of ore")
    if site.survey is not None:
        sv = site.survey
        notes.append(f"survey marks: {sum(p is not None for p in sv.posts)} fence posts, "
                     f"{'a trig' if sv.trig else 'no trig'}, {len(sv.pegs)} boundary pegs")
    notes.append(f"walkable: {100 * site.walkable:.1f}% of the forest floor reachable from the opening, "
                 f"route {_length(site.route):.0f} m")
    return site


def _barriers(site: Site) -> None:
    """The stream, the footbridge, the ruin's walls and the fence's wires as capsules in a walker's
    way (the bridge is the way over the stream: `walk` opens it up again)."""
    out = []
    st = site.stream
    if st is not None:
        half = st.water_half()
        for k in range(0, len(st.centre) - 2, 2):
            out.append((st.centre[k], st.centre[k + 2], float(max(half[k], half[k + 2]) + 0.15), True))
        if st.bridge_at >= 0:
            out.append((st.bridge[0], st.bridge[1], st.bridge_width / 2, True))
    if site.ruin is not None:
        out += [(a, b, r, True) for a, b, r in features.ruin_barriers(site.ruin)]
    if site.survey is not None:
        sv = site.survey
        for i, j in sv.spans:
            out.append((np.array(sv.posts[i][:2]), np.array(sv.posts[j][:2]), 0.06, False))
    if site.stockpile is not None:
        out.append((site.stockpile.a, site.stockpile.b, site.stockpile.half * 0.8, True))
    if site.power is not None:
        out += [(np.array(q[:2]), np.array(q[:2]), 0.25, True) for q in site.power.poles]
    if site.trig is not None:
        out.append((site.trig.mark[:2], site.trig.mark[:2], 1.3, False))
    if site.gate:
        g = site.gate
        out.append((np.array(g["hinge"][:2]), np.array(g["latch"][:2]), 0.08, False))
    if site.church is not None:
        out += [(a, b, r, True) for a, b, r in site.church.barriers()]
    site.barriers = out


def _ways(o: Options, site: Site, rng) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Ways in through the tree line: straight runs from the opening to past the edge trees."""
    ways = []
    if o.opening == "clearing":
        r0 = 0.3 * min(o.width, o.depth)
        count = max(3, int(2 * math.pi * r0 / 15))
        starts = [(r0 * math.cos(a), r0 * math.sin(a)) for a in
                  np.linspace(0, 2 * math.pi, count, endpoint=False) + rng.uniform(0, 1)]
    else:
        xs = []
        x = -o.width / 2 - o.backdrop + rng.uniform(0, 12)
        while x < o.width / 2 + o.backdrop:
            xs.append(x)
            x += rng.uniform(12, 18)
        starts = [(x, 0.0) for x in xs]
    for sx, sy in starts:
        # Walk out from the line both ways along the direction into the forest.
        p = np.array([sx, sy], float)
        for _ in range(60):  # onto the tree line
            d = float(site.inside(*p))
            g = _gradient(site, p)
            p = p - g * d
        g = _gradient(site, p)
        ways.append((p - 3.0 * g, p + 7.5 * g, 0.75))
    return ways


def _gradient(site: Site, p: np.ndarray) -> np.ndarray:
    e = 0.5
    g = np.array([site.inside(p[0] + e, p[1]) - site.inside(p[0] - e, p[1]),
                  site.inside(p[0], p[1] + e) - site.inside(p[0], p[1] - e)]) / (2 * e)
    return g / max(np.linalg.norm(g), 1e-6)


def _length(route: np.ndarray) -> float:
    return float(np.sum(np.linalg.norm(np.diff(route, axis=0), axis=1))) if len(route) > 1 else 0.0


def _scatter(site: Site, rng, noise: Noise) -> None:
    """Ferns on the forest floor; grass and clumps of taller grass and flowers in the opening."""
    o = site.options
    margin = 26.0
    w, d = o.width + 2 * margin, o.depth + 2 * margin

    def points(per_m2: float):
        n = int(per_m2 * w * d)
        return np.c_[rng.uniform(-w / 2, w / 2, n), rng.uniform(-d / 2, d / 2, n)]

    obstacles = [(t.x, t.y, max(t.dbh / 2, 0.15)) for t in site.trees] + [(s.x, s.y, s.radius) for s in site.stumps]
    obs = np.array(obstacles) if obstacles else np.zeros((0, 3))

    # Where trunks, stumps and logs stand, on a 10 cm grid, grown by `PAD`: small plants keep off them.
    x0, y0, x1, y1 = site.extent
    cell, PAD = 0.1, 0.2
    nx, ny = int((x1 - x0) / cell) + 1, int((y1 - y0) / cell) + 1
    taken = np.zeros((ny, nx), bool)
    gxs, gys = np.arange(nx) * cell + x0, np.arange(ny) * cell + y0

    def stamp(cx, cy, r):
        i0, i1 = np.searchsorted(gxs, [cx - r, cx + r])
        j0, j1 = np.searchsorted(gys, [cy - r, cy + r])
        if i1 > i0 and j1 > j0:
            taken[j0:j1, i0:i1] |= (gxs[None, i0:i1] - cx) ** 2 + (gys[j0:j1, None] - cy) ** 2 < r * r

    for x, y, r in obs:
        stamp(x, y, r + PAD)
    for lg in site.logs:
        a, b = np.array(lg.a), np.array(lg.b)
        for t in np.linspace(0, 1, int(np.linalg.norm(b - a) / 0.1) + 2):
            q = a + t * (b - a)
            stamp(q[0], q[1], lg.radius + PAD)

    for a, b, r in site.clear:
        a, b = np.asarray(a, float), np.asarray(b, float)
        for t in np.linspace(0, 1, int(np.linalg.norm(b - a) / 0.1) + 2):
            q = a + t * (b - a)
            stamp(q[0], q[1], r)
    for a, b, r, off in site.barriers:
        if off:
            for t in np.linspace(0, 1, int(np.linalg.norm(b - a) / 0.1) + 2):
                q = a + t * (b - a)
                stamp(q[0], q[1], r)

    def clear_of_trunks(xy: np.ndarray, pad: float = PAD) -> np.ndarray:
        i = np.clip(((xy[:, 0] - x0) / cell).astype(int), 0, nx - 1)
        j = np.clip(((xy[:, 1] - y0) / cell).astype(int), 0, ny - 1)
        return ~taken[j, i]

    # How open the canopy is over each point of a 1 m grid: where light reaches the floor.
    open_ = _openness(site)

    # Ferns: in patches, where the noise is high, under the canopy.
    fern, ferny = sp.FERNS[o.forest]
    xy = points(2.0 * o.understorey * ferny)
    into = site.inside(xy[:, 0], xy[:, 1])
    patch = noise.fbm(xy[:, 0] + 40, xy[:, 1] - 40, 3, scale=9.0)
    lo = -0.05 - 0.3 * (ferny - 1)  # a fernier forest has its ferns nearly everywhere
    keep = (into > 1.5) & (patch > lo) & (rng.random(len(xy)) < smoothstep(lo, lo + 0.35, patch))
    xy = xy[keep]
    xy = xy[clear_of_trunks(xy, 0.3)]
    site.ferns = Scatter([fern], xy, np.zeros(len(xy), int), rng.uniform(0.7, 1.4, len(xy)),
                         rng.uniform(0, 360, len(xy)))

    # Grass tufts (grass.TUFTS); `grass` is blades per m^2 on full lawn-like grass. Where grass is full,
    # each tuft is drawn from `mix`; where it thins out, from trenchgen's sparse, weed and straw tufts.
    per_m2 = o.grass / grass.BLADES_PER_TUFT
    T = {n: k for k, n in enumerate(grass.NAMES)}
    sparse_mix = {"Weed": 0.1, "Sparse": 0.6, "Straw": 0.3}

    def tufts(full, sparse, budget: float, mix: dict, extra=None):
        """Tufts at random points, kept by `full` grass weight squared, of `mix` where the grass is full
        and of the sparse tufts where `sparse` says it thins out. `extra(xy)` may then swap in other
        tufts: it gives an index per point, or -1 to keep the one drawn."""
        xy = points(budget * per_m2)
        if not len(xy):
            return xy, np.zeros(0, int), np.zeros(0)
        f, sp_ = full(xy), sparse(xy)
        keep = rng.random(len(xy)) < f ** 2
        xy, f, sp_ = xy[keep], f[keep], sp_[keep]
        ok = clear_of_trunks(xy, 0.1)
        xy, f, sp_ = xy[ok], f[ok], sp_[ok]
        thin = sp_ / np.maximum(f, 1e-6)
        dense = rng.random(len(xy)) < np.clip(1 - 0.6 * thin, 0.1, 1)

        def draw(table, n):
            names = list(table)
            w = np.array([table[k] for k in names], float)
            return np.array([T[k] for k in names])[rng.choice(len(names), size=n, p=w / w.sum())]

        proto = np.where(dense, draw(mix, len(xy)), draw(sparse_mix, len(xy)))
        if extra is not None and len(xy):
            swap = extra(xy)
            proto = np.where(swap >= 0, swap, proto)
        scale = rng.uniform(0.7, 1.3, len(xy)) * (0.8 + 0.4 * f)
        return xy, proto, scale

    # The meadow: rough pasture, long grass with shorter grass between and some gone to seed, thinning
    # out a few metres into the trees, with thin patches; drifts of daisies, buttercups and clover.
    def meadow_full(xy):
        into = site.inside(xy[:, 0], xy[:, 1])
        patch = np.clip(0.8 + 0.35 * noise.fbm(xy[:, 0], xy[:, 1], 3, scale=6.0), 0, 1)
        return patch * (1 - smoothstep(-1.0, 3.0, into))

    def meadow_sparse(xy):
        into = site.inside(xy[:, 0], xy[:, 1])
        return np.clip(0.25 - 0.35 * noise.fbm(xy[:, 0], xy[:, 1], 3, scale=6.0), 0, 1) + 0.6 * smoothstep(-3, 2, into)

    def meadow_flowers(xy):
        """Where each kind of flower drifts (its own noise), a share of the tufts are its."""
        out = np.full(len(xy), -1)
        for k, (name, share, dx) in enumerate((("Daisy", 0.22, 11), ("Buttercup", 0.18, 53), ("Clover", 0.3, 97))):
            drift = smoothstep(0.15, 0.55, noise.fbm(xy[:, 0] + dx, xy[:, 1] - dx, 3, scale=5.0))
            out = np.where((out < 0) & (rng.random(len(xy)) < share * drift), T[name], out)
        return out

    # Long grass costs more blades per tuft: a third fewer tufts for as many blades.
    meadow_mix = {"Meadow": 0.35, "LawnTall": 0.25, "Lawn": 0.12, "Rough": 0.15, "Seeding": 0.13}
    xy, proto, scale = tufts(meadow_full, meadow_sparse, 0.65, meadow_mix, meadow_flowers)
    on_track = _on_track(site, xy, sitework.HALF + 0.4)
    # On the track: rough, grazed grass on the strip between the ruts and the shoulders (none in the ruts).
    proto = np.where(on_track, rng.choice([T["Rough"], T["Sparse"], T["Weed"], T["LawnTall"]], size=len(xy),
                                          p=[0.45, 0.25, 0.1, 0.2]), proto)
    site.grass = Scatter([], xy, proto, scale, rng.uniform(0, 360, len(xy)))

    # The forest floor: woodland grass in patches where light gets down (gaps in the canopy, the
    # tree line), little or none in deep shade: patches, not an even sprinkle.
    def floor_full(xy):
        into = site.inside(xy[:, 0], xy[:, 1])
        light = open_(xy)
        patch = smoothstep(-0.1, 0.35, noise.fbm(xy[:, 0] + 3, xy[:, 1] - 8, 3, scale=5.0))
        g = (0.7 * light ** 1.0 + 0.45 * smoothstep(7.0, 1.0, into)) * (0.35 + 0.65 * patch) + 0.3
        return np.where(into > 0.5, np.clip(g, 0, 1), 0.0) * o.understorey ** 0.5

    def floor_sparse(xy):
        return np.full(len(xy), 0.5)

    floor_mix = {"Woodland": 0.7, "Rough": 0.2, "Seeding": 0.1}
    xy, proto, scale = tufts(floor_full, floor_sparse, 0.6, floor_mix)
    site.floor_grass = Scatter([], xy, proto, scale, rng.uniform(0, 360, len(xy)))

    # Clumps: taller grass and lupins in tussocks of one kind, in drifts, more towards the tree line.
    centres = points(0.002 * o.grass)
    into = site.inside(centres[:, 0], centres[:, 1])
    drift = noise.fbm(centres[:, 0] - 70, centres[:, 1] + 20, 3, scale=9.0)
    keep = (into < 0.0) & (rng.random(len(centres)) < smoothstep(-0.3, 0.3, drift) * (0.4 + 0.6 * smoothstep(-15, -1, into)))
    centres = centres[keep]
    kinds = list(sp.CLUMPS)
    w8 = np.array([sp.CLUMPS[k] for k in kinds], float)
    xy, index = [], []
    for c in centres:
        n = int(rng.integers(2, 10))
        xy.append(c + rng.normal(0, 0.9, (n, 2)))
        k = rng.choice(len(kinds), p=w8 / w8.sum())
        index.append(np.where(rng.random(n) < 0.85, k, rng.integers(0, len(kinds), n)))
    xy = np.vstack(xy) if xy else np.zeros((0, 2))
    index = np.concatenate(index) if index else np.zeros(0, int)
    ok = clear_of_trunks(xy, 0.3) & ~_on_track(site, xy, sitework.HALF + 1.2)
    xy, index = xy[ok], index[ok]
    site.clumps = Scatter(kinds, xy, index, np.clip(rng.lognormal(0, 0.2, len(xy)), 0.7, 1.4),
                          rng.uniform(0, 360, len(xy)))


def _on_track(site: Site, xy: np.ndarray, half: float) -> np.ndarray:
    """Which points are within `half` of the farm track's centreline."""
    out = np.zeros(len(xy), bool)
    tk = site.track
    if tk is None or not len(xy):
        return out
    lo, hi = tk.centre.min(0) - half, tk.centre.max(0) + half
    box = np.flatnonzero(np.all((xy > lo) & (xy < hi), axis=1))
    if len(box):
        off, _ = tk.nearest(xy[box, 0], xy[box, 1])
        out[box] = np.abs(off) < half
    return out


def _openness(site: Site):
    """A function giving how open the canopy is (0 closed, 1 open sky) at points, from the crowns."""
    x0, y0, x1, y1 = site.extent
    xs, ys = np.arange(x0, x1, 1.0), np.arange(y0, y1, 1.0)
    gx, gy = np.meshgrid(xs, ys)
    cover = np.zeros(gx.shape)
    for t in site.trees:
        if t.role == "under" or t.height < 6:
            continue
        r = t.crown * 0.85
        i0, i1 = np.searchsorted(xs, [t.x - r, t.x + r])
        j0, j1 = np.searchsorted(ys, [t.y - r, t.y + r])
        d = np.hypot(gx[j0:j1, i0:i1] - t.x, gy[j0:j1, i0:i1] - t.y)
        cover[j0:j1, i0:i1] += np.clip(1 - d / max(r, 0.1), 0, 1) * 0.8
    light = np.exp(-1.2 * cover)

    def at(xy: np.ndarray) -> np.ndarray:
        i = np.clip(((xy[:, 0] - x0)).astype(int), 0, len(xs) - 1)
        j = np.clip(((xy[:, 1] - y0)).astype(int), 0, len(ys) - 1)
        return light[j, i]

    return at


def _settle(site: Site) -> None:
    """Everything on the ground's surface."""
    for t in site.trees:
        # Stand a tree on the lowest ground under its trunk, so no root floats.
        r = max(t.dbh, 0.3)
        ring = [site.height(t.x + r * math.cos(a), t.y + r * math.sin(a)) for a in np.linspace(0, 6.28, 6)]
        t.z = float(min(min(ring), site.height(t.x, t.y)))
    for lg in site.logs:
        sink = lg.radius * (0.25 + 0.35 * lg.decay)
        lg.za = float(site.height(*lg.a)) + lg.radius - sink
        lg.zb = float(site.height(*lg.b)) + lg.radius - sink
    for s in site.stumps:
        s.z = float(site.height(s.x, s.y))
    for r in site.rocks + site.stones:
        r.z = float(site.height(r.x, r.y)) - r.sink
    for sc in (site.ferns, site.grass, site.clumps, site.floor_grass):
        sc.z = site.height(sc.xy[:, 0], sc.xy[:, 1]) if len(sc.xy) else np.zeros(0)


# --------------------------------------------------------------------------- walking


def walk(site: Site, body: float = 0.35, cell: float = 0.2) -> tuple[np.ndarray, float]:
    """Check a walker of `body` radius can get about, and find a route from the opening into the forest.

    Returns the route (from the open ground near the middle of the tree line to a
    point deep in the forest, through trees and round logs), and the share of the
    forest floor (the site's part) reachable from the opening.
    """
    o = site.options
    xs = np.arange(-o.width / 2, o.width / 2, cell) + cell / 2
    ys = np.arange(-o.depth / 2, o.depth / 2, cell) + cell / 2
    gx, gy = np.meshgrid(xs, ys)
    blocked = np.zeros(gx.shape, bool)

    def disc(x, y, r):
        r += body
        i0, i1 = np.searchsorted(xs, [x - r, x + r])
        j0, j1 = np.searchsorted(ys, [y - r, y + r])
        sub = (gx[j0:j1, i0:i1] - x) ** 2 + (gy[j0:j1, i0:i1] - y) ** 2 < r * r
        blocked[j0:j1, i0:i1] |= sub

    for t in site.trees:
        disc(t.x, t.y, t.walk)
    for s in site.stumps:
        disc(s.x, s.y, s.radius)
    for r in site.rocks:
        disc(r.x, r.y, 0.13 * r.scale)
    for lg in site.logs:
        a, b = np.array(lg.a), np.array(lg.b)
        if lg.radius <= 0.22:
            continue  # stepped over
        n = int(np.linalg.norm(b - a) / cell) + 2
        for t in np.linspace(0, 1, n):
            p = a + t * (b - a)
            disc(p[0], p[1], lg.radius)
    for a, b, r, _ in site.barriers:
        for t in np.linspace(0, 1, int(np.linalg.norm(b - a) / cell) + 2):
            p = a + t * (b - a)
            disc(p[0], p[1], r)
    # Too steep to walk: over 35 degrees.
    hx, hy = np.gradient(site.height(gx, gy), cell)
    blocked |= np.hypot(hx, hy) > math.tan(math.radians(35))
    st = site.stream
    if st is not None and st.bridge_at >= 0:
        # Over the footbridge: its deck, and on to the banks either end.
        a, b = st.bridge
        u = (b - a) / np.linalg.norm(b - a)
        d = _seg_dist_many(np.c_[gx.ravel(), gy.ravel()], a - u * 0.6, b + u * 0.6).reshape(gx.shape)
        blocked &= ~(d < st.bridge_width / 2 - 0.1)

    into = site.inside(gx, gy)
    forest = (into > 0) & ~blocked
    start_mask = (into < -2) & (into > -8) & ~blocked
    if not start_mask.any():
        return np.zeros((0, 2)), 0.0
    # Flood from the opening.
    seen = np.zeros(blocked.shape, bool)
    seen[start_mask] = True
    frontier = start_mask.copy()
    while frontier.any():
        grow = np.zeros_like(frontier)
        grow[1:] |= frontier[:-1]
        grow[:-1] |= frontier[1:]
        grow[:, 1:] |= frontier[:, :-1]
        grow[:, :-1] |= frontier[:, 1:]
        frontier = grow & ~blocked & ~seen
        seen |= frontier
    share = float((seen & forest).sum() / max(forest.sum(), 1))

    # A route: from the open ground in front of the middle of the tree line to the deepest point reached.
    js, is_ = np.nonzero(start_mask)
    k = int(np.argmin(np.hypot(gx[js, is_], gy[js, is_])))
    start = (int(js[k]), int(is_[k]))
    deep = np.where(seen & forest, into - 0.15 * np.abs(gx), -1e9)
    goal = np.unravel_index(int(np.argmax(deep)), deep.shape)
    # Keep away from things: cost rises near what is blocked.
    from_block = _distance(blocked, cell)
    cost = 1.0 + 2.5 * np.exp(-from_block / 0.6)
    path = _astar(blocked, cost, start, goal)
    route = np.array([[xs[i], ys[j]] for j, i in path]) if path else np.zeros((0, 2))

    # The other ways people go: to each thing to survey, from where the route sets off.
    reach = seen & ~blocked
    site.paths = []
    for target in _destinations(site):
        d = np.where(reach, np.hypot(gx - target[0], gy - target[1]), np.inf)
        if not np.isfinite(d).any():
            continue
        goal = np.unravel_index(int(np.argmin(d)), d.shape)
        way = _astar(blocked, cost, start, goal)
        if way:
            site.paths.append(_simplify(np.array([[xs[i], ys[j]] for j, i in way]), 0.15))
    if site.hut is not None:  # out of the hut's door to the opening (dug out, in winter)
        door = site.hut.to_world(0.0, sitework.HUT_D / 2)
        site.paths.append(np.array([door + site.hut.front * 0.6, door + site.hut.front * 9.0]))
    return _simplify(route, 0.15), share


def _destinations(site: Site) -> list[np.ndarray]:
    """Where people walk to: outside the ruin's doorway, over the footbridge, beside the trig."""
    out = []
    ruin = site.ruin
    if ruin is not None:
        front = ruin.walls[0]
        a, b, h = np.asarray(front["a"]), np.asarray(front["b"]), front["heights"]
        door = np.flatnonzero(h <= 0)
        if len(door):
            u = (b - a) / np.linalg.norm(b - a)
            at = a + u * (door.mean() + 0.5) * features.COLUMN
            inward = np.asarray(ruin.centre) - at
            out.append(at + inward / np.linalg.norm(inward) * 1.2)  # just inside the doorway
    st = site.stream
    if st is not None and st.bridge_at >= 0:
        a, b = st.bridge
        u = (b - a) / np.linalg.norm(b - a)
        # The far end from the opening, and on a little.
        far, near = (a, b) if site.inside(*a) > site.inside(*b) else (b, a)
        out.append(far + (far - near) / np.linalg.norm(far - near) * 2.0)
    sv = site.survey
    if sv is not None and sv.trig is not None:
        out.append(np.array(sv.trig[:2]) + np.array([0.0, -1.8]))
    # The stockpile's foot and the sample plot's centre: a crew goes to each.
    if site.stockpile is not None:
        sp = site.stockpile
        mid = (sp.a + sp.b) / 2
        out.append(mid + (mid - sp.a) / max(np.linalg.norm(mid - sp.a), 1e-6) * 0 + np.array([0, -(sp.half + 1.0)]))
    if site.plot is not None:
        out.append(site.plot.centre)
    if site.church is not None:  # in through its door, round its rooms
        out += [site.church.world(x, y) for x, y in site.church.destinations_local()]
    # And a few that just go off into the trees: deep in, to either side.
    o = site.options
    rng = np.random.default_rng(o.seed + 504)
    for side in (-1, 1, 0):
        for _ in range(60):
            x = side * rng.uniform(0.15, 0.42) * o.width if side else rng.uniform(-0.1, 0.1) * o.width
            y = rng.uniform(-o.depth / 2 + 4, o.depth / 2 - 4)
            if 10 < float(site.inside(x, y)) < 40:
                out.append(np.array([x, y]))
                break
    # Along the stream, on its bank, down out of the trees.
    if st is not None and len(st.centre) > 40:
        k = int(np.argmin(np.abs(site.inside(st.centre[:, 0], st.centre[:, 1]) - 18)))
        tang = st.centre[min(k + 1, len(st.centre) - 1)] - st.centre[max(k - 1, 0)]
        n = np.array([-tang[1], tang[0]]) / max(np.linalg.norm(tang), 1e-6)
        out.append(st.centre[k] + n * (st.water_half()[k] + 1.4))
    return out


_distance = chamfer_distance
_astar = astar


_simplify = geom2d.simplify
