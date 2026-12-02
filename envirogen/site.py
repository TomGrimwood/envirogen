"""A site built from features: say what is there, and envirogen makes the ground, the dressing and the
USD, with Blender doing the modelling.

    from envirogen.site import Site
    site = Site((60, 40), seed=3)
    site.ground(cover="grass", relief=0.8)
    road = site.road([(-30, -12), (0, -10), (30, -14)], width=6.5, kerb=True)
    site.driveway([(8, -7), (12, 4)], width=3.2, surface="concrete", edging=True)
    site.track([(-25, 18), (-5, 6), (20, 15)], ruts=True)
    site.stockpile((15, 8), height=2.5, surface="gravel")
    site.moss(amount=0.6, edges=True)
    site.rocks(25, size=(0.3, 1.2), moss=0.5)
    site.trees("conifer", 12, area=((-30, 12), (-10, 20)), height=(12, 20))
    site.props("drum", 6, near=(18, 2))
    site.grass(density=6)
    site.camera("overview", eye=(-20, -25, 12), target=(5, 5, 0))
    usd = site.build(name="Yard")      # <scenes>/Yard/Yard.usda, plan.png, plan.json; Blender if present

Each feature does its whole job in one call: shapes the terrain, paints its surface (soft-blended
in RTX by GroundBlend.mdl), keeps others clear of it, records ground truth (centre lines,
volumes), and queues what Blender makes for it (kerbs and edgings swept along curves, dashed lines
arrayed along curves, boulders displaced and remeshed, moss grown on their tops by geometry nodes)
and what USD instances (grass, gravel, stones, props, trees). The plan (`site.plan_png()`) is a
second's work; `build` does the rest.

For Omniverse: everything repeated is a PointInstancer or an instanceable reference to one
prototype; Blender decimates the ground to a face budget; the ground shader blends four layers.
"""

from __future__ import annotations

import json
import math
import shutil
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import config, geom2d
from .field import Heightfield, ops
from .field.noise import box_blur, cells2, fbm2, smin, smoothstep
from .meshdata import MeshData
from .scatter import Occupancy, by_density
from .seeds import Seeds
from .surfaces import SURFACES, surface

HERE = Path(__file__).resolve().parent

#: Road markings, kerbs and the like: (name, colour, roughness, lidar tag, coating).
BUILT = {
    "RoadPaint": ((0.85, 0.85, 0.82), 0.6, "asphalt", "paint"),
    "Kerb": ((0.6, 0.59, 0.56), 0.85, "concrete", "none"),
    "Edging": ((0.42, 0.33, 0.24), 0.8, "wood", "none"),
    "Timber": ((0.45, 0.36, 0.26), 0.8, "wood", "none"),
    "Steel": ((0.5, 0.5, 0.52), 0.45, "steel", "none"),
    "Rock": ((0.45, 0.43, 0.4), 0.9, "stone", "none"),
    "DirtRock": ((0.36, 0.3, 0.24), 0.95, "stone", "none"),
    "Moss": ((0.16, 0.26, 0.07), 0.95, "leaf_grass", "none"),
    "Water": ((0.05, 0.06, 0.05), 0.05, "water", "none"),
    "PegPaint": ((1.0, 0.15, 0.55), 0.5, "wood", "paint"),
}


@dataclass
class Sweep:
    """A profile swept along a path (Blender: a curve with a bevel object): kerbs, edgings, rails."""

    name: str
    path: np.ndarray  # [n, 2] plan, or [n, 3] with z above the ground
    profile: list  # [(across, up)] metres, closed
    material: str
    lift: float = 0.0  # metres above the ground


@dataclass
class Dashes:
    """Pieces repeated along a path (Blender: array + curve modifiers): dashed lines, kerb blocks."""

    name: str
    path: np.ndarray
    size: tuple[float, float, float]  # one piece: along, across, up
    gap: float  # metres between pieces
    material: str
    lift: float = 0.004


@dataclass
class Scatter:
    """Things instanced over the ground at build time, once its final shape is known."""

    kind: str  # grass, gravel, rocks, props, trees, posts
    xy: np.ndarray
    data: dict = field(default_factory=dict)


class Site:
    def __init__(self, size=(60.0, 40.0), *, seed: int = 1, cell: float = 0.1, centre=(0.0, 0.0), gap: float = 0.3):
        """A site `size` metres (x, y) about `centre`, ground on a grid of `cell` metres."""
        self.size = np.asarray(size, float)
        lo = np.asarray(centre, float) - self.size / 2
        self.hf = Heightfield.over(lo, lo + self.size, cell)
        self.seeds = Seeds(seed)
        self.seed = seed
        self.layers: dict[str, np.ndarray] = {}
        self.occ = Occupancy(gap=gap, cell=2.0)
        self.sweeps: list[Sweep] = []
        self.dashes: list[Dashes] = []
        self.scatters: list[Scatter] = []
        self.pieces: dict[str, dict] = {}  # Blender-made prototypes by name
        self.water: list[MeshData] = []
        self.cameras: dict[str, tuple] = {}
        self.truth: dict = {"seed": seed, "size": self.size.tolist()}
        self.edges: list[np.ndarray] = []  # hard edges moss likes (kerbs, edgings)
        self.marks: list[tuple] = []  # what the plan drawing shows: (kind, data, colour)
        self._ground_done = False
        self._relief_done = False
        self.rut_limit = 0.12  # m: the deepest that any number of passes sink the ground
        self._dent = None
        self.held = None  # 0..1 per cell: where surface relief is kept off (under cast concrete)

    # --------------------------------------------------------------------------- basics

    @property
    def lo(self):
        return self.hf.lo

    @property
    def hi(self):
        return self.hf.hi

    def rng(self, name: str, *keys) -> np.random.Generator:
        return self.seeds.rng(name, *keys)

    def paint(self, name: str, weight: np.ndarray) -> None:
        """Lay surface `name` over what is there, by `weight` (0..1 per grid cell)."""
        surface(name)
        w = np.clip(np.asarray(weight, float), 0, 1)
        for other in self.layers:
            if other != name:
                self.layers[other] = self.layers[other] * (1 - w)
        self.layers[name] = np.maximum(self.layers.get(name, self.hf.like()), w)

    @contextmanager
    def _local(self, lo, hi):
        """Work on the part of the grid over `lo`..`hi` (x, y) alone, for a feature that changes
        nothing beyond it: inside, `self.hf`, `self.layers`, `self.held` and the rut depths are that
        part's, and on the way out what was done there goes back into the whole. Noise is a function
        of x and y, so it is the same on the part; blurs see only the part, so give lo..hi margin
        enough for them. Yields `cut`, which cuts a whole-grid array to the part (anything else it
        returns as it is). If the part is most of the grid, or none of it, works on the whole."""
        hf = self.hf
        lo, hi = np.asarray(lo, float)[:2], np.asarray(hi, float)[:2]
        i0, j0 = np.clip(np.floor((lo - hf.lo[:2]) / hf.cell), 0, (hf.nx, hf.ny)).astype(int)
        i1, j1 = np.clip(np.ceil((hi - hf.lo[:2]) / hf.cell) + 1, 0, (hf.nx, hf.ny)).astype(int)
        whole = hf.z.shape
        if i1 - i0 < 2 or j1 - j0 < 2 or (i1 - i0) * (j1 - j0) > 0.5 * hf.z.size:
            yield lambda a: a
            return
        js, is_ = slice(j0, j1), slice(i0, i1)

        def cut(a):
            return a[js, is_] if isinstance(a, np.ndarray) and a.shape == whole else a

        layers, held, dent = self.layers, self.held, self._dent
        given = {n: w[js, is_].copy() for n, w in layers.items()}
        part = Heightfield(hf.lo[:2] + np.array([i0, j0]) * hf.cell, hf.cell, hf.z[js, is_].copy())
        self.hf, self.layers = part, dict(given)
        self.held = None if held is None else held[js, is_].copy()
        self._dent = None if dent is None or dent.shape != whole else dent[js, is_].copy()
        try:
            yield cut
        except BaseException:
            self.hf, self.layers, self.held, self._dent = hf, layers, held, dent
            raise
        z = hf.z.copy()  # a new array, as every change to the heights makes: no one's copy changes under them
        z[js, is_] = part.z
        for n, w in self.layers.items():
            if given.get(n) is not w:
                if n not in layers:
                    layers[n] = np.zeros(whole)
                layers[n][js, is_] = w
        if self.held is not None:
            held = np.zeros(whole) if held is None else held
            held[js, is_] = self.held
        if self._dent is not None:
            dent = np.zeros(whole) if dent is None or dent.shape != whole else dent
            dent[js, is_] = self._dent
        self.hf, self.layers, self.held, self._dent = hf, layers, held, dent
        hf.z = z

    def height(self, P) -> np.ndarray:
        return self.hf.sample(np.asarray(P, float)[..., :2])

    def distance_to(self, lines: list[np.ndarray]) -> np.ndarray:
        """Distance (m) from each grid cell to the nearest of some polylines: drawn onto the grid, then a
        chamfer distance transform (fast; to within about a cell)."""
        from .scatter.walk import chamfer_distance

        hit = np.zeros(self.hf.shape, bool)
        for line in lines:
            pts = geom2d.resample(np.asarray(line, float)[:, :2], self.hf.cell / 2)
            j, i = self.hf.index(pts)
            hit[j, i] = True
        return chamfer_distance(hit, self.hf.cell)

    def noise(self, name: str, scale: float, octaves: int = 3) -> np.ndarray:
        """A field of noise over the grid, about -1..1, features `scale` m across, its own per name."""
        return fbm2(self.hf.X, self.hf.Y, scale=scale, octaves=octaves, offset=self.seeds.int(name) % 1000)

    # --------------------------------------------------------------------------- ground

    def ground(self, *, cover: str = "grass", relief: float = 0.8, scale: float = 30.0, roughness: float = 0.12,
               slope=(0.0, 0.0), patches: dict | None = None) -> None:  # fmt: skip
        """Rolling ground: `relief` m of swell over `scale` m, `roughness` m of lumps, a tilt of
        `slope` (rise per metre in x, y), all `cover`. `patches` {surface: share} breaks the cover
        up with patches of others (e.g. {"sparse_grass": 0.3, "dirt": 0.1})."""
        hf = self.hf
        hf.z = (relief * self.noise("relief", scale) + roughness * self.noise("lumps", scale / 6)
                + slope[0] * hf.X + slope[1] * hf.Y)  # fmt: skip
        self.layers = {cover: hf.like(1.0)}
        for k, (name, share) in enumerate((patches or {}).items()):
            v = self.noise(f"patch{k}", 5.0, octaves=4)
            cut = np.quantile(v, 1 - share)  # the top `share` of the noise, edges feathered
            self.paint(name, smoothstep(cut - 0.2, cut + 0.15, v) * 0.85)
        self._ground_done = True

    def relief_field(self, name: str, kind: str, size: float) -> np.ndarray:
        """A field of relief over the grid from -0.5 to 0.5 about, features `size` m across (three
        cells at least: finer the mesh cannot show), its own per `name`: "CLOUDS" soft lumps,
        "VORONOI" clods (rounded lumps between cracks), "MUSGRAVE" crusty ridges."""
        hf = self.hf
        size = max(float(size), 3 * hf.cell)
        if kind == "VORONOI":
            lumps = np.clip(1.0 - cells2(hf.X, hf.Y, scale=size, seed=self.seeds.int(name) % 100_000) / 0.7, 0, 1)
            lumps = lumps**1.5  # rounded tops, narrow cracks
            # Centred on the lumps' own range (0 in a crack, 1 at a point), not this grid's: so the
            # same at a place whether worked out over the whole site or a part (`_local`).
            return lumps - 0.5
        if kind == "MUSGRAVE":
            return 0.5 - np.abs(self.noise(name, size, octaves=3)) - 0.25
        return 0.5 * self.noise(name, size, octaves=3)

    def surface_relief(self) -> None:
        """Each surface's own relief (`Surface.relief`) into the heights where it lies, by its
        weight: once, at build, so the ground's mesh, and what is laid on it, have it. Not where the
        ground is `held` (under a curb's concrete, which the ground stands just beneath)."""
        if self._relief_done:
            return
        self._relief_done = True
        free = 1.0 if self.held is None else 1.0 - self.held
        for name, w in self.layers.items():
            for k, (strength, size, kind) in enumerate(SURFACES[name].reliefs()):
                if strength > 0 and w.max() > 0.05:
                    self.hf.z = self.hf.z + free * w * strength * self.relief_field(f"relief {name} {k}", kind, size)

    def worked(self, *, on=("fill", "loose_fill", "dirt", "dark_soil", "topsoil", "farm_soil", "mud"),
               passes: int = 60, vehicles=None, age=(0.15, 0.5), weather: float = 0.12,
               tilled: float = 0.35, furrow=(0.5, 0.03), clods=(0.035, 0.22), swales=(0.05, 1.6)) -> int:  # fmt: skip
        """Ground worked for years, subtle everywhere on the surfaces `on`: `passes` old machine passes
        across the site, tracks and tyres as `drive` prints them (`vehicles` {name: weight}; strength
        `age`, fainter the older), weathered soft (their edges rounded over `weather` m) so they read as
        churned soil, not tracks; old tilling's furrows (`furrow` spacing and depth, m) left in patches
        over `tilled` of it, wandering and worn; clods (`clods` height and size, m) and erosion's swales
        (`swales` depth and size, m) over all of it. Call it before the newer tracks, which print over
        it. Returns how many passes were laid."""
        from .field import tracks

        self._need_ground()
        hf = self.hf
        mask = np.clip(sum((self.layers[n] for n in on if n in self.layers), hf.like()), 0, 1)
        rng = self.rng("worked")
        before = hf.z.copy()
        # Old passes: gentle curves from edge to edge, any way across.
        mix = vehicles or {"dozer": 0.35, "loader": 0.25, "truck": 0.2, "excavator": 0.1, "roller": 0.1}
        names, weights = list(mix), np.array(list(mix.values()), float)
        lo, hi = self.lo, self.hi
        centre, reach = (lo + hi) / 2, float(np.linalg.norm(hi - lo)) / 2 + 4
        work = Heightfield(hf.lo, hf.cell, hf.z.copy())
        for _ in range(passes):
            a = rng.uniform(0, 2 * np.pi)
            through = centre + rng.uniform(-0.45, 0.45, 2) * (hi - lo)
            d = np.array([np.cos(a), np.sin(a)])
            n = np.array([-d[1], d[0]])
            t = np.linspace(-reach, reach, 24)
            bend = rng.uniform(-0.08, 0.08) * t**2 / reach + rng.uniform(-2, 2) * np.sin(t / rng.uniform(6, 14))
            path = through + t[:, None] * d + bend[:, None] * n
            path = geom2d.smooth_path(path, 1.0, 0.25)
            v = tracks.VEHICLES[names[rng.choice(len(names), p=weights / weights.sum())]]
            work.z, _ = tracks.drive(work, path, v, strength=float(rng.uniform(*age)), fade=(2.0, 2.0))
        driven = work.z - before
        # Weathered: most of each mark's crispness rounded off, some kept where it was fresher.
        r = max(1, round(weather / hf.cell / 2))
        soft = box_blur(driven, r)
        churn = 0.3 * driven + 0.7 * soft
        # Tilled once, long ago: furrows across one way, wandering, worn, in patches.
        heading = rng.uniform(0, np.pi)
        across = -np.sin(heading) * hf.X + np.cos(heading) * hf.Y
        wander = 1.6 * self.noise("furrow wander", 9.0)
        spacing, depth = furrow
        rows = 0.5 * np.cos(2 * np.pi * across / spacing + wander)
        patch = self.noise("tilled", 12.0, octaves=3)
        keep = smoothstep(np.quantile(patch, 1 - tilled) - 0.1, np.quantile(patch, 1 - tilled) + 0.15, patch)
        worn = 0.5 + 0.5 * smoothstep(-0.4, 0.6, self.noise("furrows worn", 3.0))
        tilling = depth * rows * keep * worn
        height, size = clods
        lumps = height * self.relief_field("worked clods", "VORONOI", size)
        crumbs = 0.4 * height * self.relief_field("worked crumbs", "CLOUDS", size * 0.6)
        deep, wide = swales
        dips = deep * self.relief_field("worked swales", "CLOUDS", wide)
        hf.z = before + mask * (churn + tilling + lumps + crumbs + dips)
        self.truth["worked"] = {"passes": passes, "on": [n for n in on if n in self.layers], "tilled": tilled}
        return passes

    def history(self, *, on=("fill", "loose_fill", "dirt", "dark_soil", "topsoil", "farm_soil"),
                weeks=(1.0, 30.0), passes: float = 1.5, filled: float = 3.0, scrapes: float = 1.2,
                dumps: float = 2.0, puddles: float = 2.0, vehicles=None, keep_out: float = 3.0) -> list[dict]:  # fmt: skip
        """Things done on the ground in the `weeks` before (each its own age), weathered by that age: its
        crisp edges rounded and its height settling the older it is; freshly turned soil darker (damp
        subsoil: `dirt`, a surface a worked site has already), fading to the ground round it. How many of each per 1000 m² of site:
        `passes` machine runs (a dozer three weeks ago, its tread darker while fresh); `filled` holes
        dug and filled back in (loose, clumpy, mounded when fresh, settled into a dip later, spill round
        the rim); `scrapes` blade scrapes (a cut strip, windrows of loose soil along its sides, a heap
        where the blade lifted); `dumps` bucket loads tipped and spread; `puddles` dried puddles in low
        spots (a smooth dip, darker silt). All on the surfaces `on`, `keep_out` m in from the site's
        edge. Call after `worked` and before the newest tracks. Returns what was done, oldest first
        (also in the site's truth, "history")."""

        self._need_ground()
        hf = self.hf
        rng = self.rng("history")
        mask = np.clip(sum((self.layers[n] for n in on if n in self.layers), hf.like()), 0, 1)
        lo, hi = self.lo + keep_out, self.hi - keep_out
        soil = np.argwhere(mask > 0.8)

        def somewhere() -> np.ndarray:
            for _ in range(200):
                i, j = soil[rng.integers(len(soil))]
                p = np.array([hf.X[i, j], hf.Y[i, j]])
                if np.all(p > lo) and np.all(p < hi):
                    return p
            return (lo + hi) / 2

        def lumps(name, height, size):
            return height * self.relief_field(name, "VORONOI", size)

        per = float(np.prod(self.size)) / 1000.0
        passes, filled, scrapes, dumps, puddles = (
            int(round(n * per)) for n in (passes, filled, scrapes, dumps, puddles)
        )

        done = []
        mix = vehicles or {"dozer": 0.5, "loader": 0.3, "excavator": 0.2}
        names, weights = list(mix), np.array(list(mix.values()), float)
        events = (["pass"] * passes + ["filled"] * filled + ["scrape"] * scrapes + ["dump"] * dumps
                  + ["puddle"] * puddles)  # fmt: skip
        # As many last month as in the months before (evenly in log time); oldest first: newer print over.
        ages = np.sort(np.exp(rng.uniform(math.log(weeks[0]), math.log(weeks[1]), len(events))))[::-1]
        order = rng.permutation(len(events))
        for age, k in zip(ages, order, strict=True):
            kind, age = events[k], float(age)
            key = f"history {len(done)}"
            c = somewhere()
            if kind == "pass":
                a = rng.uniform(0, 2 * np.pi)
                d = np.array([np.cos(a), np.sin(a)])
                length = rng.uniform(10, 30)
                t = np.linspace(-length / 2, length / 2, 12)
                bend = rng.uniform(-0.15, 0.15) * t**2 / length
                path = c + t[:, None] * d + bend[:, None] * np.array([-d[1], d[0]])
                vehicle = names[rng.choice(len(names), p=weights / weights.sum())]
                self.old_run(path, vehicle=vehicle, strength=rng.uniform(0.5, 0.9), weeks=age, on=on)
                done.append(
                    {"kind": kind, "weeks_ago": round(age, 1), "vehicle": vehicle, "path": path.round(2).tolist()}
                )
                continue
            if kind == "scrape":
                a = rng.uniform(0, 2 * np.pi)
                d = np.array([np.cos(a), np.sin(a)])
                length = rng.uniform(5, 14)
                what = self.scrape(c - d * length / 2, c + d * length / 2, width=rng.uniform(2.4, 3.4),
                                   depth=rng.uniform(0.03, 0.07), weeks=age, on=on)  # fmt: skip
                done.append({"kind": kind, "weeks_ago": round(age, 1), **what})
                continue
            if kind == "puddle":  # in a low spot
                cs = [somewhere() for _ in range(12)]
                c = min(cs, key=lambda p: float(hf.sample(p[None])[0]))
            radius = rng.uniform(*{"filled": (0.7, 1.8), "dump": (0.5, 1.1), "puddle": (0.6, 1.6)}[kind])
            # Its reach: the spill or spread with its wandering edge, and the blurs after.
            m = 2.5 * radius * (1 + min(age / 10.0, 1.5)) + 1.5
            with self._local(c - m, c + m) as cut:
                self._history_mark(kind, key, c, radius, age, cut(mask), rng, lumps)
            done.append({"kind": kind, "weeks_ago": round(age, 1), "centre": c.round(2).tolist(),
                         "radius": round(radius, 2)})  # fmt: skip
        self.truth["history"] = done
        return done

    def _blob(self, c, radius, name):
        """0..1 over a ragged patch about `radius` m round `c`, its edge wandering by a quarter."""
        d = np.hypot(self.hf.X - c[0], self.hf.Y - c[1])
        rim = radius * (1 + 0.25 * self.noise(name, radius * 0.8, octaves=2))
        return smoothstep(rim * 1.15, rim * 0.75, d)

    def _history_mark(self, kind, key, c, radius, age, mask, rng, lumps) -> None:
        """One of `history`'s marks round `c`, `age` weeks old: a hole filled in, a load tipped or a
        dried puddle, weathered by its age, on `mask`."""
        hf, blob, fresh = self.hf, self._blob, self._fresh
        if kind == "filled":
            patch = blob(c, radius, key)
            rise = 0.1 * math.exp(-age / 4.0) - 0.05 * (1 - math.exp(-age / 8.0))  # mounded, then settles
            spill = blob(c, radius * 1.35, key + " spill") - patch
            delta = patch * (rise + lumps(key + " clods", 0.05, 0.28)) + 0.025 * np.clip(spill, 0, 1) * lumps(
                key + " spill clods", 1.0, 0.2)  # fmt: skip
            self.paint("loose_fill", patch * 0.9)
            self.paint("dirt", patch * 0.85 * fresh(age))
        elif kind == "dump":
            spread = 1 + min(age / 10.0, 1.5)  # spread out and slumped as it ages
            patch = blob(c, radius * spread, key)
            delta = patch**1.5 * (rng.uniform(0.12, 0.25) / spread**2) + patch * lumps(key + " clods", 0.06, 0.3)
            self.paint("loose_fill", patch * 0.95)
            self.paint("dirt", patch * 0.85 * fresh(age))
        else:  # a dried puddle: a low spot, its bottom smooth, darker silt
            patch = blob(c, radius, key)
            smooth = box_blur(hf.z, round(0.4 / hf.cell), passes=2)
            delta = patch * (smooth - hf.z - rng.uniform(0.015, 0.035))
            self.paint("dirt", patch * 0.7)
        hf.z = hf.z + mask * self._weathered(delta, age)

    #: The surfaces that are soil: worked, scraped, pushed about.
    SOIL = ("fill", "loose_fill", "dirt", "dark_soil", "topsoil", "farm_soil", "mud")

    def _weathered(self, delta: np.ndarray, age: float) -> np.ndarray:
        """`delta` (a change to the heights) as `age` weeks of rain and wind leave it: its edges
        rounded over 1.5 cm a week's square root, and settled by up to 60 percent."""
        r = round(0.015 * math.sqrt(age) / self.hf.cell)
        return (0.4 + 0.6 * math.exp(-age / 20.0)) * (box_blur(delta, r) if r > 0 else delta)

    @staticmethod
    def _fresh(age: float) -> float:
        """How much darker freshly turned soil still is after `age` weeks (damp subsoil drying)."""
        return math.exp(-age / 10.0)

    def _soil(self, on) -> np.ndarray:
        return np.clip(sum((self.layers[n] for n in on if n in self.layers), self.hf.like()), 0, 1)

    def old_run(self, path, *, vehicle: str = "dozer", strength: float = 0.7, weeks: float = 4.0,
                on=SOIL, spare=None) -> dict:  # fmt: skip
        """A machine's run along `path` `weeks` ago, as `drive` prints it then weathered by its age;
        its tread darker while fresh. On the surfaces `on`; not where `spare` (0..1 over the grid,
        e.g. a pile standing there now) is 1. Returns what was done."""
        from .field import tracks

        self._need_ground()
        v = tracks.VEHICLES[vehicle] if isinstance(vehicle, str) else vehicle
        path = geom2d.smooth_path(np.asarray(path, float)[:, :2], 1.0, 0.25)
        m = max(abs(o) for o in v.strips) + v.width / 2 + 2.0  # its strips, berms and weathering
        with self._local(path.min(0) - m, path.max(0) + m) as cut:
            hf = self.hf
            z, f = tracks.drive(hf, path, v, strength=strength, fade=(1.5, 1.5))
            keep = self._soil(on) * (1.0 if spare is None else 1.0 - cut(spare))
            hf.z = hf.z + keep * self._weathered(z - hf.z, weeks)
            self.paint("dirt", f["grooves"] * 0.7 * self._fresh(weeks) * keep)
            self.paint("dirt", f["footprint"] * 0.5 * math.exp(-weeks / 12.0) * keep)
        return {"vehicle": v.name, "weeks_ago": round(weeks, 1), "path": path.round(2).tolist()}

    def scrape(self, start, end, *, width: float = 3.0, depth: float = 0.05, windrow: float = 0.07,
               heap: float = 0.14, weeks: float = 4.0, on=SOIL, spare=None, lumps: float = 2.0) -> dict:  # fmt: skip
        """A blade scrape from `start` to `end` (x, y) `weeks` ago: a strip `width` m wide cut `depth` m
        under the ground smoothed, windrows of loose soil `windrow` m high along both sides, a heap
        `heap` m high where the blade lifted at `end`; then weathered by its age, loose soil darker
        while fresh. `lumps`: how lumpy the windrows and heap are (each `1 + lumps` times as high at
        most: a few centimetres' windrow can be very lumpy; a tall one, a little). On the surfaces
        `on`; not where `spare` (0..1) is 1. Returns what was done."""
        self._need_ground()
        a, b = np.asarray(start, float)[:2], np.asarray(end, float)[:2]
        # Its reach: the windrows and heap a metre or two past the strip, and the level it is cut to
        # is the ground blurred over 1.5 m twice.
        m = width / 2 + 5.0
        with self._local(np.minimum(a, b) - m, np.maximum(a, b) + m) as cut:
            return self._scrape(a, b, width, depth, windrow, heap, weeks, on, cut(spare), lumps)

    def _scrape(self, a, b, width, depth, windrow, heap, weeks, on, spare, lumps) -> dict:
        hf = self.hf
        length = float(np.linalg.norm(b - a))
        d = (b - a) / max(length, 1e-9)
        n = np.array([-d[1], d[0]])
        c = (a + b) / 2
        along = (hf.X - c[0]) * d[0] + (hf.Y - c[1]) * d[1]
        across = (hf.X - c[0]) * n[0] + (hf.Y - c[1]) * n[1]
        inside = smoothstep(length / 2 + 0.4, length / 2, np.abs(along)) * smoothstep(
            width / 2 + 0.15, width / 2 - 0.15, np.abs(across))  # fmt: skip
        level = box_blur(hf.z, round(1.5 / hf.cell), passes=2) - depth
        cut = inside * (level - hf.z)
        ridge = np.exp(-(((np.abs(across) - width / 2 - 0.3) / 0.25) ** 2))
        ridge *= smoothstep(length / 2 + 0.6, length / 2 - 0.4, np.abs(along))
        lift = np.exp(-((along - length / 2 - 0.6) ** 2 + across**2) / 0.7**2)
        key = f"scrape {len(self.truth.get('scrapes', []))}"
        lumpy = 1 + lumps * self.relief_field(key, "VORONOI", 0.22)
        keep = self._soil(on) * (1.0 if spare is None else 1.0 - spare)
        hf.z = hf.z + keep * self._weathered(cut + (windrow * ridge + heap * lift) * lumpy, weeks)
        loose = np.clip(ridge + lift, 0, 1) * keep
        self.paint("fill", inside * 0.8 * keep)
        self.paint("loose_fill", loose * 0.85)
        self.paint("dirt", loose * 0.8 * self._fresh(weeks))
        what = {"from": a.round(2).tolist(), "to": b.round(2).tolist(), "width": round(width, 2),
                "weeks_ago": round(weeks, 1)}  # fmt: skip
        self.truth.setdefault("scrapes", []).append(what)
        return what

    def pushed_up(self, pile: dict, *, pushes: int = 24, reach=(6.0, 25.0), weeks: float = 8.0,
                  vehicle: str = "dozer", width: float = 3.2, depth=(0.06, 0.15), lanes=(1, 3),
                  on=SOIL) -> list[dict]:  # fmt: skip
        """How a pile (the record `stockpile` returned) got there, `weeks` ago: `pushes` dozer runs from
        the ground about it (`reach` m out) to its toe, from every side, each a blade scrape `width` m
        wide cut `depth` m into the ground it took the soil from, with windrows, and the dozer's tracks
        over it, all weathered by about that age (a few days either way); each lane pushed `lanes` times
        (a blade's width or so apart), so the ground it was won from is lowered; none on the pile itself.
        Returns the pushes (also in the site's truth, "pushed_up")."""
        hf = self.hf
        rng = self.rng("pushed up", len(self.truth.get("pushed_up", [])))
        c = np.asarray(pile["centre"], float)
        foot = np.asarray(pile["footprint"], float)
        on_pile = geom2d.inside_polygon(np.stack([hf.X.ravel(), hf.Y.ravel()], -1), foot).reshape(hf.z.shape)
        spare = box_blur(on_pile.astype(float), max(1, round(0.5 / hf.cell)))
        done = []
        angles = np.sort(rng.uniform(0, 2 * np.pi, pushes))
        for a in angles:
            out = np.array([np.cos(a), np.sin(a)])
            # The toe: where a ray out from the middle leaves the footprint.
            r = 0.0
            while geom2d.inside_polygon((c + out * r)[None], foot)[0] and r < 200:
                r += 0.25
            toe = c + out * r
            side = np.array([-out[1], out[0]])
            start = toe + out * rng.uniform(*reach) + side * rng.uniform(-2, 2)
            age = weeks * rng.uniform(0.85, 1.15)
            for k in range(int(rng.integers(lanes[0], lanes[1] + 1))):
                shift = side * (k - 0.5) * width * rng.uniform(0.6, 0.9)
                what = self.scrape(start + shift, toe + shift, width=width, depth=rng.uniform(*depth),
                                   windrow=0.1, heap=0.0, weeks=age, on=on, spare=spare)  # fmt: skip
                self.old_run(np.array([start + shift - out * 2, toe + shift]), vehicle=vehicle,
                             strength=rng.uniform(0.7, 1.0), weeks=age, on=on, spare=spare)  # fmt: skip
                done.append(what)
        self.truth.setdefault("pushed_up", []).extend(done)
        return done

    def weather(self, *, on=("fill", "loose_fill", "dirt", "dark_soil", "topsoil", "farm_soil", "mud"),
                rills=(0.08, 2.2), steep: float = 10.0, talus: float = 38.0, crumble: int = 14) -> None:  # fmt: skip
        """Weeks of rain and wind on the ground as it is now, on the surfaces `on` (trenchgen's
        weathering, everywhere): edges steeper than soil stands (`talus` degrees) crumbled into rounded
        shoulders (`crumble` passes of `ops.thermal_erode`): a scrape's lip, a windrow, a pile's crest;
        and rills down every slope steeper than about `steep` degrees, deeper the steeper (`rills`:
        depth and length, m), run straight down it: noise smeared along the fall line, its streaks
        carved in. Call it once what has stood a while is built (a stockpile), before fresh tracks."""
        hf = self.hf
        mask = np.clip(sum((self.layers[n] for n in on if n in self.layers), hf.like()), 0, 1)
        crumbled = ops.thermal_erode(hf.z, hf.cell, talus_deg=talus, rate=0.3, iters=crumble)
        hf.z = hf.z + mask * (crumbled - hf.z)
        # The fall line, from the ground smoothed over half a metre (not every clod's own slope).
        smooth = box_blur(hf.z, max(1, round(0.25 / hf.cell)), passes=2)
        gy, gx = np.gradient(smooth, hf.cell)
        slope = np.hypot(gx, gy)
        down = -np.stack([gx, gy], -1) / np.maximum(slope, 1e-9)[..., None]
        on_slope = smoothstep(math.tan(math.radians(steep * 0.6)), math.tan(math.radians(steep * 1.6)), slope)
        depth, length = rills
        speckle = self.noise("rill seeds", max(3 * hf.cell, 0.12), octaves=2)
        steps = max(4, round(length / 2 / (2 * hf.cell)))
        P = np.stack([hf.X, hf.Y], -1)
        streaks = np.zeros_like(hf.z)
        for k in range(-steps, steps + 1):
            at = P + down * (k * 2 * hf.cell)
            streaks += hf.sample(at[..., 0], at[..., 1], field=speckle)
        streaks /= 2 * steps + 1
        streaks /= max(float(streaks[on_slope > 0.5].std()) if (on_slope > 0.5).any() else 1.0, 1e-9)
        channels = smoothstep(0.5, 1.3, streaks)  # the strongest streaks: the rills, narrow
        hf.z = hf.z - mask * on_slope * depth * channels * np.clip(slope / math.tan(math.radians(35)), 0.3, 1.2)
        self.truth["weathered"] = {"talus_deg": talus, "rills": list(rills)}

    def _need_ground(self):
        if not self._ground_done:
            self.ground()

    # --------------------------------------------------------------------------- linear features

    def road(self, path, *, width: float = 6.5, surface: str = "asphalt", shoulder: str = "road_gravel",
             shoulder_width: float = 0.8, crown: float = 0.025, kerb: bool = False, lines: str = "dashed",
             batter: float = 3.0) -> dict:  # fmt: skip
        """A sealed road: formed into the ground (crowned, cut and filled, batters `batter` m across
        per m of height), `surface` on it, `shoulder` beside it; kerbs (swept in Blender) and road
        markings (`lines` "dashed" centre, "solid" edges, "both", or None; arrayed in Blender)."""
        self._need_ground()
        path = geom2d.smooth_path(np.asarray(path, float), 2.0, 0.5)
        half = width / 2
        reach = half + shoulder_width + (0.3 if kerb else 0)
        self.hf.z, f = ops.corridor(self.hf, path, ops.road(half, crown=crown), reach=reach, mode="set", batter=batter,
                                    smooth=10, ends="open")  # fmt: skip
        a = np.abs(f["offset"])
        if shoulder and shoulder_width > 0 and not kerb:
            self.paint(shoulder, smoothstep(reach + 0.3, reach - 0.2, a) * smoothstep(half - 0.05, half + 0.1, a))
        self.paint(surface, smoothstep(half + 0.06, half - 0.06, a))
        self.occ.keep_clear_path(path, reach + 0.3)
        if kerb:
            prof = [(-0.15, -0.05), (-0.15, 0.15), (0.0, 0.15), (0.02, 0.0), (0.02, -0.05)]  # 150 mm upstand
            for side in (1, -1):
                edge = geom2d.offset(path, side * (half + 0.02))
                p = prof if side > 0 else [(-x, y) for x, y in prof]
                self.sweeps.append(Sweep(f"Kerb{len(self.sweeps)}", edge, p, "Kerb"))
                self.edges.append(edge)
        if lines in ("dashed", "both"):
            self.dashes.append(Dashes(f"CentreLine{len(self.dashes)}", path, (3.0, 0.1, 0.004), 7.0, "RoadPaint"))
        if lines in ("solid", "both"):
            for side in (1, -1):
                self.sweeps.append(Sweep(f"EdgeLine{len(self.sweeps)}", geom2d.offset(path, side * (half - 0.25)),
                                         [(-0.05, 0), (-0.05, 0.004), (0.05, 0.004), (0.05, 0)], "RoadPaint", 0.002))  # fmt: skip
        rec = {"centre": path.round(2), "width": width, "surface": surface, "length": round(geom2d.length(path), 2)}
        self.truth.setdefault("roads", []).append(rec)
        self.marks.append(("line", path, width, SURFACES[surface].colour))
        return rec

    def driveway(self, path, *, width: float = 3.2, surface: str = "concrete", raise_: float = 0.03,
                 edging: bool = True, batter: float = 1.5) -> dict:  # fmt: skip
        """A driveway or path: a level-across slab of `surface` following the ground along its length,
        raised `raise_` m, with timber edging boards along both sides (swept in Blender)."""
        self._need_ground()
        path = geom2d.smooth_path(np.asarray(path, float), 1.0, 0.25)
        half = width / 2
        self.hf.z, f = ops.corridor(self.hf, path, lambda off: np.full_like(off, raise_), reach=half, mode="set",
                                    batter=batter, smooth=4, ends="square")  # fmt: skip
        self.paint(surface, smoothstep(half + 0.04, half - 0.04, np.abs(f["offset"])) * (f["weight"] > 0))
        self.occ.keep_clear_path(path, half + 0.2)
        if edging:
            for side in (1, -1):
                edge = geom2d.offset(path, side * (half + 0.025))
                self.sweeps.append(Sweep(f"Edging{len(self.sweeps)}", edge,
                                         [(-0.02, -0.12), (-0.02, 0.03), (0.02, 0.03), (0.02, -0.12)], "Edging"))  # fmt: skip
                self.edges.append(edge)
        rec = {"centre": path.round(2), "width": width, "surface": surface}
        self.truth.setdefault("driveways", []).append(rec)
        self.marks.append(("line", path, width, SURFACES[surface].colour))
        return rec

    def track(self, path, *, width: float = 3.0, surface: str = "road_gravel", ruts: bool = True,
              centre: str | None = "sparse_grass", gauge: float = 1.8) -> dict:  # fmt: skip
        """A farm or haul track: formed gravel, wheel ruts (see `ruts`), grass up the middle."""
        self._need_ground()
        path = geom2d.smooth_path(np.asarray(path, float), 2.0, 0.5)
        half = width / 2
        self.hf.z, f = ops.corridor(self.hf, path, ops.road(half, crown=0.02), reach=half, mode="set", batter=2.0,
                                    smooth=6, ends="taper", taper=2.0)  # fmt: skip
        a = np.abs(f["offset"])
        edge_noise = 0.15 * self.noise("track edge", 1.5)
        self.paint(surface, smoothstep(half + 0.1, half - 0.2, a + edge_noise) * f["weight"])
        if centre:
            self.paint(centre, smoothstep(0.45, 0.2, a + 0.5 * edge_noise) * f["weight"] * 0.9)
        self.occ.keep_clear_path(path, half + 0.3)
        rec = {"centre": path.round(2), "width": width, "surface": surface}
        if ruts:
            rec["ruts"] = self.ruts(path, gauge=gauge)
        self.truth.setdefault("tracks", []).append(rec)
        self.marks.append(("line", path, width, SURFACES[surface].colour))
        return rec

    def ruts(self, path, *, gauge: float = 1.8, width: float = 0.38, depth: float = 0.08, surface: str = "mud",
             puddles: float = 0.35) -> dict:  # fmt: skip
        """Wheel ruts: two dished grooves `gauge` m apart, `depth` deep, wandering a little, `surface`
        in them, and puddles standing in the deepest stretches (`puddles` share of their length)."""
        self._need_ground()
        path = geom2d.resample(np.asarray(path, float)[:, :2], 0.25)
        rng = self.rng("ruts", len(self.truth.get("ruts", [])))
        out = []
        for side in (1, -1):
            wander = 0.08 * np.sin(geom2d.arclength(path) / rng.uniform(6, 12) + rng.uniform(0, 6))
            rut = geom2d.offset(path, side * gauge / 2 + wander)
            dz = depth * (1 + 0.35 * fbm2(rut[:, 0], rut[:, 1], scale=4, offset=rng.uniform(0, 100)))
            s_rut = geom2d.arclength(rut)
            ground = geom2d.resample(np.c_[rut, self.hf.sample(rut)], 0.25)
            g_s = geom2d.arclength(ground[:, :2])
            g_z = np.convolve(np.pad(ground[:, 2], 8, mode="edge"), np.ones(17) / 17, "valid")

            def level(s, g_s=g_s, g_z=g_z, s_rut=s_rut, dz=dz):
                return np.interp(s, g_s, g_z) - np.interp(s, s_rut, dz) + depth

            self.hf.z, f = ops.corridor(self.hf, rut, ops.dish(depth, width / 2), reach=width / 2, mode="cut",
                                        level=level, ends="taper", taper=1.5)  # fmt: skip
            self.paint(surface, f["weight"] * smoothstep(width / 2 + 0.05, width / 4, np.abs(f["offset"])))
            if puddles > 0:
                s = geom2d.arclength(rut)
                at = 0.0
                while at < s[-1]:
                    n = rng.uniform(1.0, 4.0)
                    if rng.random() < puddles:
                        seg = rut[(s >= at) & (s <= at + n)]
                        if len(seg) > 2:
                            floor = self.hf.sample(seg).min()
                            p = MeshData.concat([_flat_strip(seg, width * 0.9, floor + depth * 0.45)])
                            self.water.append(p)
                    at += n * rng.uniform(1.5, 3.0)
            out.append(rut.round(2))
        self.truth.setdefault("ruts", []).append({"lines": out, "gauge": gauge, "depth": depth})
        return {"lines": out, "gauge": gauge, "depth": depth}

    def drain(self, path, *, width: float = 1.0, depth: float = 0.8, batter: float = 1.0, fall: float = 1 / 200,
              surface: str = "dirt") -> dict:  # fmt: skip
        """An open drain or trench cut along `path`, falling `fall` along its length from where it starts."""
        self._need_ground()
        path = np.asarray(path, float)
        start = float(self.hf.sample(path[:1])[0])
        reach = width / 2 + depth * batter
        self.hf.z, f = ops.corridor(self.hf, path, ops.trapezoid(width / 2, depth, batter), reach=reach, mode="cut",
                                    level=lambda s: start - s * fall, ends="open")  # fmt: skip
        self.paint(surface, f["weight"])
        self.occ.keep_clear_path(path, reach + 0.3)
        rec = {"centre": path.round(2), "invert_start": round(start - depth, 3), "fall": fall, "width": width}
        self.truth.setdefault("drains", []).append(rec)
        self.marks.append(("line", path, reach * 2, SURFACES[surface].colour))
        return rec

    def ditch(self, path, *, width: float = 1.4, depth: float = 0.2, wander: float = 0.4, vary: float = 0.45,
              floor: str = "dirt", lumps: float = 0.03) -> dict:  # fmt: skip
        """A small roadside ditch that follows the ground along `path`: a dish about `width` m across and
        `depth` m deep, both changing along it by up to `vary` of themselves (narrow and shallow here,
        wide and deep there), its line wandering up to `wander` m off the path, its banks lumpy
        (`lumps` m) and slumped unevenly, `floor` showing raggedly in its bottom. Its record is the
        site's truth ("ditches"): its line, and its width and depth along it. Returns it."""
        self._need_ground()
        hf = self.hf
        k = len(self.truth.get("ditches", []))
        rng = self.rng("ditch", k)
        line = geom2d.resample(np.asarray(path, float)[:, :2], 0.25)
        s = geom2d.arclength(line)
        off0 = rng.uniform(0, 100)

        def along(name, scale):
            return fbm2(s, np.full_like(s, 3.1 * k + len(name)), scale=scale, octaves=3, offset=off0 + len(name))

        line = geom2d.offset(line, wander * np.clip(1.6 * along("wander", 9.0), -1, 1))
        s = geom2d.arclength(line)
        w = width * np.clip(1 + vary * 1.8 * along("width", 5.0), 0.35, 2.0)
        d = depth * np.clip(1 + vary * 1.8 * along("depth", 4.0), 0.25, 2.0)
        lean = 0.35 * np.clip(1.5 * along("lean", 6.0), -1, 1)  # the deepest line off-centre: one bank steeper

        def profile(off, at):
            half = np.interp(at, s, w) / 2
            u = off / half - np.interp(at, s, lean)
            u = np.where(u < 0, u / (1 - np.interp(at, s, lean)), u / (1 + np.interp(at, s, lean)))
            return -np.interp(at, s, d) * np.clip(1 - u**2, 0, 1) ** 1.3

        reach = float(w.max()) / 2 * 1.5
        hf.z, f = ops.corridor(hf, line, profile, reach=reach, mode="add", level=0.0, ends="taper", taper=2.0)
        near = f["weight"] > 0
        bank = np.clip(1 - (np.abs(f["offset"]) / reach) ** 2, 0, 1) * near
        hf.z = hf.z + lumps * bank * self.relief_field(f"ditch lumps {k}", "VORONOI", 0.35)
        hf.z = hf.z + 0.6 * lumps * bank * self.noise(f"ditch slump {k}", 0.8)
        half = np.interp(np.clip(f["along"], 0, s[-1]), s, w) / 2
        ragged = 0.35 + 0.25 * self.noise(f"ditch floor {k}", 1.0)
        self.paint(floor, near * smoothstep(ragged + 0.1, ragged - 0.15, np.abs(f["offset"]) / half) * 0.9)
        rec = {"line": line.round(2), "width": [round(float(w.min()), 2), round(float(w.max()), 2)],
               "depth": [round(float(d.min()), 3), round(float(d.max()), 3)]}  # fmt: skip
        self.truth.setdefault("ditches", []).append(rec)
        self.marks.append(("line", line, float(w.mean()), SURFACES[floor].colour))
        return rec

    def curb(self, path, *, gutter: float = 0.6, height: float = 0.15, top: float = 0.15, fall: float = 0.03,
             joints: float = 3.0, raise_: float = 0.0, back: float = 0.4, batter: float = 3.0, side: str = "left",
             smooth: float = 6.0, behind: str | None = None, reveal=(0.02, 0.02)) -> dict:  # fmt: skip
        """A North American cast concrete curb and gutter (vertical curb): the gutter pan `gutter` m wide,
        its road edge (the lip) along `path`, falling `fall` m to the flowline at the curb's face; the
        curb `height` m above the flowline (6 in), `top` m across, on the `side` of the path ("left" or
        "right" looking along it) away from the road. Cast in sections about `joints` m long (10 ft)
        with filled joints between. The lip follows the ground along the path, smoothed over `smooth`
        m, raised `raise_` m. The road side is graded to the lip; the ground behind stands `reveal` m
        (low, high) below the curb's top, changing along it (the curb's back face showing more in
        places, nearly flush in others), for `back` m, painted `behind` (if given), and meets the ground
        beyond over `batter` m per m of height; under the concrete the ground stands just beneath its
        faces (what lies on the pan lies on the ground there) and keeps no surface relief. Call after
        `ground`, `worked` and `history`. Its record (the site's truth "curbs": lip, flowline and back
        of curb as 3D lines, joints in m along) is returned: `gutter_wash` takes it."""
        self._need_ground()
        hf = self.hf
        path = geom2d.resample(np.asarray(path, float)[:, :2], 0.1)
        if side == "right":
            path = path[::-1]
        s = geom2d.arclength(path)
        # The lip's level: the road side's ground along it, smoothed.
        road_side = geom2d.offset(path, -0.8)
        z = hf.sample(road_side)
        k = max(1, int(smooth / 0.1 / 2))
        z = np.convolve(np.pad(z, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), "valid") + raise_
        lip = np.c_[path, z]
        g, h = gutter, height - fall  # h: the curb's top over the lip's
        width = g + top

        # How far below the top the ground behind stands, along the curb.
        n_s = fbm2(s, np.full_like(s, 1.7), scale=3.0, octaves=2, offset=self.seeds.int("curb reveal") % 1000)
        drop = reveal[0] + (reveal[1] - reveal[0]) * smoothstep(-0.45, 0.45, n_s)

        def profile(off, at):
            d = np.interp(at, s, drop)
            pan = -fall * np.clip(off / g, 0, 1) - 0.004
            # Inside the curb: the ground stays at the flowline for 6 cm behind its face (so the cell
            # that steps up to its top is hidden), then rises to 4 mm under its top (what lies on the
            # top sits on it), dropping clear of the rounded back edge.
            inside = np.interp(off, [g + 0.06, g + 0.1, width - 0.03], [-fall - 0.004, h - 0.004, h - 0.004])
            inside = np.where(off > width - 0.03, h - np.maximum(d, 0.012), inside)
            behind_ = h - d
            return np.where(off < 0, 0.0, np.where(off <= g, pan, np.where(off <= width, inside, behind_)))

        reach = width + back
        hf.z, f = ops.corridor(hf, lip, profile, reach=reach, mode="set", batter=batter, smooth=0, ends="square")
        off = f["offset"]
        under = (f["weight"] > 0.99) & (off >= -0.02) & (off <= width + 0.02)
        self.held = np.maximum(self.held if self.held is not None else hf.like(), under.astype(float))
        if behind:
            self.paint(behind, ((off > width) & (f["weight"] > 0)).astype(float))
        self.paint("concrete", under.astype(float))
        self.occ.keep_clear_path(geom2d.offset(path, width / 2), width / 2 + 0.05)
        n = geom2d.normals(path)
        flow = np.c_[path + n * g, z - fall]
        back_top = np.c_[path + n * width, z + h]
        self.edges += [flow[:, :2], back_top[:, :2]]
        rec = {"lip": lip.round(3), "flowline": flow.round(3), "back": back_top.round(3), "gutter": gutter,
               "height": height, "top": top, "fall": fall, "length": round(float(s[-1]), 2)}  # fmt: skip
        mesh_seed = self.seeds.int("curb", len(self.truth.get("curbs", []))) % 100_000
        from .assets import roadworks

        _, cuts = roadworks.curb_and_gutter(lip, gutter=gutter, height=height, top=top, fall=fall, joints=joints)
        rec["joints"] = cuts.round(3)
        self.truth.setdefault("curbs", []).append(rec)
        self.scatters.append(Scatter("curb", path, {"lip": lip, "gutter": gutter, "height": height, "top": top,
                                                     "fall": fall, "joints": joints, "seed": mesh_seed}))  # fmt: skip
        self.marks.append(("line", geom2d.offset(path, width / 2), width, SURFACES["concrete"].colour))
        return rec

    def gutter_wash(self, curb: dict, *, mounds: float = 0.35, mound_height: float = 0.06, scour: float = 0.12,
                    scoured: float = 0.3, grit: float = 400.0, band: float = 1.2, band_surface: str = "loose_fill",
                    heap_surface: str = "loose_fill", silt: float = 0.4, silt_depth: float = 0.006,
                    colours=None) -> dict:  # fmt: skip
        """Gravel washed off an unsealed road into a curb's gutter (`curb`: the record `curb` returns):
        heaped against the curb's face along `mounds` share of its length, up to `mound_height` m deep
        at the face and spilling out over the pan; a film of silt (`heap_surface`) up to `silt_depth` m
        thick in drifts over `silt` share of the pan and the curb's top; chips of stone over all the
        concrete, most near the flowline and on the silt (`grit` per m^2 at most); the road beside
        the lip scoured out along `scoured` share of it, up to `scour` m below the lip, so the pan's edge
        stands exposed; a band of washed stones (on `band_surface`) up to `band` m wide along the lip;
        the heaps are the road's soil washed down (`heap_surface`), stony. The heaps and
        scours (m along) are the site's truth ("gutter_wash"). Returns that record."""
        self._need_ground()
        hf = self.hf
        lip = np.asarray(curb["lip"], float)
        g = curb["gutter"]
        k = len(self.truth.get("gutter_wash", []))
        rng = self.rng("gutter wash", k)
        s_lip = geom2d.arclength(lip[:, :2])
        L = s_lip[-1]
        reach = g + 0.2 + band + 0.6
        _, f = ops.corridor(hf, lip, lambda o: np.zeros_like(o), reach=reach, mode="add", level=0.0, ends="square")
        off, s, on = f["offset"], f["along"], f["weight"] > 0
        lip_z = np.interp(s, s_lip, lip[:, 2])

        def stretches(share, name, size):
            """A 0..1 strength along the curb over `share` of its length in stretches `size` m long."""
            t = np.linspace(0, L, max(8, int(L / 0.1)))
            n = fbm2(t, np.full_like(t, 7.3 * k), scale=size, octaves=2, offset=self.seeds.int(name) % 1000)
            cut = np.quantile(n, 1 - share) if share > 0 else np.inf
            amt = smoothstep(cut, cut + 0.15, n)
            return t, amt

        # Heaps against the face: deepest at the flowline, running out over the pan, lumpy.
        t, heap = stretches(mounds, f"gutter heaps {k}", 2.5)
        hs = np.interp(s, t, heap) * mound_height * (0.6 + 0.4 * np.interp(s, t, rng.uniform(0.5, 1.0, len(t))))
        spread = 0.18 + 0.25 * (0.5 + 0.5 * self.noise(f"gutter spread {k}", 1.5))
        across = np.exp(-((np.clip(g - off, 0, None) / spread) ** 2))
        lumps = 1 + 0.35 * self.relief_field(f"gutter lumps {k}", "VORONOI", 0.12)
        # Broken up: drifts and gaps in the heap, not one smooth oval.
        breakup = smoothstep(-0.35, 0.35, self.noise(f"gutter breakup {k}", 0.35))
        mound = np.where(on & (off > 0) & (off < g + 0.1), hs * across * lumps * breakup, 0.0)
        hf.z = hf.z + mound
        # Scour beside the lip, reaching 6 cm under the pan's edge (hidden there) so its edge shows.
        t2, sc = stretches(scoured, f"gutter scour {k}", 2.0)
        depth = np.interp(s, t2, sc) * scour * (1 + 0.3 * self.noise(f"gutter scour depth {k}", 0.6))
        prof = np.interp(off, [-0.4, -0.06, 0.06, 0.07], [0.0, 1.0, 1.0, 0.0])
        cut = np.where(on & (off < 0.07), depth * prof, 0.0)
        hf.z = np.where(cut > 0, np.minimum(hf.z, lip_z - cut + 0.004 * (off < 0)), hf.z)
        # A film of silt the rain left over the concrete, in drifts: the ground raised through the pan
        # and the curb's top (where it stands just beneath them) by a few mm where it lies.
        top = curb["top"]
        drift = 0.7 * self.noise(f"gutter silt {k}", 0.5) + 0.3 * self.noise(f"gutter silt fine {k}", 0.1)
        cover = smoothstep(np.quantile(drift, 1 - silt), np.quantile(drift, 1 - silt) + 0.35, drift)
        on_pan = on & (off > 0.07) & (off < g - 0.005)
        on_top = on & (off > g + 0.1) & (off < g + top - 0.03)
        film = np.where(on_pan, (0.004 + silt_depth) * cover, 0.0)
        film = film + np.where(on_top, (0.004 + 0.6 * silt_depth) * cover * smoothstep(-0.2, 0.3, drift), 0.0)
        hf.z = hf.z + film
        # Washed gravel along the lip, ragged; the heaps and the silt the road's soil.
        ragged = band * (0.5 + 0.5 * self.noise(f"gutter band {k}", 2.0))
        lip_band = on * (off < 0) * smoothstep(ragged + 0.1, ragged - 0.2, -off)
        self.paint(band_surface, lip_band * 0.7)
        self.paint(heap_surface, np.maximum(smoothstep(0.0, 0.018, mound), smoothstep(0.004, 0.008, film)) * 0.9)
        # Grit over the concrete: chips everywhere, thicker towards the flowline, on the silt and the
        # heaps; some on the curb's top; coarser stones heaped and along the lip.
        near_face = smoothstep(g - 0.35, g - 0.02, off)
        patchy = smoothstep(-0.3, 0.6, self.noise(f"gutter grit {k}", 1.2))
        chips = np.clip(0.25 + 0.6 * near_face * patchy + 0.5 * cover + 25 * mound, 0, 1)
        weight = np.where(on_pan, chips, 0.0) + np.where(on_top, 0.15 + 0.5 * cover * patchy, 0.0)
        cols = colours or ((0.55, 0.53, 0.5), (0.46, 0.43, 0.4), (0.62, 0.58, 0.52), (0.38, 0.35, 0.32))
        self.gravel(density=grit, weight=weight, size=0.005, colours=cols)
        self.gravel(density=grit / 3, weight=weight, size=0.009, colours=cols)
        self.gravel(density=grit * 2, weight=np.where(on_pan, smoothstep(0.001, 0.015, mound), 0.0), size=0.011,
                    colours=cols)  # fmt: skip
        self.gravel(density=grit, weight=lip_band * (off < -0.02), size=0.012, colours=cols)
        rec = {"heaps": _stretches(t, heap, 0.3), "scours": _stretches(t2, sc, 0.3),
               "mound_height": mound_height, "scour": scour}  # fmt: skip
        self.truth.setdefault("gutter_wash", []).append(rec)
        return rec

    def forest(self, area, *, trees=("conifer", "broadleaf"), density: float = 0.02, height=(12.0, 24.0),
               floor: str = "forest_floor", litter: str = "leaves", edge: float = 4.0, understory: float = 0.004,
               logs: float = 0.006) -> dict:  # fmt: skip
        """A stand of trees over `area` ((x0, y0), (x1, y1)): `density` trees per m² of the kinds `trees`
        (habits or names), `height` m tall; the ground under them `floor`, feathered in over `edge` m
        at its sides, with patches of `litter`; shrubs under them (`understory` per m²) and fallen logs
        (`logs` per m²: bark-covered, lying along the slope, half sunk). Layer it with anything (a track
        through it, survey marks under it). Its record is the site's truth ("forests"). Returns it."""
        self._need_ground()
        hf = self.hf
        (x0, y0), (x1, y1) = np.asarray(area[0], float), np.asarray(area[1], float)
        inside = np.minimum.reduce([hf.X - x0, x1 - hf.X, hf.Y - y0, y1 - hf.Y])
        under = smoothstep(0.0, max(edge, 1e-3), inside)
        self.paint(floor, under)
        k = len(self.truth.get("forests", []))
        patches = self.noise(f"forest litter {k}", 3.0, octaves=3)
        self.paint(litter, under * smoothstep(np.quantile(patches, 0.6), np.quantile(patches, 0.75), patches) * 0.8)
        m2 = float((x1 - x0) * (y1 - y0))
        kinds = [trees] if isinstance(trees, str) else list(trees)
        stood = []
        for kind in kinds:
            stood += self.trees(
                kind, max(1, round(density * m2 / len(kinds))), area=((x0, y0), (x1, y1)), height=height
            )
        shrubs = (
            self.trees("shrub", round(understory * m2), area=((x0, y0), (x1, y1)), height=(0.6, 2.2))
            if understory
            else []
        )
        rng = self.rng("forest logs", k)
        lying = []
        for _ in range(round(logs * m2) * 20):
            if len(lying) >= round(logs * m2):
                break
            x, y = rng.uniform((x0, y0), (x1, y1))
            if self.occ.free(x, y, 0.8):
                self.occ.add(x, y, 0.8)
                lying.append((x, y, rng.uniform(0, 2 * np.pi), rng.uniform(2.0, 6.0), rng.uniform(0.08, 0.25)))
        if lying:
            L = np.array(lying)
            self.scatters.append(Scatter("logs", L[:, :2], {"yaw": L[:, 2], "length": L[:, 3], "radius": L[:, 4]}))
        rec = {"area": [[x0, y0], [x1, y1]], "trees": len(stood), "shrubs": len(shrubs), "logs": len(lying),
               "floor": floor}  # fmt: skip
        self.truth.setdefault("forests", []).append(rec)
        return rec

    def trench(self, path, *, width: float = 0.6, depth: float = 1.2, batter: float = 0.15, spoil: str = "right",
               gap: float = 0.8, bulk: float = 1.25, plates=(), barriers: bool = True, pipe: float | None = None,
               weeks: float = 1.0, spoil_surface: str = "loose_fill") -> dict:  # fmt: skip
        """A service trench dug along `path`: `width` m at its floor, `depth` m under the ground along
        it, walls `batter` m out per m up, their lips slumped the more the older it is (`weeks`); its
        spoil heaped in a windrow `gap` m off its `spoil` side ("left", "right"), the dug volume bulked
        by `bulk`, lumpy; steel road plates across it at `plates` (metres along it); water-filled
        barriers along its open side; a pipe of radius `pipe` m on its floor. The trench's floor, spoil
        volume and what lies over it are the site's truth ("trenches"). Returns that record."""
        self._need_ground()
        hf = self.hf
        path = geom2d.resample(np.asarray(path, float)[:, :2], 0.5)
        top = width / 2 + depth * batter
        hf.z, f = ops.corridor(hf, path, ops.trapezoid(width / 2, depth, batter), reach=top, mode="cut", ends="square")
        dug = f["weight"] > 0
        # Lips: soil steeper than it stands slides in, more of it the longer it has stood.
        near = np.abs(f["offset"]) < top + 0.6
        talus = 75.0 - min(weeks, 12.0) * 2.5
        hf.z = np.where(
            near & ~dug, ops.thermal_erode(hf.z, hf.cell, talus_deg=talus, rate=0.3, iters=8, mask=near), hf.z
        )
        self.paint("dirt", f["weight"])
        # The spoil: the dug section, bulked, as a windrow (flat-topped, at the angle loose soil stands).
        area = (width + top) * depth * bulk
        half_top, run = 0.25, 1.4  # m, and m across per m down its sides
        h = (-2 * half_top + math.sqrt(4 * half_top**2 + 4 * run * area)) / (2 * run)
        base = half_top + h * run
        side = -1.0 if spoil == "right" else 1.0
        heap = geom2d.offset(path, side * (top + gap + base))
        self.hf.z, g = ops.corridor(hf, heap, ops.bund(h, half_top, run), reach=base, mode="add", level=0.0,
                                    ends="taper", taper=1.0)  # fmt: skip
        lumpy = self.relief_field(f"trench spoil {len(self.truth.get('trenches', []))}", "VORONOI", 0.35)
        hf.z = hf.z + g["weight"] * min(0.12, 0.15 * h) * lumpy  # clods of dug soil, not spikes
        self.paint(spoil_surface, g["weight"])
        self.occ.keep_clear_path(path, top + 0.3)
        self.occ.keep_clear_path(heap, base)
        s = geom2d.arclength(path)
        # What lies over it and in it.
        plated = []
        for at in plates:
            k = int(np.clip(np.searchsorted(s, at), 1, len(path) - 1))
            d = path[k] - path[k - 1]
            plated.append((path[k - 1] + d * ((at - s[k - 1]) / max(np.linalg.norm(d), 1e-9)), math.atan2(d[1], d[0])))
        lined = []
        if barriers:
            line = geom2d.offset(path, -side * (top + 0.7))
            for at in np.arange(1.0, s[-1] - 1.0, 2.0):
                k = int(np.clip(np.searchsorted(s, at), 1, len(line) - 1))
                d = line[k] - line[k - 1]
                lined.append((line[k - 1] + d * 0.5, math.atan2(d[1], d[0])))
        rec = {"path": path.round(3).tolist(), "width": width, "depth": depth, "weeks_ago": weeks,
               "spoil": {"side": spoil, "height": round(h, 3), "volume_m3": round(area * float(s[-1]), 2)},
               "plates": [list(map(float, np.round(p, 3))) for p, _ in plated], "pipe_radius": pipe}  # fmt: skip
        self.truth.setdefault("trenches", []).append(rec)
        self.scatters.append(Scatter("trench", path, {"plates": plated, "barriers": lined, "pipe": pipe,
                                                       "depth": depth, "index": len(self.truth["trenches"]) - 1}))  # fmt: skip
        self.marks.append(("line", path, top * 2, (0.25, 0.18, 0.12)))
        return rec

    # --------------------------------------------------------------------------- spots

    def stockpile(self, at, *, height: float = 2.5, length: float = 0.0, width: float = 0.0, heading: float = 0.0,
                  angle: float = 34.0, ramps=None, surface: str = "gravel", top: float = 0.6, lumps: float = 0.08,
                  toe_stones: int | None = None, stone_size=(0.08, 0.3), stone_look: str = "Rock", apron: float = 0.12,
                  clods: float = 0.0, crown: float = 0.0, lip: float = 0.0, lip_width: float = 1.4) -> dict:  # fmt: skip
        """A stockpile `height` m tall with sides at its material's angle of repose `angle` degrees:
        a cone; with `length`, a windrow that long along `heading` radians; with `width` too, a flat-topped
        heap rectangular from above. `ramps` (degrees: one for both ends or (start, end); None for none)
        makes its ends ramps a machine drives up. Its top is lumpy (`lumps` m), its toe ragged, with
        `toe_stones` rolled down to it (default by its perimeter) and `clods` per m^2 lying on it, of
        `stone_look` (Rock, DirtRock); its toe runs out into the ground in an apron (`apron`, a share of
        the height), not a crease. `crown` m rounds its top up over its middle (heaped, not cut flat).
        `lip` m raises a smooth rim `lip_width` m wide along the top's long edges (a blade's spill pushed
        to the edge), the ramp ends left open. Records its volume and footprint."""
        self._need_ground()
        args = {k: v for k, v in locals().items() if k != "self"}
        c = np.asarray(at, float)[:2]
        r = ramps if isinstance(ramps, tuple | list) else (ramps, ramps)
        least = min([angle] + [x for x in r if x is not None])  # the gentlest slope: the furthest reach
        reach = math.hypot(max(length / 2, top / 2), max(width / 2, top / 2)) + height / math.tan(math.radians(least))
        # Past its footprint it is soon well under any ground: its ragged toe and apron, and margin.
        m = reach + 0.6 + 2 * apron * height + 4.0
        with self._local(c - m, c + m):
            return self._stockpile(**args)

    def _stockpile(self, at, *, height, length, width, heading, angle, ramps, surface, top, lumps, toe_stones,
                   stone_size, stone_look, apron, clods, crown, lip, lip_width) -> dict:  # fmt: skip
        hf = self.hf
        c = np.asarray(at, float)[:2]
        u = np.array([math.cos(heading), math.sin(heading)])
        v = np.array([-u[1], u[0]])
        rng = self.rng("stockpile", len(self.truth.get("stockpiles", [])))
        rel = hf.P - c
        du = np.abs(rel @ u).reshape(hf.shape)
        dv = np.abs(rel @ v).reshape(hf.shape)
        half_l, half_w = max(length / 2, top / 2), max(width / 2, top / 2)
        side = math.tan(math.radians(angle))
        if ramps is None:
            ends = (side, side)
        else:
            r = ramps if isinstance(ramps, tuple | list) else (ramps, ramps)
            ends = tuple(math.tan(math.radians(x)) for x in r)
        end = np.where((rel @ u).reshape(hf.shape) < 0, ends[0], ends[1])
        ragged = 0.25 * fbm2(hf.X, hf.Y, scale=1.2, offset=rng.uniform(0, 100))  # the toe wanders
        out_u = np.maximum(du - half_l, 0) * end
        out_v = np.maximum(dv - half_w + ragged, 0) * side
        drop = np.hypot(out_u, out_v)  # rounded where sides meet ends
        if not length and not width:  # a cone: by distance from the middle
            drop = np.maximum(np.hypot(*(rel.T)).reshape(hf.shape) - half_l + ragged, 0) * side
        base = float(np.percentile(hf.sample(c[None] + rng.normal(0, 0.5, (16, 2))), 30))
        rise = height - drop
        pile = (
            base + smin(rise, height, 0.25 * height) + lumps * fbm2(hf.X, hf.Y, scale=0.7, offset=rng.uniform(0, 100))
        )
        if crown:  # heaped over the middle: highest along the axis, easing down to the shoulders and ramps
            across = np.clip(dv / (half_w + 0.5 * height / side), 0, 1)
            along = np.clip((du - half_l) / (0.5 * height / min(ends)), 0, 1)
            pile = pile + crown * (1 - across**2) * (1 - smoothstep(0, 1, along)) * smoothstep(0.3, 0.9, rise / height)
        if lip and length and width:  # a rim along each long edge of the top, easing out towards the ramps
            edge = np.clip(1 - np.abs(dv - (half_w - lip_width / 2)) / (lip_width / 2), 0, 1)
            ends_off = smoothstep(half_l, half_l - 1.5, du)
            wobble = 1 + 0.2 * fbm2(hf.X, hf.Y, scale=2.0, offset=rng.uniform(0, 100))
            pile = pile + lip * smoothstep(0, 1, edge) * ends_off * wobble * smoothstep(0.5, 0.95, rise / height)
        # The toe: not a crease where the slope meets the ground, but an apron of material that ran out
        # (a smooth maximum of the two, rounding over about `apron` m of height), wandering in width.
        k = apron * height * (1 + 0.5 * fbm2(hf.X, hf.Y, scale=3.0, offset=rng.uniform(0, 100)))
        h_ = np.clip(0.5 + 0.5 * (pile - hf.z) / np.maximum(k, 1e-6), 0, 1)
        new = hf.z + (pile - hf.z) * h_ + k * h_ * (1 - h_)
        added = new - hf.z
        hf.z = new
        self.paint(surface, smoothstep(0.0, 0.05, added))
        volume = float(added.sum() * hf.cell**2)
        reach_u = half_l + height / min(ends)
        reach_v = half_w + height / side
        foot = np.array([c + su * u * reach_u + sv * v * reach_v for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        self.occ.keep_out(foot)
        toe_band = np.flatnonzero(((added > 0.005) & (added < 0.1 * height)).ravel())  # the slope's foot
        n_toe = int(4.0 * 2 * (reach_u + reach_v)) if toe_stones is None else toe_stones  # ~4 a metre round
        if n_toe and len(toe_band):
            # Stones that rolled down: most came to rest at the toe or rolled on out over the ground (the
            # bigger, the further), some stopped on the slope; not a line along the seam.
            n = min(n_toe, len(toe_band))
            size = np.exp(rng.uniform(np.log(stone_size[0]), np.log(stone_size[1]), n))
            slope_band = np.flatnonzero(((added > 0.1 * height) & (added < 0.7 * height)).ravel())
            on_slope = rng.random(n) < 0.25
            pick = np.where(on_slope & (len(slope_band) > 0), rng.choice(slope_band if len(slope_band) else toe_band, n),
                            rng.choice(toe_band, n))  # fmt: skip
            P = hf.P[pick] + rng.normal(0, 0.15, (n, 2))
            out = (P - c) / np.maximum(np.linalg.norm(P - c, axis=1, keepdims=True), 1e-6)
            roll = np.where(on_slope, 0.0, rng.exponential(0.25 + 2.5 * size, n))
            P = P + out * roll[:, None]
            size = np.where(on_slope, size * 0.6, size)  # the big ones do not stop halfway
            self.scatters.append(
                Scatter("rocks", P, {"size": size, "sink": 0.35, "piece": "Cobble", "look": stone_look})
            )
            self._piece("Cobble", "rock", size=1.0, count=4)
        if clods > 0:
            on = np.flatnonzero((added > 0.2 * height).ravel())
            k = int(clods * len(on) * hf.cell**2)
            if k:
                pick = rng.choice(on, k, replace=False)
                P = hf.P[pick] + rng.uniform(-hf.cell / 2, hf.cell / 2, (k, 2))
                self.scatters.append(Scatter("rocks", P, {"size": np.exp(rng.uniform(np.log(0.025), np.log(0.13), k)), "sink": 0.45, "piece": "Cobble",
                                                          "look": stone_look}))  # fmt: skip
                self._piece("Cobble", "rock", size=1.0, count=4)
        rec = {"centre": c.round(2), "height": height + crown, "length": length, "width": width, "heading": heading,
               "lip": lip, "lip_width": lip_width if lip else 0.0,
               "angle_deg": angle, "ramps_deg": ramps, "surface": surface, "volume_m3": round(volume, 2),
               "footprint": foot.round(2)}  # fmt: skip
        self.truth.setdefault("stockpiles", []).append(rec)
        self.marks.append(("area", foot, None, SURFACES[surface].colour))
        return rec

    def drive(self, path, *, vehicle: str = "dozer", strength: float = 1.0, fade=(0.6, 0.6),
              groove_surface: str | None = None, surface: str | None = None, clear: bool = True,
              level: float = 0.0, level_scale: float = 1.5) -> dict:  # fmt: skip
        """Where a vehicle has driven along `path` (envirogen.field.tracks.VEHICLES: dozer, excavator,
        loader, truck, ute, roller): its tracks or tyres pressed into whatever is there, up ramps and
        over piles too, their tread printed (grouser bars, chevron lugs, blocks), soil squeezed up
        beside them. `strength` scales it (older passes fainter); `fade` (start, end) m over which it
        comes and goes; `groove_surface` paints the tread's grooves (darker, disturbed soil shows the
        pattern) and `surface` the whole footprint; with `clear`, stones in its way are gone (crushed
        in or pushed aside). `level` (0..1): loose ground it drove over (ridges, heaps) pressed down
        under its whole width by that share of how far it stood above the ground's level about it
        (its mean over `level_scale` m), before its tracks print: a lane lower than the ridges beside it."""
        from .field import tracks

        self._need_ground()
        v = tracks.VEHICLES[vehicle] if isinstance(vehicle, str) else vehicle
        path = geom2d.smooth_path(np.asarray(path, float)[:, :2], 1.0, 0.25)
        # Its reach: its strips and berms, and the ground's level about it (blurred over level_scale).
        m = max(abs(o) for o in v.strips) + v.width / 2 + 0.5 + 1.5 * level_scale + 1.0
        with self._local(path.min(0) - m, path.max(0) + m):
            if level > 0:
                self._level_under(path, v, level * min(1.0, strength), level_scale)
            before = self.hf.z
            z, f = tracks.drive(self.hf, path, v, strength=strength, fade=fade)
            # Passes over the same ground compact it, they do not dig: however many share a lane, the
            # ground sinks at most `rut_limit` m below where it was before any traffic (berms aside).
            if self._dent is None or self._dent.shape != z.shape:
                self._dent = np.zeros_like(z)
            dent = self._dent + (before - z)
            z = z + np.maximum(dent - self.rut_limit, 0.0)
            self._dent = np.minimum(dent, self.rut_limit)
            self.hf.z = z
            if surface:
                self.paint(surface, f["footprint"])
            if groove_surface:
                self.paint(groove_surface, f["grooves"] * min(1.0, 0.8 * strength + 0.2))
        if clear:
            for line in f["lines"]:
                self._clear_stones(line, v.width / 2 + 0.08)
        lines = [line.round(2) for line in f["lines"]]
        self.truth.setdefault("tracks_driven", []).append(
            {"vehicle": v.name, "path": path.round(2), "strength": strength}
        )
        span = (max(v.strips) - min(v.strips)) + v.width
        self.marks.append(("line", path, span, (0.3, 0.25, 0.2)))
        return {"lines": lines, "vehicle": v.name}

    def _level_under(self, path: np.ndarray, v, share: float, scale: float) -> None:
        """Ground standing above its local level (its mean over `scale` m) pressed down by `share` under a
        vehicle's whole width along `path` (edges eased over 0.3 m): what tracks and belly do to loose ridges."""
        hf = self.hf
        half = ((max(v.strips) - min(v.strips)) + v.width) / 2
        d = self.distance_to([path])
        under = smoothstep(half + 0.3, half - 0.1, d)
        if not under.any():
            return
        r = max(1, int(round(scale / hf.cell / 2)))
        ground = box_blur(hf.z, r, passes=3)
        hf.z = hf.z - share * under * np.maximum(hf.z - ground, 0.0)

    def ridges(self, pile: dict, *, height=(0.3, 0.4), spacing: float = 1.5, width: float = 1.0,
               turn: float = math.pi / 2, wander: float = 0.25, gaps: float = 0.12, margin: float = 0.6,
               surface: str = "loose_fill") -> int:  # fmt: skip
        """Rows of loose material on the flat top of a stockpile (the record `stockpile` returned, with length
        and width): loads tipped in lines and part spread, a blade's spill. Each `height` m (it varies along
        a row, load by load), `width` m across its foot, `spacing` m apart, `turn` radians to the pile's axis
        (pi/2: across it), wandering `wander` m, broken in a few places (`gaps`, a share); easing out
        `margin` m in from the shoulders (inside the pile's edge rims, if it has a `lip`) and the ramps. Machines driving over them afterwards with
        `drive(..., level=...)` leave lower lanes through them. Returns how many rows."""
        self._need_ground()
        hf = self.hf
        rng = self.rng("ridges", len(self.truth.get("ridges", [])))
        c = np.asarray(pile["centre"], float)
        h = float(pile["heading"])
        u = np.array([math.cos(h), math.sin(h)])
        w_ = np.array([-u[1], u[0]])
        L, W = float(pile["length"]), float(pile["width"])
        rel = hf.P - c
        du, dv = rel @ u, rel @ w_
        rim = float(pile.get("lip_width") or 0.0)  # rows run between the pile's edge rims, not over them
        side_in = W / 2 - rim * 0.8
        top = smoothstep(L / 2, L / 2 - margin, np.abs(du)) * smoothstep(side_in, side_in - margin, np.abs(dv))
        top = top.reshape(hf.shape)
        if not top.any():
            return 0
        # Along each row: s; across the rows: t (rows at t = k * spacing).
        dirn = u * math.cos(turn) + w_ * math.sin(turn)
        norm = np.array([-dirn[1], dirn[0]])
        s = (rel @ dirn).reshape(hf.shape)
        t = (rel @ norm).reshape(hf.shape) + wander * fbm2(hf.X, hf.Y, scale=3.0, offset=rng.uniform(0, 100))
        k = np.round(t / spacing)
        d = np.abs(t - k * spacing)  # to the nearest row's line
        off = rng.uniform(0, 1000)
        # Each row's height load by load (about 2.5 m a load), its crest lumpy, a few gaps.
        load = fbm2(s + 37.0 * k, k * 11.0 + 0.0 * s, scale=2.5, offset=off)
        tall = height[0] + (height[1] - height[0]) * np.clip(0.5 + load, 0, 1)
        gap = smoothstep(
            -0.55 + 1.1 * gaps, -0.45 + 1.1 * gaps, fbm2(s + 13.0 * k, k * 5.0, scale=1.8, offset=off + 50)
        )
        crest = 1 + 0.15 * fbm2(hf.X, hf.Y, scale=0.35, offset=off + 90)
        profile = smoothstep(width / 2, 0.0, d)  # rounded: steep at the foot, round on top
        add = top * gap * tall * crest * profile
        hf.z = hf.z + add
        self.paint(surface, smoothstep(0.02, 0.08, add))
        rows = int(np.unique(k[top > 0.5]).size)
        self.truth.setdefault("ridges", []).append(
            {"pile": c.round(2).tolist(), "rows": rows, "height": list(height), "spacing": spacing, "turn": turn}
        )
        return rows

    def dozer_tracks(self, path, **kw) -> dict:
        """drive(path, vehicle="dozer", ...)."""
        return self.drive(path, vehicle="dozer", **kw)

    def dozer_work(self, pile: dict, *, passes: int = 6, side_passes: int = 4, vehicle: str = "dozer",
                   strength=(0.5, 1.0), **kw) -> int:  # fmt: skip
        """A dozer working a stockpile (the record `stockpile` returned, with length, width and ramps):
        `passes` runs up a ramp and along the top, some on down the far ramp and off, some backing out
        the way they came, each wandering to one side of the last so the top is churned; and
        `side_passes` pushing up a side and backing down. `kw` goes to `drive`. Returns how many."""
        rng = self.rng("dozer work", len(self.truth.get("tracks_driven", [])))
        c = np.asarray(pile["centre"], float)
        h = float(pile["heading"])
        u = np.array([math.cos(h), math.sin(h)])
        v = np.array([-u[1], u[0]])
        H, L, W = float(pile["height"]), float(pile["length"]), float(pile["width"])
        side = math.tan(math.radians(pile["angle_deg"]))
        r = pile["ramps_deg"]
        r = (r, r) if r is not None and not isinstance(r, list | tuple) else (r or (pile["angle_deg"],) * 2)
        runs = [H / math.tan(math.radians(x)) for x in r]
        span = W / 2
        done = 0
        for _ in range(passes):
            o0, o1 = rng.uniform(-span, span, 2) * 0.8
            start = c - u * (L / 2 + runs[0] + rng.uniform(4, 10)) + v * o0 * 1.5
            on = [c - u * (L / 2 + runs[0] * 0.5) + v * o0, c - u * L * rng.uniform(0.0, 0.3) + v * (o0 + o1) / 2]
            if rng.random() < 0.6:  # over the top and down the far ramp, off onto the yard
                end = [
                    c + u * (L / 2 + runs[1] * 0.5) + v * o1,
                    c + u * (L / 2 + runs[1] + rng.uniform(4, 10)) + v * o1 * 1.5,
                ]
                path = np.array([start, *on, *end])
                if rng.random() < 0.5:
                    path = path[::-1]
                self.drive(path, vehicle=vehicle, strength=rng.uniform(*strength), **kw)
            else:  # up, push, and back down the way it came, a little to one side
                stop = c + u * L * rng.uniform(-0.3, 0.4) + v * o1
                path = np.array([start, *on, stop])
                self.drive(path, vehicle=vehicle, strength=rng.uniform(*strength), fade=(0.6, 1.5), **kw)
                back = path[::-1] + v * rng.normal(0, 0.4)
                self.drive(back, vehicle=vehicle, strength=rng.uniform(*strength), fade=(1.5, 0.6), **kw)
            done += 1
        for _ in range(side_passes):
            sgn = rng.choice([-1, 1])
            along = rng.uniform(-L / 2, L / 2)
            skew = rng.normal(0, 0.35)
            foot = c + u * along + v * sgn * (W / 2 + H / side)
            into = -v * sgn * math.cos(skew) + u * math.sin(skew)
            start = foot - into * rng.uniform(5, 9)
            stop = foot + into * rng.uniform(1.5, H / side + 0.5)
            path = np.array([start, foot - into * 1.5, stop])
            self.drive(path, vehicle=vehicle, strength=rng.uniform(*strength), fade=(0.6, 1.2), **kw)
            self.drive(path[::-1] + u * rng.normal(0, 0.4), vehicle=vehicle, strength=rng.uniform(*strength) * 0.8,
                       fade=(1.2, 0.6), **kw)  # fmt: skip
            done += 1
        return done

    def stones(self, density: float, *, size=(0.04, 0.18), on=None, look: str = "DirtRock", sink: float = 0.4) -> int:
        """Loose stones and clods lying about, `density` per m^2 (on `on` surfaces, default everywhere),
        `size` m across (most small: sizes spread evenly in log), Blender cobbles of `look`; instanced.
        Lay them before traffic: the tracks clear them."""
        hf = self.hf
        rng = self.rng("stones", len(self.scatters))
        if on:
            w = sum((self.layers.get(n, hf.like()) for n in on), hf.like())
            P = by_density(rng, hf.lo, hf.hi, lambda P: density * np.clip(hf.at(w, P), 0, 1), peak=density)
        else:
            P = by_density(rng, hf.lo, hf.hi, density)
        P = P[self.occ.free_many(P, 0.1, gap=0.0)]
        if len(P):
            size_ = np.exp(rng.uniform(np.log(size[0]), np.log(size[1]), len(P)))
            self.scatters.append(Scatter("rocks", P, {"size": size_, "sink": sink, "piece": "Cobble", "look": look}))
            self._piece("Cobble", "rock", size=1.0, count=4)
        return len(P)

    def _clear_stones(self, line: np.ndarray, half: float) -> None:
        """Drop scattered stones within `half` of a line (a track went over them)."""
        for sc in self.scatters:
            if sc.kind == "rocks" and len(sc.xy):
                d, _ = geom2d.polyline_dist_near(sc.xy, line, half + 0.5)
                keep = d > half
                sc.xy = sc.xy[keep]
                for key in ("size",):
                    if key in sc.data:
                        sc.data[key] = np.asarray(sc.data[key])[keep]

    def traffic(self, trips: int, *, to, vehicles=None, lanes: int = 3, spread: float = 0.8, turn: float = 9.0,
                strength=(0.2, 0.7), clearance: float = 2.5, **kw) -> int:  # fmt: skip
        """Where vehicles have been coming and going: `trips` passes, each entering over the site's edge
        along one of a few `lanes` (a haul route vehicles share, give or take `spread` m), driving to
        one of the work spots `to` ([n, 2]: a ramp's foot, an excavator) and leaving by a lane, turning
        in a wide arc (about `turn` m) or backing out the way it came. `vehicles` {name: weight} mixes
        what drove (default all dozer). Older trips fainter (`strength`). Every track runs on off the
        site, so none stops in the open; trips that would cross a kept-out area (a stockpile, a pad) are
        tried another way or dropped; routes keep `clearance` m off them, as drivers do. `kw` goes to
        `drive`. Returns how many were laid."""
        from .field import tracks

        self._need_ground()
        rng = self.rng("traffic", len(self.truth.get("tracks_driven", [])))
        mix = vehicles or {"dozer": 1.0}
        names, weights = list(mix), np.array(list(mix.values()), float)
        spots = np.atleast_2d(np.asarray(to, float))[:, :2]
        lo, hi = self.lo, self.hi
        centre = (lo + hi) / 2

        def edge_point():
            side = int(rng.integers(4))
            t = rng.uniform(0.15, 0.85)
            x = lo[0] + t * (hi[0] - lo[0])
            y = lo[1] + t * (hi[1] - lo[1])
            p = np.array([(x, lo[1]), (hi[0], y), (x, hi[1]), (lo[0], y)][side])
            out = (p - centre) / np.linalg.norm(p - centre)
            return p + out * 4.0  # start beyond the edge: no track ends in view

        routes = [edge_point() for _ in range(lanes)]
        # Vehicles drive round what is in their way: routes found on a 1 m grid of where the widest of
        # them fits (A*), then smoothed into the arcs a machine drives.
        widest = max((max(tracks.VEHICLES[n].strips) - min(tracks.VEHICLES[n].strips)) + tracks.VEHICLES[n].width
                     for n in names)  # fmt: skip
        from .scatter.walk import WalkGrid

        wg = WalkGrid(lo - 6, hi + 6, cell=1.0)
        wg.block_mask(lambda P: ~self.occ.free_many(P, widest / 2 + clearance, gap=0.0))
        for spot in spots:  # a vehicle drives right up to where it works: open ground round each spot
            wg.clear_capsule(spot, spot, widest / 2 + clearance + 1.0)
        laid = 0
        for _ in range(trips * 6):
            if laid >= trips:
                break
            vname = names[int(rng.choice(len(names), p=weights / weights.sum()))]
            spot = spots[int(rng.integers(len(spots)))] + rng.normal(0, 0.6, 2)
            a = routes[int(rng.integers(lanes))] + rng.normal(0, spread, 2)
            b = routes[int(rng.integers(lanes))] + rng.normal(0, spread, 2)
            there = wg.route(a, spot, body=0.0, simplify=1.5)
            back = wg.route(spot, b, body=0.0, simplify=1.5)
            if there is None or back is None:
                continue
            come = there[-1] - there[-2] if len(there) > 1 else spot - a
            leave = back[1] - back[0] if len(back) > 1 else b - spot
            pts = list(there[:-1]) + [spot]
            if float(come @ leave) < -0.3 * np.linalg.norm(come) * np.linalg.norm(leave):  # turning back: a wide U
                c_dir = come / max(np.linalg.norm(come), 1e-6)
                side = np.array([-c_dir[1], c_dir[0]]) * rng.choice([-1, 1])
                arc = spot + side * turn * rng.uniform(0.5, 0.9) - c_dir * turn * 0.2
                if self.occ.free(*arc, widest / 2, 0.0):
                    pts.append(arc)
            pts += list(back[1:])
            path = geom2d.smooth_path(np.array(pts), turn / 3, 0.5)
            self.drive(path, vehicle=vname, strength=rng.uniform(*strength), **kw)
            laid += 1
        return laid

    def model(self, file, at, *, yaw: float = 0.0, length: float | None = None, scale: float = 1.0,
              level: bool = True, bury: float = 0.0, bury_surface: str = "loose_fill") -> None:  # fmt: skip
        """A model file (a machine, a site cabin) standing at `at`, turned `yaw` radians: at its own size
        in metres, times `scale`, or fitted to `length` m long. Upright (`level`) or tilted to the ground.
        `bury` m: half-buried, abandoned: soil heaped and drifted against it that high (raggedly,
        `bury_surface`), and it sunk into it a little deeper (wheels and sills in the dirt)."""
        from .usd.refs import bounds, units_of

        self._need_ground()
        lo, hi = bounds(file)
        s_m = units_of(str(file)) * scale if length is None else length / max((hi - lo)[:2].max(), 1e-6)
        r = float(np.hypot(*(hi - lo)[:2]) / 2 * s_m)
        xy = np.asarray(at, float)[:2]
        sink = 0.0
        if bury > 0:
            hf = self.hf
            c, s_ = math.cos(yaw), math.sin(yaw)
            rel = hf.P - xy  # into the model's own frame: its footprint is an axis-aligned box there
            loc = np.c_[rel @ [c, s_], rel @ [-s_, c]].reshape(*hf.shape, 2)
            half = (hi - lo)[:2] / 2 * s_m
            mid = (lo + hi)[:2] / 2 * s_m
            q = np.abs(loc - mid) - half
            d = np.hypot(np.maximum(q[..., 0], 0), np.maximum(q[..., 1], 0)) + np.minimum(q.max(-1), 0)
            k = len(self.truth.get("buried", []))
            reach = (0.6 + 2.5 * bury) * (1 + 0.45 * self.noise(f"bury reach {k}", 1.6))  # drifted, ragged
            heap = bury * (1 + 0.25 * self.noise(f"bury height {k}", 0.9)) * smoothstep(reach, 0.0, d)
            heap += 0.04 * bury * self.noise(f"bury lumps {k}", 0.25) * (heap > 0.01)
            hf.z = hf.z + np.maximum(heap, 0)
            self.paint(bury_surface, smoothstep(0.02, 0.12 * bury + 0.02, heap) * 0.9)
            sink = bury + 0.08  # it stands on the heap's top under it: down through that, and a little more
            self.truth.setdefault("buried", []).append(
                {"file": Path(file).name, "at": xy.round(2).tolist(), "depth": bury}
            )
        self.occ.add(*xy, r * 0.8)
        self.scatters.append(Scatter("models", xy[None], {"file": str(file), "yaw": yaw, "length": length, "scale": scale,
                                                          "level": level, "sink": sink}))  # fmt: skip
        self.marks.append(("disc", xy, r, (0.9, 0.5, 0.1)))

    def pad(
        self, polygon, *, surface: str = "concrete", raise_: float = 0.1, blend: float = 1.5, edge: str | None = None
    ) -> dict:
        """A level pad (yard, slab, hardstand) over a polygon, raised `raise_` m over its ground's mean."""
        self._need_ground()
        poly = np.asarray(polygon, float)
        inside = geom2d.inside_polygon(self.hf.P, poly).reshape(self.hf.shape)
        level = float(self.hf.z[inside].mean()) + raise_ if inside.any() else None
        self.hf.z, w = ops.pad(self.hf, poly, level=level, blend=blend)
        self.paint(surface, inside.astype(float))
        if edge:
            closed = np.vstack([poly, poly[:1]])
            self.sweeps.append(
                Sweep(
                    f"PadEdge{len(self.sweeps)}",
                    closed,
                    [(-0.05, -0.1), (-0.05, 0.05), (0.05, 0.05), (0.05, -0.1)],
                    edge,
                )
            )
            self.edges.append(closed)
        self.occ.keep_out(poly, margin=0.2)
        rec = {"polygon": poly.round(2), "level": round(level, 3) if level is not None else None, "surface": surface}
        self.truth.setdefault("pads", []).append(rec)
        self.marks.append(("area", poly, None, SURFACES[surface].colour))
        return rec

    # --------------------------------------------------------------------------- cover

    def moss(self, *, amount: float = 0.4, patch: float = 1.5, low: float = 1.0, edges: bool = True, on=None,
             edge_width: float = 0.25) -> None:  # fmt: skip
        """Moss: in patches `patch` m across, most in hollows (`low`) and along hard edges (kerbs,
        edgings, pad edges: where water lingers), on `on` surfaces (default the soft ones and paving)."""
        self._need_ground()
        hf = self.hf
        on = on or ("grass", "sparse_grass", "dirt", "forest_floor", "concrete", "cobbles", "asphalt", "road_gravel")
        host = sum((self.layers.get(n, 0.0) for n in on), hf.like())
        r = max(1, int(3.0 / hf.cell))
        hollow = smoothstep(0.0, 0.15, box_blur(hf.z, r) - hf.z) * low
        patches = smoothstep(0.1, 0.5, self.noise("moss", patch) * 0.5 + 0.5 - (1 - amount) * 0.6)
        w = patches * (0.35 + hollow)
        if edges and self.edges:
            d = self.distance_to(self.edges)
            near = smoothstep(edge_width, 0.02, d)
            w = np.maximum(w, near * amount * smoothstep(-0.2, 0.3, self.noise("moss edge", 0.8)))
        self.paint("moss", np.clip(w * amount * 1.2, 0, 0.9) * np.clip(host, 0, 1))

    def grass(
        self, *, density: float = 6.0, on=("grass", "sparse_grass", "dry_grass"), kinds=None, scale=(0.7, 1.3),
        tint: float | None = None, clumps: float = 0.0, clump_size: float = 1.2,
    ) -> None:  # fmt: skip
        """Grass tufts (envirogen.assets.grass) at `density` per m^2 on full `on` surfaces, thinning
        with their weight; `tint` 0 dry straw .. 1 lush (default by season); instanced. All tufts share
        one blade material: the first call's tint holds. `clumps` 0 spreads them evenly .. 1 gathers
        them into tussocks and drifts about `clump_size` m across with thin ground between (as grass
        grows); `density` is then the most, in the thickest of it."""
        clump = None
        if clumps > 0:
            k = sum(sc.kind == "grass" for sc in self.scatters)
            n = 0.65 * self.noise(f"grass clumps {k}", clump_size) + 0.35 * self.noise(
                f"grass tussocks {k}", clump_size / 4
            )
            clump = (1 - clumps) * 0.5 + clumps * smoothstep(-0.2, 0.25, n)
        self.scatters.append(Scatter("grass", np.zeros((0, 2)), {"density": density, "on": on, "kinds": kinds,
                                                                 "scale": scale, "tint": tint, "clump": clump}))  # fmt: skip

    def gravel(self, *, density: float = 40.0, on=("gravel", "road_gravel"), size: float = 0.02, colours=None,
               below: float = 0.6, weight: np.ndarray | None = None) -> None:  # fmt: skip
        """Loose stones `size` m across at `density` per m^2 on `on` surfaces where they weigh over
        `below`, in `colours` (default crushed greywacke greys; soil-coloured for pebbles in fill);
        instanced. On a site's fill this is what makes the ground read as ground close up. Or, with
        `weight` (0..1 over the grid), at `density` times the weight wherever it is: grit on a gutter."""
        self.scatters.append(Scatter("gravel", np.zeros((0, 2)), {"density": density, "on": on, "size": size,
                                                                  "colours": colours, "below": below,
                                                                  "weight": weight}))  # fmt: skip

    def border(self, surface: str, width: float = 8.0, *, ragged: float = 3.0) -> None:
        """The site's edge grading into `surface` over `width` m, raggedly (a worksite's fill meeting the
        dry grass around it); pair with build(surround_cover=surface)."""
        hf = self.hf
        d = np.minimum.reduce([hf.X - hf.lo[0], hf.hi[0] - hf.X, hf.Y - hf.lo[1], hf.hi[1] - hf.Y])
        d = d + ragged * self.noise("border", 4.0)
        self.paint(surface, smoothstep(width, width * 0.3, d))

    def skyline_trees(self, names, count: int, *, ring=(40.0, 300.0), height=(8.0, 16.0), clumps: int = 8) -> None:
        """Trees out beyond the site in `clumps`, `ring` m from its middle: what makes a horizon a place."""
        from .assets import vegetation as veg

        rng = self.rng("skyline")
        centre = (self.lo + self.hi) / 2
        half = self.size / 2
        heads = rng.uniform(0, 2 * np.pi, clumps)
        dist = rng.uniform(*ring, clumps)
        xy, chosen, scale, yaw = [], [], [], []
        for _ in range(count):
            c = int(rng.integers(clumps))
            p = centre + dist[c] * np.array([np.cos(heads[c]), np.sin(heads[c])]) + rng.normal(0, 6 + dist[c] * 0.04, 2)
            if np.all(np.abs(p - centre) < half + 3):  # not on the site itself
                continue
            name = names[int(rng.integers(len(names)))]
            xy.append(p)
            chosen.append(name)
            scale.append(rng.uniform(*height) / max(veg.plant(veg.find(name)).height, 1e-3))
            yaw.append(rng.uniform(0, 2 * np.pi))
        if xy:
            self.scatters.append(Scatter("trees", np.array(xy), {"names": chosen, "scale": scale, "yaw": yaw}))

    def solar(self, area, *, columns: int = 12, rows: int = 2, tilt: float = math.radians(30), spacing: float = 7.0,
              gap: float = 1.0, yaw: float = 0.0) -> dict:  # fmt: skip
        """A ground-mounted solar farm over `area` ((x0, y0), (x1, y1); on the site or beyond it): rows
        of fixed-tilt tables (envirogen.assets.backdrop.solar_table: `columns` x `rows` panels in
        portrait, tilted `tilt`), facing south (-y) turned `yaw` radians, rows `spacing` m apart and
        tables `gap` m apart along them; standing level on the ground there. Instanced. Its record is
        the site's truth ("solar"). Returns it."""
        (x0, y0), (x1, y1) = np.asarray(area[0], float), np.asarray(area[1], float)
        length = columns * 1.02
        xs = np.arange(x0 + length / 2, x1 - length / 2 + 1e-6, length + gap)
        ys = np.arange(y0 + spacing / 2, y1 + 1e-6, spacing)
        P = np.array([(x, y) for y in ys for x in xs]).reshape(-1, 2)
        if abs(yaw) > 1e-9:
            c = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
            R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
            P = (P - c) @ R.T + c
        for x, y in P:
            if self.hf.contains(np.array([x, y])):
                self.occ.add(x, y, length / 2)
        rec = {"area": [[x0, y0], [x1, y1]], "tables": len(P), "panels": len(P) * columns * rows,
               "tilt_deg": round(math.degrees(tilt), 1)}  # fmt: skip
        self.truth.setdefault("solar", []).append(rec)
        self.scatters.append(Scatter("solar", P, {"columns": columns, "rows": rows, "tilt": tilt, "yaw": yaw}))
        self.marks.append(("points", P, None, (0.1, 0.15, 0.35)))
        return rec

    def fairway(self, path, *, width: float = 30.0, green: float = 14.0, bunkers: int = 3, roll: float = 0.4,
                stripes: float = 8.0, rough: str = "dry_grass", flag: bool = True) -> dict:  # fmt: skip
        """A golf hole: a fairway of mown turf ("grass") `width` m wide along `path` (tee to green),
        its edges curving, mown in stripes `stripes` m wide (alternate ones a shade paler, of `rough`);
        the ground rolling `roll` m; a green `green` m across at the path's end, crowned, with a
        flagstick (`flag`); `bunkers` sand bunkers about the green and along the fairway's edges, dished
        in with a lip. The rough around it is whatever is there (paint `rough` first). Its record is the
        site's truth ("fairways"): path, green, flag, bunkers. Returns it."""
        self._need_ground()
        hf = self.hf
        path = geom2d.smooth_path(np.asarray(path, float)[:, :2], 4.0, 1.0)
        k = len(self.truth.get("fairways", []))
        rng = self.rng("fairway", k)
        d = self.distance_to([path])
        half = width / 2 * (1 + 0.25 * self.noise(f"fairway edge {k}", 25.0))
        turf = smoothstep(half + 0.6, half - 0.6, d)
        hf.z = hf.z + roll * self.noise(f"fairway roll {k}", 22.0) * smoothstep(half + 15, half, d)
        c = path[-1]
        rg = np.hypot(hf.X - c[0], hf.Y - c[1])
        r_green = green / 2 * (1 + 0.12 * self.noise(f"green edge {k}", 5.0))
        on_green = smoothstep(r_green + 0.3, r_green - 0.3, rg)
        hf.z = hf.z + 0.25 * np.clip(1 - (rg / (green / 2 + 3)) ** 2, 0, 1)
        self.paint("grass", np.maximum(turf, on_green))
        # Stripes across the fairway: alternate bands a shade paler.
        t = geom2d.tangents(path)[len(path) // 2]
        along = hf.X * t[0] + hf.Y * t[1]
        band = (np.floor(along / stripes) % 2 == 1).astype(float)
        self.paint(rough, turf * (1 - on_green) * band * 0.16)
        bunk = []
        s = geom2d.arclength(path)
        n_green = (bunkers + 1) // 2
        for j in range(bunkers):
            if j < n_green:  # about the green
                a = rng.uniform(0, 2 * np.pi)
                at = c + (green / 2 + rng.uniform(1.5, 3.5)) * np.array([np.cos(a), np.sin(a)])
            else:  # along the fairway's edge
                p = geom2d.point_at(path, rng.uniform(0.3, 0.8) * s[-1])
                nrm = geom2d.normals(path)[min(len(path) - 1, int(np.searchsorted(s, s[-1] / 2)))]
                at = p + nrm * rng.choice([-1, 1]) * width / 2 * rng.uniform(0.85, 1.1)
            L, W, ang = rng.uniform(4.0, 8.0), rng.uniform(2.0, 3.5), rng.uniform(0, np.pi)
            u = ((hf.X - at[0]) * np.cos(ang) + (hf.Y - at[1]) * np.sin(ang)) / (L / 2)
            v = (-(hf.X - at[0]) * np.sin(ang) + (hf.Y - at[1]) * np.cos(ang)) / (W / 2)
            r = np.sqrt(u**2 + v**2) * (1 + 0.15 * self.noise(f"bunker {k} {j}", 1.5))
            hf.z = hf.z - 0.3 * np.clip(1 - r**2, 0, 1) + 0.1 * np.exp(-(((r - 1.1) / 0.15) ** 2))
            self.paint("sand", smoothstep(1.02, 0.95, r))
            self.occ.add(*at, max(L, W) / 2)
            bunk.append({"centre": at.round(2).tolist(), "length": round(L, 2), "width": round(W, 2)})
        pin = c + rng.uniform(-0.3, 0.3, 2) * green / 2
        rec = {"path": path.round(2), "width": width, "green": c.round(2).tolist(), "bunkers": bunk}
        if flag:
            self.occ.add(*pin, 0.3)
            rec["flag"] = pin.round(3).tolist()
            self.scatters.append(Scatter("flag", pin[None], {}))
        self.truth.setdefault("fairways", []).append(rec)
        self.marks.append(("line", path, width, SURFACES["grass"].colour))
        return rec

    def rocks(
        self, count: int, *, size=(0.3, 1.2), area=None, moss: float = 0.0, sink: float = 0.25, look: str = "Rock"
    ) -> None:
        """Boulders `size` m across (Blender: displaced, remeshed, decimated; moss grown on their tops
        by geometry nodes if `moss`), placed clear of everything; instanced from a few prototypes."""
        self._need_ground()
        rng = self.rng("rocks", len(self.scatters))
        lo, hi = (np.asarray(area[0]), np.asarray(area[1])) if area else (self.lo + 1, self.hi - 1)
        placed = []
        for _ in range(count * 30):
            if len(placed) >= count:
                break
            x, y = rng.uniform(lo, hi)
            s = rng.uniform(*size)
            if self.occ.free(x, y, s / 2):
                self.occ.add(x, y, s / 2)
                placed.append((x, y, s))
        if placed:
            P = np.array(placed)
            self.scatters.append(
                Scatter("rocks", P[:, :2], {"size": P[:, 2], "sink": sink, "piece": "Boulder", "look": look})
            )
            self._piece("Boulder", "rock", size=1.0, count=5, moss=moss)
            self.marks.append(("discs", P[:, :2], P[:, 2] / 2, (0.45, 0.43, 0.4)))

    def _piece(self, name: str, kind: str, *, size: float = 1.0, count: int = 1, moss: float = 0.0) -> None:
        for k in range(count):
            n = f"{name}{k}"
            if n not in self.pieces:
                self.pieces[n] = {
                    "name": n,
                    "kind": kind,
                    "size": size,
                    "seed": self.seeds.int("piece", n) % 10000,
                    "moss": moss,
                }
            elif moss:
                self.pieces[n]["moss"] = max(self.pieces[n]["moss"], moss)

    def props(self, kind: str, count: int, *, near=None, radius: float = 4.0, area=None, grime: bool = True) -> list:
        """SimReady props of a kind (envirogen.assets.simready: drum, ibc, pallet, crate, pail ...),
        `count` of them placed clear of everything near a spot or in an area; instanced prototypes."""
        from .assets import simready

        self._need_ground()
        rng = self.rng("props", kind, len(self.scatters))
        placed = []
        for _ in range(count * 40):
            if len(placed) >= count:
                break
            if near is not None:
                xy = np.asarray(near, float) + rng.normal(0, radius / 2, 2)
            else:
                lo, hi = (np.asarray(area[0]), np.asarray(area[1])) if area else (self.lo + 2, self.hi - 2)
                xy = rng.uniform(lo, hi)
            asset = simready.pick(kind, rng)
            r = simready.SIZE.get(asset, (0.5, 1.0))[0]
            if self.occ.free(*xy, r, areas=False):  # props may stand on yards and pads
                self.occ.add(*xy, r)
                placed.append(
                    (xy, asset, rng.uniform(0, 2 * math.pi), simready.grime_for(asset, rng) if grime else 0.0)
                )
        if placed:
            self.scatters.append(Scatter("props", np.array([p[0] for p in placed]),
                                         {"assets": [p[1] for p in placed], "yaw": [p[2] for p in placed], "grime": [p[3] for p in placed]}))  # fmt: skip
            self.marks.append(("points", np.array([p[0] for p in placed]), None, (0.1, 0.3, 0.9)))
        return placed

    def trees(self, which, count: int, *, area=None, height=(10.0, 18.0), spacing: float = 1.0) -> list:
        """NVIDIA trees: `which` a habit ("conifer", "broadleaf", "shrub") or plant names, `count`
        of them `height` m tall, kept apart by their crowns x `spacing`; instanceable references."""
        from .assets import vegetation as veg

        self._need_ground()
        names = veg.names(which) if isinstance(which, str) and which in ("conifer", "broadleaf", "shrub", "grass", "fern", "palm") else (
            [which] if isinstance(which, str) else list(which))  # fmt: skip
        if isinstance(which, str) and which in ("conifer", "broadleaf", "shrub", "grass", "fern", "palm"):
            names = [n for n in names if not n.lower().endswith("_fall")]  # autumn variants only by name
        rng = self.rng("trees", len(self.scatters))
        lo, hi = (np.asarray(area[0]), np.asarray(area[1])) if area else (self.lo + 2, self.hi - 2)
        placed = []
        for _ in range(count * 40):
            if len(placed) >= count:
                break
            name = names[int(rng.integers(len(names)))]
            m = veg.plant(veg.find(name))
            h = rng.uniform(*height)
            s = h / max(m.height, 1e-3)
            crown, trunk = m.crown * s * 0.6 * spacing, max(m.reach(s), 0.3)
            x, y = rng.uniform(lo, hi)
            if self.occ.free(x, y, crown):
                self.occ.add(x, y, crown)
                placed.append((x, y, name, s, rng.uniform(0, 2 * math.pi), trunk))
        if placed:
            self.scatters.append(Scatter("trees", np.array([(p[0], p[1]) for p in placed]),
                                         {"names": [p[2] for p in placed], "scale": [p[3] for p in placed], "yaw": [p[4] for p in placed]}))  # fmt: skip
            self.truth.setdefault("trees", []).extend(
                {"x": round(p[0], 2), "y": round(p[1], 2), "species": p[2]} for p in placed
            )
            self.marks.append(
                ("discs", np.array([(p[0], p[1]) for p in placed]), np.array([2.0] * len(placed)), (0.15, 0.4, 0.15))
            )
        return placed

    def fence(self, path, *, spacing: float = 2.5, height: float = 1.2, wires: int = 3) -> dict:
        """A post-and-wire fence: timber posts (a Blender-made prototype, instanced) every `spacing` m,
        `wires` wires swept between them."""
        self._need_ground()
        path = np.asarray(path, float)
        posts = geom2d.resample(path, spacing)
        self.scatters.append(Scatter("posts", posts, {"height": height, "piece": "Post"}))
        self._piece("Post", "post", size=height)
        for k in range(wires):
            h = height * (0.35 + 0.6 * k / max(wires - 1, 1))
            self.sweeps.append(Sweep(f"Wire{len(self.sweeps)}", path, _circle(0.002, 4), "Steel", lift=h))
        for a, b in zip(path[:-1], path[1:], strict=True):
            self.occ.add_capsule(a, b, 0.1)
        rec = {"line": path.round(2), "posts": len(posts)}
        self.truth.setdefault("fences", []).append(rec)
        self.marks.append(("line", path, 0.15, (0.4, 0.3, 0.2)))
        return rec

    def location(self, latitude: float, longitude: float, *, date: str = "2025-10-28", hour: float = 13.5,
                 sky: str = "CumulusLight", clouds: float = 0.0, haze: float = 0.05, altitude: float = 0.0,
                 geoid: float | None = None) -> None:  # fmt: skip
        """Where and when: the dynamic sky's sun for `latitude`, `longitude` (degrees, east +), `date`
        (YYYY-MM-DD) and `hour` (local solar time), and which NVIDIA dynamic sky (ClearSky, CumulusLight,
        CumulusHeavy, Cirrus, CloudySky, Overcast). Denver: location(39.74, -104.99, altitude=1609).
        The scene says where its origin is on Earth as USD's standard for it (a `/World/Site` prim with
        `OmniWGS84ReferencePositionAPI`): `altitude` metres above sea level there, `geoid` the geoid's
        height above the ellipsoid (metres, when known; the ellipsoidal height is their sum)."""
        self.where = {"latitude": latitude, "longitude": longitude, "date": date, "hour": hour, "sky": sky,
                      "clouds": clouds, "haze": haze, "altitude": altitude, "geoid": geoid}  # fmt: skip
        self.truth["location"] = dict(self.where)

    def horizon_mountains(self, *, bearing: float = 270.0, width: float = 150.0, angle=(0.6, 2.4),
                          distance: float = 15000.0, colour=(0.42, 0.46, 0.55), snow: float = 0.0) -> None:  # fmt: skip
        """A mountain range on the horizon: a ridge silhouette centred on compass `bearing` degrees (270
        west; y is north), spanning `width` degrees, its peaks `angle` degrees above the horizon (as seen
        from the site), `distance` m away, in hazy `colour` (the Front Range from Denver: west, 1-2.5 deg).
        The ground beyond the site and the cameras' far clipping reach it."""
        self.mountains = {"bearing": bearing, "width": width, "angle": angle, "distance": distance, "colour": colour,
                          "snow": snow}  # fmt: skip

    def place(self, asset, points, *, yaw=None, variant: dict | None = None, scale: float = 1.0,
              on_slope: bool = True, keep: float | None = None) -> None:  # fmt: skip
        """A ready-made asset (a .usd file, or a name `envirogen.assets.packs.find` looks up in the
        Warehouse pack: "pallet", "heavy duty cone 71cm") standing at each of `points` on the ground,
        at its own size times `scale`, turned `yaw` radians (default random), its variants chosen
        (`variant` {"Color": "Orange"}), tilted to the ground (`on_slope`). `keep` m round each is kept
        clear (default half its width)."""
        from .assets import packs

        file = Path(asset) if Path(str(asset)).suffix in (".usd", ".usda", ".usdc", ".usdz") else packs.find(asset)
        P = np.atleast_2d(np.asarray(points, float))[:, :2]
        rng = self.rng("place", len(self.scatters))
        y = rng.uniform(0, 2 * np.pi, len(P)) if yaw is None else np.broadcast_to(np.asarray(yaw, float), len(P))
        r = float(packs.size(file)[:2].max() / 2 * scale) if keep is None else keep
        for x, yy in P:
            self.occ.add(x, yy, r)
        self.scatters.append(Scatter("placed", P, {"file": str(file), "yaw": np.asarray(y), "variant": variant or {},
                                                   "scale": scale, "on_slope": on_slope}))  # fmt: skip
        self.truth.setdefault("placed", []).append({"file": file.name, "at": P.round(3).tolist()})
        self.marks.append(("points", P, None, (0.2, 0.4, 0.9)))

    def cones(
        self, points, *, yaw=None, height: float = 0.7, asset: str | None = "heavy duty traffic cone 71cm"
    ) -> None:
        """Traffic cones standing on the ground at `points`, sitting flat on its slope: the Warehouse
        pack's `asset` (orange) if the pack is there, else envirogen.assets.roadworks.traffic_cone
        (orange, two reflective sleeves, black base, `height` m; instanced)."""
        from . import config

        P = np.atleast_2d(np.asarray(points, float))[:, :2]
        self.truth.setdefault("cones", []).extend(P.round(3).tolist())
        if asset and config.have("warehouse"):
            self.place(asset, P, yaw=yaw, variant={"Color": "Orange"}, keep=0.25)
            return
        rng = self.rng("cones", len(self.scatters))
        y = rng.uniform(0, 2 * np.pi, len(P)) if yaw is None else np.broadcast_to(np.asarray(yaw, float), len(P))
        for x, yy in P:
            self.occ.add(x, yy, 0.25)
        self.scatters.append(Scatter("cones", P, {"yaw": np.asarray(y), "height": height}))
        self.marks.append(("points", P, None, (0.95, 0.35, 0.05)))

    def lay(self, kind: str, points, *, yaw=None) -> None:
        """Hand tools and gear lying on the ground at `points`, turned `yaw` radians (default random),
        flat on its slope: "shovel" (long-handled, round point, on its back; the point is the far
        end), "range_pole" (a surveyor's red and white pole) (envirogen.assets.roadworks.LYING). The
        point given is where its near end (grip, top) lies. Recorded as the site's truth ("lying")."""
        from .assets import roadworks

        if kind not in roadworks.LYING:
            raise ValueError(f"lay: no {kind!r}; have {sorted(roadworks.LYING)}")
        P = np.atleast_2d(np.asarray(points, float))[:, :2]
        rng = self.rng("lay", len(self.scatters))
        y = rng.uniform(0, 2 * np.pi, len(P)) if yaw is None else np.broadcast_to(np.asarray(yaw, float), len(P))
        self.truth.setdefault("lying", []).extend(
            {"kind": kind, "at": p.round(3).tolist(), "yaw": round(float(a), 4)} for p, a in zip(P, y, strict=True)
        )
        for p, a in zip(P, y, strict=True):
            for t in (0.3, 0.9, 1.5):
                self.occ.add(*(p + t * np.array([np.cos(a), np.sin(a)])), 0.15)
        self.scatters.append(Scatter("lying", P, {"kind": kind, "yaw": np.asarray(y)}))
        self.marks.append(("points", P, None, (0.6, 0.1, 0.1)))

    # --------------------------------------------------------------------------- survey marks

    def _names(self, key: str, prefix: str, n: int, names) -> list[str]:
        have = len(self.truth.get(key, []))
        return list(names) if names is not None else [f"{prefix}{have + k + 1}" for k in range(n)]

    def targets(self, points, *, size: float = 0.6, names=None, prefix: str = "GCP") -> list[str]:
        """Ground control targets lying on the ground at `points`: `size` m black-and-white
        checkerboards on the slope there, named `prefix`1, 2, ... (or `names`). Their centres as
        built (on the ground's final surface) are the site's truth ("targets": name, centre,
        size_m, normal). Returns their names."""
        P = np.atleast_2d(np.asarray(points, float))[:, :2]
        names = self._names("targets", prefix, len(P), names)
        for x, y in P:
            self.occ.add(x, y, size * 0.75)
        self.truth.setdefault("targets", []).extend(
            {"name": n, "at": p.round(3).tolist()} for n, p in zip(names, P, strict=True)
        )
        self.scatters.append(Scatter("targets", P, {"names": names, "size": size}))
        self.marks.append(("points", P, None, (0.05, 0.05, 0.05)))
        return names

    def pegs(self, points, *, height: float = 0.55, string: bool = True, names=None, prefix: str = "PEG") -> list[str]:
        """Survey pegs driven in at `points`, `height` m out of the ground, their tops painted; with
        `string`, a string line run through them at 0.3 m. Their tops as built are the site's truth
        ("pegs": name, top). Returns their names."""
        P = np.atleast_2d(np.asarray(points, float))[:, :2]
        names = self._names("pegs", prefix, len(P), names)
        for x, y in P:
            self.occ.add(x, y, 0.1)
        self.truth.setdefault("pegs", []).extend(
            {"name": n, "at": p.round(3).tolist()} for n, p in zip(names, P, strict=True)
        )
        self.scatters.append(Scatter("pegs", P, {"names": names, "height": height, "string": string}))
        self.marks.append(("points", P, None, (0.86, 0.08, 0.35)))
        return names

    def trig(self, at, *, height: float = 4.0, refs: int = 3, reach=(4.0, 7.0), name: str = "TRIG") -> dict:
        """A trig station: its mark at `at` (a concrete pillar 1.2 m tall, a brass pin on top) under a
        beacon mast `height` m high with vanes, and `refs` reference marks (concrete blocks flush with
        the ground, brass pins) `reach` m off it. As built, the site's truth ("trig": name, mark,
        mast_top, reference_marks). Returns that record (filled in at build)."""
        c = np.asarray(at, float)[:2]
        rng = self.rng("trig", name)
        angles = np.sort(rng.uniform(0, 2 * np.pi, refs)) + rng.uniform(0, 2 * np.pi)
        R = c + np.c_[np.cos(angles), np.sin(angles)] * rng.uniform(*reach, (refs, 1))
        self.occ.add(c[0], c[1], 0.8)
        for x, y in R:
            self.occ.add(x, y, 0.2)
        rec = {"name": name, "at": c.round(3).tolist(), "height": height,
               "reference_marks": [{"name": f"{name}_RM{k + 1}", "at": r.round(3).tolist()} for k, r in enumerate(R)]}  # fmt: skip
        self.truth["trig"] = rec
        self.scatters.append(Scatter("trig", np.vstack([c, R]), {"height": height}))
        self.marks.append(("points", np.vstack([c, R]), None, (0.2, 0.2, 0.9)))
        return rec

    def camera(self, name: str, eye, target, *, focal: float = 24.0, above_ground: bool = True) -> None:
        """A camera. With `above_ground`, eye and target z are heights over the ground there."""
        self.cameras[name] = (np.asarray(eye, float), np.asarray(target, float), focal, above_ground)

    # --------------------------------------------------------------------------- output

    def plan_png(self, path, title: str = "") -> Path:
        """The layout drawn from above (seconds, no USD): surfaces, features, cameras."""
        from .plan import PlanSheet

        sheet = PlanSheet(self.hf, px_per_m=max(4.0, 600 / max(self.size)), contours=0.5)
        for name, w in self.layers.items():
            if name in SURFACES and w.max() > 0.3:
                sheet.mask(self.hf, w > 0.5, (*[int(255 * c) for c in SURFACES[name].colour], 150))
        for kind, data, size, colour in self.marks:
            col = tuple(int(255 * c) for c in colour)
            if kind == "line":
                sheet.line(data, col, 0.2)
            elif kind == "area":
                sheet.area(data, (*col, 60), col)
            elif kind == "disc":
                sheet.discs(np.asarray(data)[None], size, (*col, 120))
            elif kind == "discs":
                sheet.discs(data, size, (*col, 200))
            elif kind == "points":
                sheet.points(data, col, 3)
        for name, (eye, target, _, _) in self.cameras.items():
            sheet.camera(eye, target, name)
        notes = [
            ", ".join(f"{k} {int(100 * (w > 0.5).mean())}%" for k, w in self.layers.items() if (w > 0.5).mean() > 0.005)
        ]
        return sheet.save(path, title=title or f"site, seed {self.seed}", notes=notes)

    def build(self, out: str | Path | None = None, *, name: str | None = None, blender: bool | None = None,
              preview: bool = False, budget: int | None = None, tag: str = "", surround: float = 1500.0,
              surround_cover: str | None = None, iso: float = 85.0) -> Path:  # fmt: skip
        """Write the site: Blender (if available, unless blender=False) makes the ground and the
        modelled parts, USD the rest; `surround` m of plain ground beyond it to the horizon (0 none);
        the ground's mesh as fine as its grid, or decimated to `budget` faces when given.
        Into `out` (default the `scenes` location, /opt/omniverse/data/scenes): `name`'s folder there,
        remade in place (the old one kept until the new one is done), or without a name a new
        folder of two random words. The file to open is named as its folder (`Yard/Yard.usda`);
        its layers are lowercase. Returns that file."""
        from .site_build import build

        return build(self, out, name=name, blender=blender, preview=preview, budget=budget, tag=tag, surround=surround,
                     surround_cover=surround_cover, iso=iso)  # fmt: skip


def _flat_strip(path: np.ndarray, width: float, z: float) -> MeshData:
    from .assets.parts import Parts

    p = Parts(texel=1.0)
    p.ribbon(np.c_[path[:, :2], np.full(len(path), z)], width, up=True, group="Water")
    return p.mesh()


def _circle(r: float, n: int) -> list:
    return [(r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n)) for k in range(n)]


def copy_sky(out_dir: Path) -> str:
    """The afternoon ClearSky preview layer, beside the build."""
    src = HERE / "tools" / "kit" / "preview_sky.usda"
    dst = Path(out_dir) / "sky.usda"
    shutil.copyfile(src, dst)
    return "./sky.usda"


def to_json(o):
    return json.loads(json.dumps(o, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v)))


__all__ = ["Site", "BUILT", "config"]


def _stretches(t: np.ndarray, amount: np.ndarray, over: float) -> list:
    """The stretches [start, end] (m, along t) where `amount` is over `over`."""
    on = np.r_[False, amount > over, False]
    edges = np.flatnonzero(np.diff(on.astype(int)))
    return [
        [round(float(t[a]), 2), round(float(t[min(b, len(t)) - 1]), 2)]
        for a, b in zip(edges[::2], edges[1::2], strict=True)
    ]
