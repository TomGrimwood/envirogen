"""Grass: tufts of curved, tapering blades and wild flowers, for a PointInstancer.

From forestgen's grass.py, whose first six tufts were trenchgen's (short lawn and weedy grass); it
adds rough meadow grass, grass gone to seed, broad woodland grass, daisies, buttercups and clover.
Each blade has four segments that lean and curve. Its colour comes from a small texture of colours
(a column per blade: greens, then straw, then the flowers' colours), dark at the base and light at
the tip. Blades let light through (SimPBR) and their normals lean up, so a tuft is lit much as the
ground under it is.

    write_grass(stage, "/World/Grass", looks, out_dir, positions, normals, yaw, scale, proto,
                season="summer", seed=seeds.int("grass"))
"""

from __future__ import annotations

import colorsys
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..imageio import save_png
from ..meshdata import MeshData


@dataclass(frozen=True)
class Tuft:
    name: str
    blades: int
    height: float  # m
    spread: float  # m, radius the blades come up from
    dry: float  # share of straw blades
    width: tuple[float, float] = (0.0025, 0.005)  # a blade's half width at its base, m
    lean: tuple[float, float] = (0.15, 0.65)  # how far the tip leans, as a share of the height
    #: What else grows from it: "seed" heads, "daisy", "buttercup" or "clover" flowers, and how many.
    heads: str = ""
    stems: int = 0
    stem_height: tuple[float, float] = (0.0, 0.0)


TUFTS = [
    # trenchgen's
    Tuft("Lawn", 60, 0.045, 0.06, 0.08),
    Tuft("LawnTall", 45, 0.065, 0.065, 0.1),
    Tuft("Rough", 26, 0.16, 0.07, 0.2),
    Tuft("Weed", 14, 0.25, 0.05, 0.3),
    Tuft("Sparse", 12, 0.09, 0.08, 0.4),
    Tuft("Straw", 20, 0.12, 0.06, 0.9),
    # forestgen's
    Tuft("Meadow", 36, 0.34, 0.09, 0.12, (0.003, 0.0055), (0.3, 0.85)),
    Tuft("Seeding", 16, 0.26, 0.07, 0.3, (0.003, 0.005), (0.3, 0.8), "seed", 5, (0.45, 0.75)),
    Tuft("Woodland", 20, 0.3, 0.1, 0.08, (0.005, 0.009), (0.55, 0.95)),
    Tuft("Daisy", 12, 0.07, 0.06, 0.05, (0.003, 0.005), (0.2, 0.6), "daisy", 5, (0.1, 0.2)),
    Tuft("Buttercup", 10, 0.09, 0.06, 0.05, (0.003, 0.005), (0.2, 0.6), "buttercup", 4, (0.18, 0.34)),
    Tuft("Clover", 0, 0.0, 0.08, 0.0, heads="clover", stems=14, stem_height=(0.04, 0.09)),
]
NAMES = [t.name for t in TUFTS]
#: Columns of the colour texture: greens, straw, then the flowers' and seed heads' colours.
COLS = 48
GREEN, STRAW, WHITE, YELLOW, PINK, SEED = 0, 24, 32, 36, 40, 44
#: Blades per tuft on full grass (Lawn, LawnTall, Rough), for turning blades per m^2 into tufts.
BLADES_PER_TUFT = float(np.mean([t.blades for t in TUFTS[:3]]))
#: trenchgen's --grass-tint (dry 0 .. lush 1), by season.
TINT = {"summer": 0.7, "autumn": 0.4, "winter": 0.1}
#: Flowers out in each season (clover's leaves stay).
FLOWERING = {"summer": ("Daisy", "Buttercup", "Clover"), "autumn": ("Clover",), "winter": ()}
UP = np.array([0.0, 0.0, 1.0])


def _u(col: int) -> float:
    return (col + 0.5) / COLS


class _Mesh:
    def __init__(self):
        self.pts, self.uvs, self.nrm, self.counts, self.idx = [], [], [], [], []

    def strip(
        self, centres: np.ndarray, side: np.ndarray, widths: np.ndarray, u: float, vs: np.ndarray, upward: float = 0.55
    ) -> None:
        """A ribbon through `centres` ([n, 3]), `widths` either side along `side`, ending in a point if
        the last width is 0. Normals lean `upward` towards +Z."""
        o = len(self.pts)
        n = len(centres)
        along = np.gradient(centres, axis=0)
        face = np.cross(along, side)
        face /= np.maximum(np.linalg.norm(face, axis=1, keepdims=True), 1e-9)
        face *= np.where(face[:, 2:3] < 0, -1, 1)
        nrm = face * (1 - upward) + UP * upward
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        for k in range(n):
            if widths[k] > 0:
                self.pts += [centres[k] - side * widths[k], centres[k] + side * widths[k]]
                self.uvs += [(u, vs[k]), (u, vs[k])]
                self.nrm += [nrm[k], nrm[k]]
            else:
                self.pts.append(centres[k])
                self.uvs.append((u, vs[k]))
                self.nrm.append(nrm[k])
        for k in range(n - 1):
            a = o + 2 * k
            if widths[k + 1] > 0:
                self.counts.append(4)
                self.idx += [a, a + 1, a + 3, a + 2]
            else:
                self.counts.append(3)
                self.idx += [a, a + 1, a + 2]

    def quad(self, corners, u: float, v: float, normal=UP) -> None:
        o = len(self.pts)
        self.pts += list(corners)
        self.uvs += [(u, v)] * 4
        self.nrm += [normal] * 4
        self.counts.append(4)
        self.idx += [o, o + 1, o + 2, o + 3]


def _blade(m: _Mesh, rng, base, height, lean_dir, lean, half_width, col, segments=4) -> np.ndarray:
    """A curved, tapering blade; returns its tip."""
    L = np.array([math.cos(lean_dir), math.sin(lean_dir), 0.0])
    tw = lean_dir + math.pi / 2 + rng.uniform(-0.4, 0.4)
    side = np.array([math.cos(tw), math.sin(tw), 0.0])
    t = np.linspace(0, 1, segments + 1)
    # Up, then over: the lean grows with the square of the way up, and the tip droops a little.
    centres = base + np.outer(height * (t - 0.25 * lean * t**3), UP) + np.outer(lean * height * t * t, L)
    widths = half_width * (1 - 0.55 * t)
    widths[-1] = 0.0
    m.strip(centres, side, widths, _u(col), t)
    return centres[-1]


def tuft_mesh(rng: np.random.Generator, tuft: Tuft):
    """One tuft: points, uvs, normals, face counts, indices."""
    m = _Mesh()
    for _ in range(tuft.blades):
        ang, r = rng.uniform(0, 2 * math.pi), tuft.spread * math.sqrt(rng.random())
        base = np.array([r * math.cos(ang), r * math.sin(ang), -0.01])
        dry = rng.random() < tuft.dry
        col = int(rng.integers(8)) + (STRAW if dry else GREEN + int(rng.integers(3)) * 8)
        _blade(
            m,
            rng,
            base,
            tuft.height * rng.uniform(0.55, 1.0),
            ang + rng.uniform(-0.7, 0.7),
            rng.uniform(*tuft.lean),
            rng.uniform(*tuft.width),
            col,
        )
    for _ in range(tuft.stems):
        ang, r = rng.uniform(0, 2 * math.pi), 0.6 * tuft.spread * math.sqrt(rng.random())
        base = np.array([r * math.cos(ang), r * math.sin(ang), -0.01])
        h = rng.uniform(*tuft.stem_height)
        if tuft.heads == "clover":
            _clover(m, rng, base, h)
            continue
        straw = tuft.heads == "seed" and rng.random() < 0.6
        col = STRAW + int(rng.integers(8)) if straw else GREEN + int(rng.integers(8))
        tip = _blade(m, rng, base, h, ang, rng.uniform(0.05, 0.2), 0.0011, col, segments=5)
        if tuft.heads == "seed":
            _seed_head(m, rng, tip, h)
        elif tuft.heads == "daisy":
            _flower(m, rng, tip, petals=12, length=0.013, width=0.0028, cup=0.15, col=WHITE, centre=YELLOW)
        elif tuft.heads == "buttercup":
            _flower(m, rng, tip, petals=5, length=0.009, width=0.0045, cup=0.75, col=YELLOW, centre=YELLOW + 2)
    return (np.array(m.pts), np.array(m.uvs), np.array(m.nrm), m.counts, m.idx)


def _flower(m: _Mesh, rng, at, petals: int, length: float, width: float, cup: float, col: int, centre: int):
    """Petals round `at`, tipped up by `cup` (0 flat, 1 upright), facing the sky a little off straight."""
    c = int(rng.integers(4))
    spin = rng.uniform(0, 2 * math.pi)
    for k in range(petals):
        a = spin + 2 * math.pi * k / petals
        d = np.array([math.cos(a), math.sin(a), 0.0])
        s = np.array([-math.sin(a), math.cos(a), 0.0])
        out = d * math.cos(cup) + UP * math.sin(cup)
        p0 = at + d * 0.002
        m.quad(
            [p0 - s * width * 0.5, p0 + s * width * 0.5, p0 + out * length + s * width, p0 + out * length - s * width],
            _u(col + c),
            1.0,
        )
    r = 0.0035
    m.quad(
        [
            at + np.array([-r, -r, 0.002]),
            at + np.array([r, -r, 0.002]),
            at + np.array([r, r, 0.002]),
            at + np.array([-r, r, 0.002]),
        ],
        _u(centre + c % 2),
        1.0,
    )


def _seed_head(m: _Mesh, rng, tip, h: float):
    """A loose panicle: spikelets along the top of the stem, angled out."""
    n = int(rng.integers(8, 14))
    c = SEED + int(rng.integers(4))
    for k in range(n):
        t = k / n
        at = tip - UP * (0.18 * h * t)
        a = rng.uniform(0, 2 * math.pi)
        d = np.array([math.cos(a), math.sin(a), 0.0]) * 0.55 + UP * 0.83
        s = np.array([-math.sin(a), math.cos(a), 0.0]) * 0.0018
        ln = rng.uniform(0.012, 0.022)
        m.quad([at - s, at + s, at + d * ln + s * 0.4, at + d * ln - s * 0.4], _u(c), 0.9)


def _clover(m: _Mesh, rng, base, h: float):
    """A clover leaf (three round leaflets on a stalk) or, one time in four, a pink-white flower head."""
    tip = _blade(m, rng, base, h, rng.uniform(0, 2 * math.pi), 0.15, 0.0008, GREEN + 8 + int(rng.integers(8)), 3)
    if rng.random() < 0.25:
        c = PINK + int(rng.integers(4))
        for k in range(3):
            a = math.pi * k / 3
            s = np.array([math.cos(a), math.sin(a), 0.0]) * 0.007
            m.quad(
                [tip - s, tip + s, tip + s + UP * 0.014, tip - s + UP * 0.014],
                _u(c),
                1.0,
                np.array([-s[1], s[0], 0.0]) / 0.007 * 0.4 + UP * 0.6,
            )
        return
    spin = rng.uniform(0, 2 * math.pi)
    r = rng.uniform(0.007, 0.011)
    for k in range(3):
        a = spin + 2 * math.pi * k / 3
        d = np.array([math.cos(a), math.sin(a), 0.0])
        s = np.array([-math.sin(a), math.cos(a), 0.0])
        m.quad(
            [tip, tip + d * r - s * r * 0.55, tip + d * r * 1.25, tip + d * r + s * r * 0.55],
            _u(GREEN + 16 + int(rng.integers(8))),
            0.8,
        )


def texture(path: Path, season: str, rng: np.random.Generator, tint: float | None = None) -> None:
    """Blade colours: columns of greens (three bands: grass, darker, clover), straw, then flowers and
    seed heads. Greens and straw are dark at the base and light at the tip."""
    tint = TINT[season] if tint is None else tint  # 0 dry .. 1 lush (trenchgen's --grass-tint)
    w, h = COLS, 64
    px = np.zeros((h, w, 3), np.float32)
    flowers = {WHITE: (0.12, 0.04, 0.95), YELLOW: (0.14, 0.9, 0.95), PINK: (0.93, 0.25, 0.92), SEED: (0.1, 0.35, 0.62)}
    for c in range(w):
        if c >= WHITE:
            first = max(k for k in flowers if k <= c)
            hue, sat, val = flowers[first]
            hue += rng.uniform(-0.015, 0.015)
            sat = np.clip(sat * rng.uniform(0.8, 1.15), 0, 1)
            val *= rng.uniform(0.85, 1.0)
            if first == SEED and season != "summer":
                sat, val = sat * 0.6, val * 0.9
            px[:, c] = colorsys.hsv_to_rgb(hue, sat, val)
            continue
        dry = c >= STRAW or season == "winter"  # in winter every blade is dead straw
        band = c // 8
        hue = rng.uniform(0.11, 0.14) if dry else rng.uniform(0.2, 0.29) - 0.03 * (1 - tint) + 0.03 * (band == 2)
        sat = rng.uniform(0.35, 0.5) if dry else rng.uniform(0.5, 0.75) * (0.6 + 0.4 * tint)
        val = rng.uniform(0.5, 0.65) if dry else rng.uniform(0.34, 0.5) * (0.8 if band == 1 else 1.0)
        for y in range(h):
            t = y / (h - 1)
            px[y, c] = colorsys.hsv_to_rgb(hue - 0.02 * t, sat * (1 - 0.15 * t), val * (0.55 + 0.6 * t))
    # Rows bottom-up as Blender keeps them: v = 0 (the blade's base) is the PNG's bottom row.
    save_png(path, px[::-1])  # without Pillow, so it also runs inside Blender


# --------------------------------------------------------------------------- writing


def tuft_data(rng: np.random.Generator, tuft: Tuft) -> MeshData:
    """One tuft as MeshData (vertex st and normals)."""
    pts, uvs, nrm, counts, idx = tuft_mesh(rng, tuft)
    return MeshData(pts, counts, idx, uvs, nrm)


def by_name(*names: str) -> list[int]:
    """Indices into TUFTS."""
    return [NAMES.index(n) for n in names]


def blade_material(
    looks, out_dir: Path, *, season: str = "summer", seed: int = 0, name: str = "GrassBlades", tint: float | None = None
):
    """The blades' material: a colour texture written to ``<out_dir>/assets/grass_blades_<season>.png``,
    UsdPreviewSurface for any renderer and SimPBR passing light for RTX, tagged leaf grass."""
    from ..looks import Tex

    if (have := looks.get(name)) is not None:
        return have
    rel = f"./assets/grass_blades_{season}.png"
    (Path(out_dir) / "assets").mkdir(parents=True, exist_ok=True)
    texture(Path(out_dir) / rel, season, np.random.default_rng(seed), tint)
    inputs = {
        "diffuse_texture": Tex(rel),
        "diffuse_tint": (1.9, 1.9, 1.9),
        "reflection_roughness_constant": 0.6,
        "enable_transmission": True,
        "opacity_ratio": 0.5,
        "opacity_multiplier": 1.4,
    }
    return looks.mdl(
        name,
        "SimPBR.mdl",
        inputs=inputs,
        fallback=dict(diffuse=rel, rough=0.55, wrap="clamp"),
        tag="dead_leaf_grass" if season == "winter" else "leaf_grass",
    )


def write_grass(
    stage, path: str, looks, out_dir: Path, positions: np.ndarray, normals: np.ndarray, yaw: np.ndarray,
    scale: np.ndarray, proto: np.ndarray, *, season: str = "summer", seed: int = 0, lean: float = 0.35,
    tufts: list[Tuft] | None = None, tint: float | None = None,
):  # fmt: skip
    """A PointInstancer of grass tufts at `path`: every kind in `tufts` (default TUFTS) as a
    prototype, `proto` indexing them; yaw in radians; tufts lean `lean` of the way onto `normals`."""
    from .. import usd

    tufts = tufts or TUFTS
    mat = blade_material(looks, out_dir, season=season, seed=seed, tint=tint)
    rng = np.random.default_rng(seed)
    protos = [
        usd.mesh_prototype(stage, path, t.name, tuft_data(rng, t), material=mat, double_sided=True) for t in tufts
    ]
    return usd.write_instancer(
        stage,
        path,
        protos,
        positions,
        orientations=usd.quat.on_slope(normals, yaw, lean),
        scales=scale,
        proto_indices=proto,
        doc=f"{len(positions)} grass tufts instanced from {len(tufts)} prototypes.",
    )
