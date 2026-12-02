"""Lab and workshop fittings from simple solids: T-slot aluminium extrusion and frames built of it,
linear rails on granite blocks, benches, shelving carts, notice boards, roller-door cabinets,
louvred vents, wall trunking, optical posts with a sphere on top, globe lights, ceiling signs,
rotary stages and a studio cove. Each function adds its pieces to a `Parts` in named groups
(`ALUMINIUM`, `STEEL`, ...); `materials` makes the look each group has by default (`LOOKS`: an
NVIDIA material, a plain colour for other renderers, what a lidar reads), and a scene may bind its
own instead.

    p = Parts()
    labkit.tslot_frame(p, (0, 0, 0), (0.5, 0.5, 1.6), shelves=(0.3, 0.9))
    labkit.linear_rail(p, (-2, 0, 0.62), (2, 0.5, 0.62), carriage=0.4)
    write_mesh(stage, "/World/Rig", p.mesh(), materials=labkit.materials(Looks(stage), p.names))

Z up, metres; positions are of a thing's footprint middle on the floor unless said otherwise.
numpy only (runs in Blender's Python).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .. import config
from .parts import Parts, rot_z

ALUMINIUM, STEEL, BLACK, GRANITE, WHITE, GREY = "Aluminium", "Steel", "BlackSteel", "Granite", "WhitePaint", "GreyPaint"
CAP, FELT, WOOD, PLASTIC, GLOW, SIGN, LAMINATE = (
    "EndCap",
    "BlueFelt",
    "Wood",
    "BlackPlastic",
    "Glow",
    "Sign",
    "Laminate",
)
PAPER, SCREEN, FABRIC = "WhitePaper", "Screen", "BlackFabric"

#: Each group's default look: an NVIDIA material (vMaterials or Base Materials, relative to its
#: pack, and the material in the file), the colour and roughness other renderers show, and what
#: RTX's lidar reads (base, coating). "Glow" and "Sign" also give off light.
LOOKS = {
    ALUMINIUM: dict(mdl=("vmaterials", "Metal/Aluminum_Brushed.mdl", "Aluminum_Brushed"), colour=(0.78, 0.79, 0.8), rough=0.35, metal=1.0, tag=("aluminum", "none")),
    STEEL: dict(colour=(0.6, 0.6, 0.62), rough=0.3, metal=1.0, tag=("steel", "none")),
    BLACK: dict(colour=(0.03, 0.03, 0.035), rough=0.45, tag=("steel", "paint")),
    GRANITE: dict(mdl=("base_materials", "Stone/Granite_Light.mdl", "Granite_Light"), colour=(0.3, 0.3, 0.3), rough=0.6, tag=("stone", "none")),
    "GraniteBrown": dict(mdl=("base_materials", "Stone/Granite_Dark.mdl", "Granite_Dark"), colour=(0.22, 0.17, 0.13), rough=0.5, tag=("stone", "none")),
    WHITE: dict(colour=(0.86, 0.86, 0.84), rough=0.7, tag=("steel", "paint")),
    GREY: dict(colour=(0.38, 0.39, 0.4), rough=0.55, tag=("steel", "paint")),
    CAP: dict(colour=(0.12, 0.12, 0.13), rough=0.6, tag=("plastic", "none")),
    FELT: dict(colour=(0.05, 0.16, 0.55), rough=0.95, tag=("fabric", "none")),
    WOOD: dict(mdl=("base_materials", "Wood/Birch.mdl", "Birch"), colour=(0.72, 0.6, 0.44), rough=0.6, tag=("wood", "none")),
    LAMINATE: dict(colour=(0.88, 0.87, 0.83), rough=0.4, tag=("wood", "paint")),
    PLASTIC: dict(colour=(0.025, 0.025, 0.028), rough=0.5, tag=("plastic", "none")),
    PAPER: dict(colour=(0.9, 0.9, 0.88), rough=0.8, tag=("paper", "none")),
    SCREEN: dict(colour=(0.012, 0.012, 0.014), rough=0.06, tag=("plastic", "clearcoat")),
    "ScuffedMetal": dict(texset="envirogen_scuffed_metal", tile=2.0, colour=(1.0, 1.0, 1.0), rough=0.45, metal=0.6, tag=("steel", "none")),
    "Concrete": dict(colour=(0.2, 0.2, 0.2), rough=0.5, tag=("concrete", "none")),
    "BoneWhite": dict(colour=(0.87, 0.85, 0.79), rough=0.8, tag=("concrete", "paint")),  # off-white wall paint
    "EpoxyFloor": dict(colour=(0.07, 0.07, 0.075), rough=0.35, tag=("concrete", "paint")),  # a dark painted floor
    "BluePlastic": dict(colour=(0.1, 0.4, 0.82), rough=0.45, tag=("plastic", "none")),
    "YellowPlastic": dict(colour=(0.85, 0.62, 0.02), rough=0.45, tag=("plastic", "none")),
    "RedPlastic": dict(colour=(0.7, 0.05, 0.04), rough=0.4, tag=("plastic", "none")),
    "WhiteCard": dict(colour=(0.86, 0.86, 0.84), rough=0.8, tag=("cardboard", "paint")),
    "Corrugated": dict(colour=(0.42, 0.3, 0.19), rough=0.9, tag=("cardboard", "none")),
    "Card": dict(colour=(0.8, 0.8, 0.77), rough=0.85, tag=("cardboard", "none")),
    "Tape": dict(colour=(0.62, 0.6, 0.52), rough=0.25, tag=("plastic", "none")),  # clear packing tape, over card
    "Copper": dict(colour=(0.72, 0.42, 0.27), rough=0.3, metal=1.0, tag=("bronze", "none")),
    "BluePaint": dict(colour=(0.06, 0.12, 0.35), rough=0.5, tag=("iron", "paint")),
    FABRIC: dict(colour=(0.015, 0.015, 0.017), rough=0.95, tag=("fabric", "none")),
    GLOW: dict(colour=(0.95, 0.95, 0.92), rough=0.6, glow=(1.0, 0.97, 0.92), tag=("plastic", "none", "emissive")),
    SIGN: dict(colour=(0.0, 0.59, 0.27), rough=0.4, glow=(0.0, 1.0, 0.45), tag=("plastic", "none", "emissive")),
}  # fmt: skip


def materials(looks, groups, *, overrides: dict | None = None, glow: float = 600.0) -> dict:
    """The materials for `groups` (those `LOOKS` knows), made once each in `looks` (a
    `envirogen.looks.Looks`), named for the group; `overrides` (group: material) stand instead.
    Glowing groups give off `glow` nits of their colour (RTX, and as the preview's emissiveColor)."""
    from ..usd.tags import nonvisual

    out = dict(overrides or {})
    for g in groups:
        if g in out or g not in LOOKS:
            continue
        spec = LOOKS[g]
        fallback = dict(colour=spec["colour"], rough=spec["rough"], metal=spec.get("metal", 0.0))
        base, coating, *attrs = spec["tag"]
        mdl = spec.get("mdl")
        if "texset" in spec:  # a texture set (generated or fetched), linked into the build
            m = looks.preview(g, texset=spec["texset"], tile=spec.get("tile", 1.0), colour=spec["colour"],
                              rough=spec["rough"], metal=spec.get("metal", 0.0))  # fmt: skip
        elif mdl and (config.path(mdl[0]) / mdl[1]).exists():
            pack, file, sub = mdl
            m = looks.mdl(g, str(config.path(pack) / file), sub_id=sub, fallback=fallback)
        elif "glow" in spec:
            m = looks.omnipbr(
                g, inputs={"diffuse_color_constant": tuple(spec["colour"]), "enable_emission": True,
                           "emissive_color": tuple(spec["glow"]), "emissive_intensity": float(glow),
                           "reflection_roughness_constant": float(spec["rough"])},
                fallback={**fallback, "emissive": tuple(float(glow) * c for c in spec["glow"])},  # lit elsewhere too
            )  # fmt: skip
        else:
            m = looks.omnipbr(
                g, inputs={"diffuse_color_constant": tuple(spec["colour"]), "reflection_roughness_constant":
                           float(spec["rough"]), "metallic_constant": float(spec.get("metal", 0.0))},
                fallback=fallback,
            )  # fmt: skip
        nonvisual(m.GetPrim(), base, coating, tuple(attrs) or ("none",))
        out[g] = m
    return out


# --- T-slot extrusion ------------------------------------------------------------------------------


def tslot_profile(size: float = 0.045, slot: float = 0.24, lip: float = 0.1, depth: float = 0.3, flare: float = 0.5,
                  chamfer: float = 0.06) -> np.ndarray:  # fmt: skip
    """The outline of a square T-slot bar `size` across, as Vention's 45 mm (anticlockwise, [k, 2]):
    in the middle of each face a slot `slot` of the face wide at its mouth, behind lips `lip` of it
    thick, opening out to `flare` of it wide and `depth` of it deep; the corners chamfered."""
    h = size / 2
    w, f, c = size * slot / 2, size * flare / 2, size * chamfer
    t, d = -h + size * lip, -h + size * depth
    side = [(-h + c, -h), (-w, -h), (-w, t), (-f, t), (-f, d), (f, d), (f, t), (w, t), (w, -h), (h - c, -h)]
    out = []
    for k in range(4):  # each face is the bottom one turned a quarter
        co, si = math.cos(k * math.pi / 2), math.sin(k * math.pi / 2)
        out += [(co * x - si * y, si * x + co * y) for x, y in side]
    return np.array(out)


def tslot_end(size: float = 0.045, slot: float = 0.24, lip: float = 0.1, depth: float = 0.3, flare: float = 0.5,
              chamfer: float = 0.06) -> list[np.ndarray]:  # fmt: skip
    """`tslot_profile`'s end face as convex pieces (a concave outline does not make a sound face):
    the core, and round each slot its lips, the metal beside the cavity and the chamfered corner."""
    h = size / 2
    w, f, c = size * slot / 2, size * flare / 2, size * chamfer
    t, d = -h + size * lip, -h + size * depth
    rect = lambda x0, y0, x1, y1: [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]  # noqa: E731
    pieces = [rect(-(h - size * depth), -(h - size * depth), h - size * depth, h - size * depth)]
    face = [
        rect(-h + c, -h, -w, t),
        rect(w, -h, h - c, t),  # the lips
        rect(-h, t, -f, d),
        rect(f, t, h, d),  # beside the cavity, to the core
        [(-h + c, -h), (-h + c, t), (-h, t), (-h, -h + c)],  # the chamfered corner
    ]
    for k in range(4):
        co, si = math.cos(k * math.pi / 2), math.sin(k * math.pi / 2)
        pieces += [[(co * x - si * y, si * x + co * y) for x, y in poly] for poly in face]
    return [np.array(piece) for piece in pieces]


def extrusion(p: Parts, a, b, *, size: float = 0.045, group: str = ALUMINIUM) -> None:
    """A T-slot bar (Vention's 45 mm profile) from a to b (its centre line), its ends open."""
    p.extrude(a, b, tslot_profile(size), cap=tslot_end(size), group=group)


def tslot_frame(
    p: Parts, at, size, *, bar: float = 0.045, shelves: tuple[float, ...] = (), feet: bool = True, yaw: float = 0.0,
    top: str | None = None, shelf_group: str = BLACK, group: str = ALUMINIUM,
) -> None:  # fmt: skip
    """A box frame of T-slot bar standing on the floor at `at`, `size` (x, y, z) outside: four
    posts, rails round the top and at each height in `shelves` (with a plate across in
    `shelf_group`), levelling feet, and a plate on top in group `top` if given; the bars in `group`
    (black steel for a painted frame)."""
    x0, y0 = np.asarray(at, float)[:2]
    z0 = float(np.asarray(at, float)[2]) if len(at) > 2 else 0.0
    sx, sy, sz = size
    R = rot_z(yaw)
    foot = 0.03 if feet else 0.0

    def w(x, y, z):  # frame coordinates (middle of the footprint) to world
        return np.array([x0, y0, z0]) + R @ np.array([x, y, z])

    hx, hy, hb = sx / 2 - bar / 2, sy / 2 - bar / 2, bar / 2
    for cx in (-hx, hx):
        for cy in (-hy, hy):
            extrusion(p, w(cx, cy, foot), w(cx, cy, sz), size=bar, group=group)
            if feet:
                p.cylinder(w(cx, cy, 0.0), w(cx, cy, 0.012), 0.022, group=BLACK, sides=16)
                p.cylinder(w(cx, cy, 0.012), w(cx, cy, foot), 0.006, group=STEEL, sides=8)
    for z in (foot + hb, *shelves, sz - hb):
        for cy in (-hy, hy):
            extrusion(p, w(-hx + hb, cy, z), w(hx - hb, cy, z), size=bar, group=group)
        for cx in (-hx, hx):
            extrusion(p, w(cx, -hy + hb, z), w(cx, hy - hb, z), size=bar, group=group)
    for z in shelves:
        p.box(w(0, 0, z + hb + 0.003), (sx - bar, sy - bar, 0.006), yaw, group=shelf_group)
    if top:
        p.box(w(0, 0, sz + 0.009), (sx, sy, 0.018), yaw, group=top)


# --- rails, posts, stages ----------------------------------------------------------------------------


def granite_block(p: Parts, at, size=(0.45, 0.35, 0.55), *, yaw: float = 0.0, group: str = GRANITE) -> None:
    """A granite block standing on the floor at `at`, chamfered a little."""
    x, y = at[:2]
    sx, sy, sz = size
    p.box((x, y, sz / 2 - 0.005), (sx, sy, sz - 0.01), yaw, group=group)
    p.box((x, y, sz - 0.005), (sx - 0.01, sy - 0.01, 0.01), yaw, group=group)


def linear_rail(
    p: Parts, a, b, *, width: float = 0.14, beam: float = 0.16, beam_width: float = 0.2, carriage: float | None = 0.5,
    blocks: int = 0, block_size=(0.32, 0.3), beam_group: str = "GraniteBrown", block_group: str = GRANITE,
) -> None:  # fmt: skip
    """A long linear axis from a to b (the top of the beam it lies on, a and b the ends' middles):
    a wide aluminium axis profile (grooved along its sides) on a stone beam `beam` deep, end
    plates, and a carriage plate `carriage` of the way along (None: none). With `blocks`, stone
    blocks under the beam to the floor, evenly along."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    L = float(np.linalg.norm(d))
    u = d / L
    yaw = math.atan2(u[1], u[0])
    up = np.array([0, 0, 1.0])
    p.box_between(a - up * beam / 2, b - up * beam / 2, beam_width, beam, group=beam_group)
    h, w = 0.055, width / 2
    profile = [(-w, 0.0), (w, 0.0), (w, h * 0.35), (w - 0.006, h * 0.4), (w - 0.006, h * 0.6), (w, h * 0.65),
               (w, h), (-w, h), (-w, h * 0.65), (-w + 0.006, h * 0.6), (-w + 0.006, h * 0.4), (-w, h * 0.35)]  # fmt: skip
    p.extrude(a, b, profile, group=ALUMINIUM, cap_group=BLACK)
    for end in (a, b):
        p.box(end + up * (h / 2 + 0.01), (0.02, width + 0.02, h + 0.02), yaw, group=BLACK)
    if carriage is not None:
        c = a + d * carriage
        p.box(c + up * (h + 0.012), (0.24, width + 0.03, 0.024), yaw, group=ALUMINIUM)
        p.box(c + up * (h + 0.035), (0.2, width - 0.01, 0.022), yaw, group=BLACK)
    for k in range(blocks):
        at = a + d * (k + 0.5) / blocks
        granite_block(p, at, (*block_size, float(at[2]) - beam), yaw=yaw, group=block_group)


def optical_post(p: Parts, base, height: float, *, radius: float = 0.00635, plate: float = 0.06) -> np.ndarray:
    """A half-inch optical post `height` tall on a black base plate at `base`; returns its top."""
    base = np.asarray(base, float)
    p.box(base + (0, 0, 0.005), (plate, plate, 0.01), group=BLACK)
    p.cylinder(base + (0, 0, 0.01), base + (0, 0, 0.05), radius * 1.6, group=BLACK, sides=16)
    top = base + (0, 0, height)
    p.cylinder(base + (0, 0, 0.05), top, radius, group=STEEL, sides=16)
    return top


def sphere_target(p: Parts, base, height: float, radius: float = 0.07, *, group: str = PAPER) -> None:
    """A matte white calibration sphere on an optical post, its middle `height` above `base`."""
    top = optical_post(p, base, height - radius * 0.9)
    p.sphere(top + (0, 0, radius * 0.9), radius, group=group, rings=16, sides=32)


def wall_sphere(p: Parts, wall_point, normal, radius: float = 0.1, *, plate=(0.12, 0.17), hazard: bool = True,
                pipe_from=None) -> None:  # fmt: skip
    """A white sphere held on a wall: an aluminium plate screwed flat to the wall at `wall_point`
    (its middle; `normal` out of the wall), a clamp block standing out from its lower half, a short
    post up from the clamp and the sphere on it, just clear of the wall; under the clamp a block
    wrapped in yellow and black hazard tape (`hazard`), and a copper pipe run in from `pipe_from`."""
    w, n = np.asarray(wall_point, float), np.asarray(normal, float) / np.linalg.norm(normal)
    up = np.array([0.0, 0.0, 1.0])
    yaw = math.atan2(n[1], n[0]) + math.pi / 2  # a box's -y towards `normal`
    side = rot_z(yaw) @ np.array([1.0, 0.0, 0.0])
    p.box(w + n * 0.003, (plate[0], 0.006, plate[1]), yaw, group=ALUMINIUM)
    for sx in (-1, 1):
        for sz in (-1, 1):
            screw = w + n * 0.006 + side * sx * (plate[0] / 2 - 0.012) + up * sz * (plate[1] / 2 - 0.012)
            p.cylinder(screw, screw + n * 0.003, 0.004, group=STEEL, sides=8)
    reach = radius + 0.01  # out from the wall: the sphere clears it
    clamp = w + n * (0.006 + reach / 2) - up * plate[1] * 0.2
    p.box(clamp, (0.07, reach, 0.04), yaw, group=ALUMINIUM)
    post = w + n * (0.006 + reach - 0.02) - up * plate[1] * 0.2 + up * 0.02
    p.cylinder(post, post + up * 0.06, 0.008, group=STEEL, sides=12)
    p.sphere(post + up * (0.06 + radius * 0.95), radius, group=PAPER, rings=16, sides=32)
    if hazard:
        block = clamp - up * 0.05 + n * 0.005
        for k in range(4):  # bands of tape, yellow and black, round a small block
            p.box(block + up * (k - 1.5) * 0.013, (0.052, reach * 0.8 + 0.002, 0.013), yaw,
                  group="YellowPlastic" if k % 2 == 0 else BLACK)  # fmt: skip
    if pipe_from is not None:
        p.tube([np.asarray(pipe_from, float), clamp + side * 0.035], 0.008, group="Copper", sides=12)


def pillow_block(p: Parts, at, *, shaft: float = 0.025, yaw: float = 0.0, group: str = "BluePaint") -> None:
    """A pillow-block bearing standing at `at` (its foot's middle), its bore along x before `yaw`:
    a cast base with two bolt bosses, a round housing on it, a steel shaft through."""
    R = rot_z(yaw)
    o = np.asarray(at, float)
    h = shaft * 2.2  # the bore's height above the foot

    def w(x, y, z):
        return o + R @ np.array([x, y, z])

    p.box(w(0, 0, shaft * 0.35), (shaft * 1.6, shaft * 6.0, shaft * 0.7), yaw, group=group)
    for s in (-1, 1):
        p.cylinder(
            w(0, s * shaft * 2.4, shaft * 0.7), w(0, s * shaft * 2.4, shaft * 0.95), shaft * 0.4, group=STEEL, sides=6
        )
    p.box(w(0, 0, h * 0.6), (shaft * 1.6, shaft * 2.6, h * 0.8), yaw, group=group)
    p.cylinder(w(-shaft * 0.8, 0, h), w(shaft * 0.8, 0, h), shaft * 1.4, group=group, sides=24)
    p.cylinder(w(-shaft * 2.5, 0, h), w(shaft * 2.5, 0, h), shaft / 2, group=STEEL, sides=16)


def rotary_stage(p: Parts, at, *, radius: float = 0.1, height: float = 0.06, plate: float | None = None) -> None:
    """A motorised rotary stage: a black drum `radius` on `at` (its foot), a steel top, and a
    square top plate `plate` across if given."""
    at = np.asarray(at, float)
    p.cylinder(at, at + (0, 0, height), radius, group=BLACK, sides=32)
    p.cylinder(at + (0, 0, height), at + (0, 0, height + 0.012), radius * 0.85, group=STEEL, sides=32)
    if plate:
        p.box(at + (0, 0, height + 0.018), (plate, plate, 0.012), group=ALUMINIUM)


# --- furniture -------------------------------------------------------------------------------------


def bench(p: Parts, at, size=(1.6, 0.8, 0.9), *, yaw: float = 0.0, top: str = LAMINATE, frame: str = WOOD,
          shelf: bool = True) -> None:  # fmt: skip
    """A work bench at `at`: a top in `top`, square legs and rails in `frame`, a shelf low down."""
    x, y = at[:2]
    sx, sy, sz = size
    R = rot_z(yaw)
    leg = 0.05

    def w(px, py, pz):
        return np.array([x, y, 0.0]) + R @ np.array([px, py, pz])

    p.box(w(0, 0, sz - 0.015), (sx, sy, 0.03), yaw, group=top)
    hx, hy = sx / 2 - leg, sy / 2 - leg
    for cx in (-hx, hx):
        for cy in (-hy, hy):
            p.box(w(cx, cy, (sz - 0.03) / 2), (leg, leg, sz - 0.03), yaw, group=frame)
    for z in (sz - 0.08, 0.12):
        for cy in (-hy, hy):
            p.box(w(0, cy, z), (2 * hx - leg, 0.025, 0.07), yaw, group=frame)
    if shelf:
        p.box(w(0, 0, 0.17), (2 * hx, 2 * hy, 0.02), yaw, group=frame)


def notice_board(
    p: Parts, at, *, width: float = 0.9, height: float = 1.8, yaw: float = 0.0, lift: float = 0.12,
    lean: float = 0.0, feet: bool = True,
) -> None:  # fmt: skip
    """A free-standing notice board: felt in an aluminium edge, `lift` above the floor on two feet
    (or, without `feet`, its bottom edge on the floor at `at`), facing -y before `yaw`, its top
    tipped back (towards +y before `yaw`) by `lean` radians, as when leant against something."""
    c, s_ = math.cos(-lean), math.sin(-lean)
    M = rot_z(yaw) @ np.array([[1.0, 0, 0], [0, c, -s_], [0, s_, c]])  # lean about its foot, then turn
    x, y = at[:2]
    base = lift if feet else 0.0

    def w(px, py, pz):
        return np.array([x, y, 0.0]) + M @ np.array([px, py, pz])

    zc = base + height / 2
    p.box(w(0, 0, zc), (width - 0.03, 0.025, height - 0.03), rot=M, group=FELT)
    for sx in (-1, 1):
        p.box(w(sx * (width / 2 - 0.0075), 0, zc), (0.015, 0.03, height), rot=M, group=ALUMINIUM)
        if feet:
            p.box(w(sx * (width / 2 - 0.1), 0, 0.012), (0.04, 0.45, 0.024), yaw, group=GREY)
            p.box(w(sx * (width / 2 - 0.1), 0, lift / 2 + 0.012), (0.03, 0.03, lift), yaw, group=GREY)
    for sz in (-1, 1):
        p.box(w(0, 0, zc + sz * (height / 2 - 0.0075)), (width, 0.03, 0.015), rot=M, group=ALUMINIUM)


def roller_cabinet(p: Parts, at, size=(0.8, 0.45, 2.0), *, yaw: float = 0.0, slats: float = 0.025) -> None:
    """A tall steel cabinet with a roller shutter front (facing +y before `yaw`), on the floor."""
    R = rot_z(yaw)
    x, y = at[:2]
    sx, sy, sz = size

    def w(px, py, pz):
        return np.array([x, y, 0.0]) + R @ np.array([px, py, pz])

    p.box(w(0, 0, sz / 2), size, yaw, group=GREY)
    n = int((sz - 0.15) / slats)
    for k in range(n):
        p.box(w(0, sy / 2 + 0.004, 0.08 + (k + 0.5) * slats), (sx - 0.08, 0.008, slats * 0.8), yaw, group=GREY)
    p.box(w(0, sy / 2 + 0.012, 0.11), (0.25, 0.02, 0.025), yaw, group=BLACK)  # its handle


def louvred_panel(
    p: Parts, centre, *, width: float = 0.35, height: float = 0.7, slots: int = 8, normal=(0, -1, 0)
) -> None:
    """A white louvred panel on a wall (its middle `centre`, facing `normal`): a frame round
    rounded-end slots, each dark inside."""
    n = np.asarray(normal, float)
    yaw = math.atan2(n[1], n[0]) + math.pi / 2  # the box's -y turned to face `normal`
    R = rot_z(yaw)
    c = np.asarray(centre, float)
    p.box(c, (width, 0.03, height), yaw, group=WHITE)
    step = height * 0.8 / slots
    for k in range(slots):
        z = -height * 0.4 + (k + 0.5) * step
        p.box(c + R @ np.array([0, -0.016, z]), (width * 0.6, 0.004, step * 0.45), yaw, group=BLACK)
        p.box(c + R @ np.array([0, -0.02, z + step * 0.25]), (width * 0.62, 0.01, step * 0.12), yaw, group=WHITE)


def taped_sheet(p: Parts, centre, *, normal=(0, -1, 0), width: float, height: float, thick: float = 0.004,
                tapes: int = 6, peeling: int = 1, group: str = "Card", seed: int = 0) -> None:  # fmt: skip
    """A sheet of card `width` by `height` (its middle `centre`, its face looking along `normal`,
    upright) with `tapes` strips of tape folded round its edges, over the front, round the edge
    and onto the back; `peeling` of them coming away from the front, curling off it."""
    rng = np.random.default_rng(seed)
    c, n = np.asarray(centre, float), np.asarray(normal, float) / np.linalg.norm(normal)
    yaw = math.atan2(n[1], n[0]) + math.pi / 2
    side, up = rot_z(yaw) @ np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
    p.box(c, (width, thick, height), yaw, group=group)

    def two_sided(corners) -> None:  # tape is thin: seen from either side
        p.quad(corners, group="Tape")
        p.quad(corners[::-1], group="Tape")

    edges = [
        (up, side, height / 2, width),
        (-up, side, height / 2, width),
        (side, up, width / 2, height),
        (-side, up, width / 2, height),
    ]
    face, back = n * (thick / 2 + 0.0006), -n * (thick / 2 + 0.0006)
    for k in range(tapes):
        out, along, half, span = edges[rng.integers(0, 4)]
        at = c + out * half + along * rng.uniform(-0.38, 0.38) * span
        w = rng.uniform(0.04, 0.05) / 2  # tape 40 to 50 mm wide
        front, rear = rng.uniform(0.04, 0.08), rng.uniform(0.02, 0.04)
        lift = n * rng.uniform(0.015, 0.035) if k < peeling else np.zeros(3)  # coming away at its free end
        two_sided([at - out * front + along * w + face + lift, at - out * front - along * w + face + lift,
                   at - along * w + face, at + along * w + face])  # over the front  # fmt: skip
        two_sided([at + along * w + face + out * 0.0006, at - along * w + face + out * 0.0006,
                   at - along * w + back + out * 0.0006, at + along * w + back + out * 0.0006])  # round the edge  # fmt: skip
        two_sided([at + along * w + back, at - along * w + back, at - out * rear - along * w + back,
                   at - out * rear + along * w + back])  # onto the back  # fmt: skip


def slot_board(p: Parts, centre, *, normal=(0, -1, 0), width: float = 0.32, height: float = 0.6, slots: int = 10,
               smallest: float = 0.002, largest: float = 0.065, length: float = 0.6, fill: float = 0.85,
               thick: float = 0.015, stand_off: float = 0.02, group: str = WHITE, card=None, skirts: bool = True,
               rows=None, seed: int = 0) -> None:  # fmt: skip
    """A slit target: a board `width` by `height` (its middle `centre`, facing `normal`) with
    `slots` round-ended slots cut through it, each taller than the one above, from `smallest` at
    the top to `largest` at the bottom, `length` of the board's width long, spread down `fill` of
    its height (the gaps growing with the slots); `thick` thick, held `stand_off` out from an
    aluminium backing plate, or with `card` from a sheet of card `card` bigger all round, taped at
    its edges (`taped_sheet`; one margin, or (left, right, bottom, top)), by aluminium skirts down
    its left and right sides (`skirts`), else by stand-offs. `rows` gives the slots exactly instead:
    (middle, height, left end, right end) each, metres from the board's middle (across, up). One clean mesh: its front and back, the slots' walls, its edge; the slots are
    holes, what is behind shows through them."""
    c, n = np.asarray(centre, float), np.asarray(normal, float) / np.linalg.norm(normal)
    yaw = math.atan2(n[1], n[0]) + math.pi / 2  # the board's +x across it, seen from the front
    side, up = rot_z(yaw) @ np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
    half_w = width / 2
    if rows is None:
        sizes = smallest * (largest / smallest) ** (np.arange(slots) / max(slots - 1, 1))
        spare = fill * height - sizes.sum()
        gaps = (0.01 + sizes[:-1]) * spare / (0.01 + sizes[:-1]).sum()  # gaps grow with the slots
        made, v = [], fill * height / 2
        for k, h in enumerate(sizes):
            made.append((v - h / 2, h, -width * length / 2, width * length / 2))
            v -= h + (gaps[k] if k < len(gaps) else 0.0)
        rows = made
    rows = [(mid, h / 2, left, right) for mid, h, left, right in rows]  # (middle, half height, ends)
    front, back = c + n * (stand_off + thick), c + n * stand_off

    def at(plane, s, v):
        return plane + side * s + up * v

    def solid(v: float) -> list[tuple[float, float]]:  # the board across at height v: not slot
        for mid, r, left, right in rows:
            if abs(v - mid) < r:
                bulge = math.sqrt(max(r * r - (v - mid) ** 2, 0.0))  # round ends
                return [(-half_w, left + r - bulge), (right - r + bulge, half_w)]
        return [(-half_w, half_w)]

    ends = np.linspace(-math.pi / 2, math.pi / 2, 25)
    cuts = sorted({-height / 2, height / 2, *(mid + r * math.sin(a) for mid, r, _, _ in rows for a in ends)})
    for v0, v1 in zip(cuts[:-1], cuts[1:], strict=True):
        lo, hi = solid(v0 + 1e-7), solid(v1 - 1e-7)
        if len(lo) != len(hi):
            lo = hi = solid((v0 + v1) / 2)
        for (l0, r0), (l1, r1) in zip(lo, hi, strict=True):
            q = [(l0, v0), (r0, v0), (r1, v1), (l1, v1)]
            p.quad([at(front, s_, v_) for s_, v_ in q], group=group)
            p.quad([at(back, s_, v_) for s_, v_ in q[::-1]], group=group)

    def wall(outline) -> None:  # a loop through the board, seen from either side
        for (s0, v0), (s1, v1) in zip(outline, np.roll(outline, -1, axis=0), strict=True):
            q = [at(back, s0, v0), at(back, s1, v1), at(front, s1, v1), at(front, s0, v0)]
            p.quad(q, group=group)
            p.quad(q[::-1], group=group)

    wall(np.array([(-half_w, -height / 2), (half_w, -height / 2), (half_w, height / 2), (-half_w, height / 2)]))
    for mid, r, left_end, right_end in rows:
        a = np.linspace(-math.pi / 2, math.pi / 2, 25)
        right = np.c_[right_end - r + r * np.cos(a), mid + r * np.sin(a)]
        left = np.c_[left_end + r - r * np.cos(a), mid - r * np.sin(a)]
        wall(np.vstack([right, left]))
    if card is not None:
        ml, mr, mb, mt = (card,) * 4 if np.isscalar(card) else card
        middle = c + n * 0.003 + side * (mr - ml) / 2 + up * (mt - mb) / 2
        taped_sheet(p, middle, normal=n, width=width + ml + mr, height=height + mb + mt, seed=seed)
    else:
        p.box(c + n * 0.003, (width * 0.9, 0.006, height * 1.02), yaw, group=GREY)  # a backing plate, in shadow
    if skirts:  # an aluminium strip down each side, from the card to the board's front
        depth = stand_off + thick
        for sx in (-1, 1):
            p.box(
                c + side * sx * (half_w + 0.0012) + n * (depth / 2 + 0.003),
                (0.0024, depth, height),
                yaw,
                group=ALUMINIUM,
            )
        return
    for sx in (-1, 1):
        for sz in (-1, 1):
            foot = c + side * sx * width * 0.42 + up * sz * height * 0.46
            p.cylinder(foot + n * 0.005, foot + n * stand_off, 0.004, group=STEEL, sides=8)  # stand-offs


def trunking(p: Parts, a, b, *, width: float = 0.12, depth: float = 0.05) -> None:
    """White cable trunking along a wall from a to b (its middle line), `depth` out from the wall."""
    p.box_between(a, b, depth, width, group=WHITE)


# --- the ceiling ------------------------------------------------------------------------------------


def globe_light(p: Parts, ceiling, *, drop: float = 0.25, radius: float = 0.12, lit: bool = True) -> None:
    """A white glass globe hung `drop` below `ceiling` (the point on the ceiling) on a stem; glowing
    if `lit`."""
    c = np.asarray(ceiling, float)
    p.cylinder(c, c - (0, 0, 0.02), 0.05, group=WHITE, sides=24)
    p.cylinder(c - (0, 0, 0.02), c - (0, 0, drop - radius * 0.9), 0.008, group=STEEL, sides=10)
    p.sphere(c - (0, 0, drop), radius, group=GLOW if lit else WHITE, rings=16, sides=32)


def strip_light(p: Parts, a, b, *, width: float = 0.07, depth: float = 0.04, lit: bool = True) -> None:
    """A surface-mounted linear LED light under the ceiling from a to b (on the ceiling); its
    diffuser glowing if `lit`."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    p.box_between(a - (0, 0, depth / 2), b - (0, 0, depth / 2), width, depth, group=WHITE)
    u = (b - a) / np.linalg.norm(b - a)
    s = np.array([-u[1], u[0], 0.0]) * width * 0.4
    q = [
        a - s - (0, 0, depth + 0.001),
        b - s - (0, 0, depth + 0.001),
        b + s - (0, 0, depth + 0.001),
        a + s - (0, 0, depth + 0.001),
    ]
    p.quad(q, group=GLOW if lit else GREY)


def ceiling_sign(p: Parts, ceiling, *, width: float = 0.36, height: float = 0.14, yaw: float = 0.0, drop: float = 0.12,
                 down: bool = False) -> None:  # fmt: skip
    """An illuminated sign under `ceiling` (the point on the ceiling), its face in group `SIGN`
    with a picture over it whole. Hung on two stems, its two faces facing ±y before `yaw`; or with
    `down`, flat on the ceiling, its face looking down (the picture's top towards +y)."""
    c = np.asarray(ceiling, float)
    R = rot_z(yaw)
    hw, hh = width / 2, height / 2
    if down:
        p.box(c - (0, 0, 0.02), (width + 0.03, height + 0.03, 0.04), yaw, group=WHITE)
        z = -0.0405  # seen from below, its top towards +y, the viewer's right is -x
        p.picture([c + R @ np.array(k) for k in ((hw, -hh, z), (-hw, -hh, z), (-hw, hh, z), (hw, hh, z))], group=SIGN)
        return
    mid = c - (0, 0, drop + height / 2)
    p.box(mid, (width + 0.02, 0.03, height + 0.02), yaw, group=WHITE)
    for sx in (-1, 1):
        top = c + R @ np.array([sx * width * 0.35, 0, 0])
        p.cylinder(top, top - (0, 0, drop), 0.004, group=STEEL, sides=8)
    for sy in (-1, 1):  # seen from its own side, its right is -x (from +y) or +x (from -y)
        y = sy * 0.0155
        corners = [(hw * sy, y, -hh), (-hw * sy, y, -hh), (-hw * sy, y, hh), (hw * sy, y, hh)]
        p.picture([mid + R @ np.array(k) for k in corners], group=SIGN)


def cove(p: Parts, a, b, *, radius: float = 1.2, height: float = 2.6, flat: float = 0.8, steps: int = 16) -> None:
    """A studio cove (an infinity curve): a white sheet from `height` up the wall down a curve of
    `radius` into `flat` metres of floor, swept along the wall from a to b (on the floor at the
    wall's foot; the sheet curves out to the left of a→b)."""
    ang = np.linspace(0.0, math.pi / 2, steps)
    curve = [(radius - radius * math.cos(t), radius - radius * math.sin(t)) for t in ang]  # wall to floor
    profile = [(0.0, height)] + [(u, v) for u, v in curve] + [(radius + flat, 0.0)]
    profile = [(across, up + 0.002) for across, up in profile]  # a hair above the floor
    p.sweep(np.array([a, b], float), profile[::-1], group=PAPER)


def sag(a, b, *, low: float, steps: int = 48) -> np.ndarray:
    """The curve a strip, rope or cable takes hung between `a` and `b` (a catenary), its lowest
    point `low` up (at most as high as either end): `steps` points from a to b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    run = float(np.hypot(*(b - a)[:2]))
    ha, hb = a[2] - low, b[2] - low
    if run < 1e-9 or min(ha, hb) < -1e-9:
        raise ValueError("sag: the ends must be apart and no lower than `low`")

    def span(c: float) -> float:  # the run a catenary of parameter c needs to drop ha and hb
        return c * (math.acosh(1 + max(ha, 0) / c) + math.acosh(1 + max(hb, 0) / c))

    lo, hi = 1e-4, 1e4
    for _ in range(200):  # span grows with c: bisect for the one that fits the run
        c = math.sqrt(lo * hi)
        lo, hi = (c, hi) if span(c) < run else (lo, c)
    s0 = c * math.acosh(1 + max(ha, 0) / c)  # how far along the lowest point is
    s = np.linspace(0.0, run, steps)
    out = a + np.outer(s / run, b - a)
    out[:, 2] = low + c * (np.cosh((s - s0) / c) - 1)
    return out


def hung_strip(p: Parts, a, b, *, width: float, low: float, steps: int = 48, group: str = PAPER) -> None:
    """A strip (backdrop paper off a roll, a banner) `width` wide hung from `a` to `b` (the middles
    of its ends), sagging to `low` (`sag`), level across its width."""
    line = sag(a, b, low=low, steps=steps)
    ahead = (line[-1] - line[0]) * (1, 1, 0)
    ahead /= np.linalg.norm(ahead)
    across = np.array([-ahead[1], ahead[0], 0.0]) * width / 2
    for q, r in zip(line[:-1], line[1:], strict=True):
        p.quad([q - across, r - across, r + across, q + across], group=group)


# --- office and clutter ------------------------------------------------------------------------------


def monitor(p: Parts, at, *, yaw: float = 0.0, width: float = 0.5, height: float = 0.32, lift: float = 0.1) -> None:
    """An office monitor, switched off, standing at `at` (its foot's middle) and facing -y before
    `yaw`: a black bezel round a dark screen, a neck behind it, a square foot."""
    R = rot_z(yaw)
    o = np.asarray(at, float)

    def w(x, y, z):
        return o + R @ np.array([x, y, z])

    zc = lift + height / 2
    p.box(w(0, 0, zc), (width, 0.025, height), yaw, group=PLASTIC)
    p.quad([w(-width / 2 + 0.015, -0.0126, zc - height / 2 + 0.02), w(width / 2 - 0.015, -0.0126, zc - height / 2 + 0.02),
            w(width / 2 - 0.015, -0.0126, zc + height / 2 - 0.015), w(-width / 2 + 0.015, -0.0126, zc + height / 2 - 0.015)],
           group=SCREEN)  # fmt: skip
    p.box(w(0, 0.04, zc - 0.02), (width * 0.4, 0.04, height * 0.5), yaw, group=PLASTIC)  # its back
    p.box(w(0, 0.07, (lift + zc) / 2), (0.06, 0.025, zc - lift + 0.05), yaw, group=PLASTIC)  # the neck
    p.box(w(0, 0.04, 0.008), (0.22, 0.2, 0.016), yaw, group=PLASTIC)  # the foot


def power_strip(p: Parts, at, *, yaw: float = 0.0, sockets: int = 4, colour: str = WHITE) -> None:
    """A European power strip lying at `at`: a white body, round sockets (each a dark recess with
    two pin holes) along it, a switch at one end; its lead leaves from the other end (-x)."""
    R = rot_z(yaw)
    o = np.asarray(at, float)
    pitch = 0.05
    L = sockets * pitch + 0.07
    p.box(o + (0, 0, 0.02), (L, 0.06, 0.04), yaw, group=colour)
    for k in range(sockets):
        c = o + R @ np.array([-L / 2 + 0.035 + (k + 0.5) * pitch, 0, 0.0401])
        p.disc(c, 0.019, sides=20, group=BLACK)
    p.box(o + R @ np.array([L / 2 - 0.02, 0, 0.042]), (0.018, 0.03, 0.008), yaw, group="RedPlastic")


def power_brick(p: Parts, at, *, yaw: float = 0.0, size=(0.15, 0.065, 0.035)) -> None:
    """A laptop power brick lying at `at`, black, a little rounded."""
    o = np.asarray(at, float)
    p.box(o + (0, 0, size[2] / 2), size, yaw, group=PLASTIC)
    p.box(o + (0, 0, size[2] + 0.001), (size[0] * 0.3, size[1] * 0.4, 0.002), yaw, group=WHITE)  # its label


# --- cables, let fall (envirogen.assets.rope) ------------------------------------------------------------


def drape(a, b, *, slack: float = 0.3, radius: float = 0.0045, step: float = 0.015, pin_b: bool = True, seed: int = 0,
          lift: float = 0.03) -> dict:  # fmt: skip
    """A cable's starting shape for `settle`, from a to b: `slack` longer than the straight line,
    bowed sideways (and a little up and down) at the line's height, at least `lift` off the floor,
    pinned at a (and at b, with `pin_b`). Let fall, it hangs where it can and lies where it reaches."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = float(np.linalg.norm(b - a))
    side = np.cross(b - a, [0, 0, 1.0])
    side = side / np.linalg.norm(side) if np.linalg.norm(side) > 1e-9 else np.array([1.0, 0, 0])
    bow = math.sqrt(max(slack, 0.0) * d * 4 * d) / math.pi * rng.choice((-1, 1))
    n = max(int(d * (1 + slack) / step), 12)
    t = np.linspace(0, 1, n)
    wave = (
        np.sin(np.pi * t)
        + rng.uniform(-0.35, 0.35) * np.sin(2 * np.pi * t)
        + rng.uniform(-0.2, 0.2) * np.sin(3 * np.pi * t)
    )
    path = a + (b - a) * t[:, None] + side * (bow * wave)[:, None]
    path[1:-1, 2] = np.maximum(path[1:-1, 2], lift)
    path[:, 2] = np.maximum(path[:, 2], radius)
    return {"points": path, "radius": radius, "pins": [0, n - 1] if pin_b else [0]}


def heap(centre, *, size: float = 0.35, strands: int = 4, radius: float = 0.0045, drop: float = 0.15, step: float = 0.012,
         seed: int = 0) -> list[dict]:  # fmt: skip
    """Loose loops of cable held `drop` above `centre` (on what it lies on), unpinned, for `settle`
    to let fall into a tangle: `strands` cables, each looping round a drifting middle in loops of
    uneven size, one above another, a tail running off each."""
    rng = np.random.default_rng(seed)
    c = np.asarray(centre, float)
    out = []
    for k in range(strands):
        turns = rng.uniform(2.0, 3.5)
        n = int(2 * np.pi * size * 0.3 * turns / step) + 40
        t = np.linspace(0, 1, n)
        angle = 2 * np.pi * turns * t + rng.uniform(0, 2 * np.pi)
        loop = size * (0.22 + 0.1 * np.sin(2 * np.pi * t * rng.uniform(1, 3) + rng.uniform(0, 6)))
        drift = np.cumsum(rng.normal(0, size * 0.01, (n, 2)), 0)
        xy = drift + np.c_[np.cos(angle), np.sin(angle) * rng.uniform(0.6, 1.0)] * loop[:, None]
        tail = np.linspace(0, 1, 30)[:, None]
        off = rng.uniform(0, 2 * np.pi)
        xy = np.vstack([xy, xy[-1] + tail * size * rng.uniform(0.8, 2.0) * (np.cos(off), np.sin(off))])
        z = c[2] + drop + k * 0.04 + 0.02 * np.sin(np.linspace(0, 12, len(xy)))
        out.append({"points": np.c_[c[:2] + xy, z], "radius": radius, "pins": []})
    return out


def settle(
    cables: list[dict], *, colliders=(), seconds: float = 3.0, collide: bool = True, cache: bool = True
) -> list[np.ndarray]:
    """Cables (`drape`, `heap`) let fall under gravity onto the floor (z = 0) and `colliders`
    ({centre, size, yaw}: boxes standing in for what they lie on), and on one another
    (`envirogen.assets.rope`). Returns each one's settled centre line. Kept (`envirogen.cache`):
    the same cables on the same things again come back at once."""
    import tempfile
    from pathlib import Path

    from . import rope

    def run() -> list[np.ndarray]:
        return rope.settle(cables, boxes=colliders, seconds=seconds, collide=collide)

    if not cache:
        return run()
    from ..cache import cache_key, cached

    plain = [[np.round(np.asarray(c["points"], float), 5).tolist(), float(c["radius"]), list(c.get("pins", []))]
             for c in cables]  # fmt: skip
    boxes = [[list(map(float, b["centre"])), list(map(float, b["size"])), float(b.get("yaw", 0.0))] for b in colliders]
    key = cache_key("rope", plain, boxes, seconds, collide, files=[rope.__file__])
    out = Path(tempfile.mkdtemp()) / "lines.npz"
    cached(key, {"lines": out}, lambda: np.savez(out, *run()))
    lines = np.load(out)
    return [lines[f"arr_{k}"] for k in range(len(cables))]


def cable_mesh(p: Parts, line, *, radius: float = 0.0045, group: str = PLASTIC, plugs: bool = True) -> None:
    """A settled centre line made a round cable (smoothed a little), a plug on each end if `plugs`."""
    path = np.asarray(line, float)
    for _ in range(2):  # Chaikin's corner cutting, keeping the ends
        q, r = path[:-1] * 0.75 + path[1:] * 0.25, path[:-1] * 0.25 + path[1:] * 0.75
        path = np.vstack([path[:1], np.stack([q, r], 1).reshape(-1, 3), path[-1:]])
    p.tube(path, radius, group=group, sides=8)
    if plugs:
        for end, inner in ((path[0], path[min(6, len(path) - 1)]), (path[-1], path[max(-7, -len(path))])):
            u = end - inner
            if np.linalg.norm(u) > 1e-9:
                u = u / np.linalg.norm(u)
                p.cylinder(end - u * 0.004, end + u * 0.03, radius * 2.4, group=group, sides=10)


#: What small clutter is made of, and how often: black and grey boxes mostly, now and then a bright one.
CLUTTER = ((PLASTIC, 5), (GREY, 3), (BLACK, 2), (WHITE, 2), ("YellowPlastic", 1), ("RedPlastic", 1), (ALUMINIUM, 1))


def clutter(p: Parts, centre, size, *, yaw: float = 0.0, count: int = 8, largest: float = 0.25, tall: float = 0.2,
            seed: int = 0, groups=CLUTTER, avoid=()) -> None:  # fmt: skip
    """Small things scattered over a surface `size` (x, y) about `centre` (on it), turned `yaw`:
    `count` boxes (small instruments, adaptors, tool boxes, packets), each at most `largest`
    across and `tall` high, most low and some upright, none on another nor in any of `avoid`
    (boxes (low corner, high corner), x y z: what already stands there, a keyboard, a monitor); in
    `groups`' colours, as often as they say. Fewer than `count` where there is no room."""
    rng = np.random.default_rng(seed)
    c = np.asarray(centre, float)
    R = rot_z(yaw)
    names, weights = zip(*groups, strict=True)
    weights = np.asarray(weights, float) / np.sum(weights)
    placed: list[tuple[float, float, float]] = []
    for _ in range(count * 20):
        if len(placed) == count:
            break
        sx, sy = rng.uniform(0.04, largest), rng.uniform(0.03, largest * 0.7)
        sz = rng.uniform(0.02, tall) if rng.random() < 0.3 else rng.uniform(0.015, tall * 0.35)
        x, y = (
            rng.uniform(-size[0] / 2 + sx / 2, size[0] / 2 - sx / 2),
            rng.uniform(-size[1] / 2 + sy / 2, size[1] / 2 - sy / 2),
        )
        reach = math.hypot(sx, sy) / 2
        if any(math.hypot(x - px, y - py) < reach + pr for px, py, pr in placed):
            continue
        at = c + R @ np.array([x, y, 0.0])
        if any(lo[0] - reach < at[0] < hi[0] + reach and lo[1] - reach < at[1] < hi[1] + reach
               and lo[2] < at[2] + sz and at[2] < hi[2] for lo, hi in avoid):  # fmt: skip
            continue
        placed.append((x, y, reach))
        turn = yaw + rng.uniform(-0.4, 0.4)
        p.box(c + R @ np.array([x, y, sz / 2]), (sx, sy, sz), turn, group=str(rng.choice(names, p=weights)))


def bin_liner(p: Parts, rim, radius: float, *, fold: float = 0.07, sag: float = 0.12, group: str = PLASTIC,
              seed: int = 0) -> None:  # fmt: skip
    """A bin bag in a round bin whose rim's middle is `rim` and radius `radius`: folded down over
    the rim outside it, `fold` deep, in loose creases, and sagging `sag` into the bin inside it."""
    rng = np.random.default_rng(seed)
    c = np.asarray(rim, float)
    n = 64
    a = np.linspace(0, 2 * np.pi, n + 1)
    creases = sum(rng.uniform(0.002, 0.006) * np.sin(k * a + rng.uniform(0, 6)) for k in (5, 9, 14, 23))
    hang = fold * (1 + 0.25 * np.sin(3 * a + rng.uniform(0, 6)))  # it hangs further down here and there

    def ring(r, z):
        return c + np.c_[np.cos(a) * r, np.sin(a) * r, z]

    lip = ring(radius + 0.004, np.full(n + 1, 0.006))
    outside = ring(radius + 0.008 + creases, -hang)
    inside = ring(radius - 0.006 - creases * 0.5, np.full(n + 1, -0.02))
    bottom = ring(radius * 0.55, np.full(n + 1, -sag)) + np.c_[rng.normal(0, 0.01, (n + 1, 2)), np.zeros(n + 1)]
    bottom[-1] = bottom[0]
    for upper, lower in ((lip, outside), (inside, lip), (bottom, inside)):
        for k in range(n):
            q = [upper[k], upper[k + 1], lower[k + 1], lower[k]]
            p.quad(q, group=group)
            p.quad(q[::-1], group=group)  # a bag is thin: seen from either side
    p.disc(c - (0, 0, sag), radius * 0.55, sides=n, group=group)


def raised_plate(p: Parts, at, size, *, base: float, yaw: float = 0.0, thick: float = 0.012, bolt: float = 0.006,
                 proud: float = 0.05, inset: float = 0.02, group: str = STEEL) -> None:  # fmt: skip
    """A flat plate (top at `at`, its middle; `size` x, y, turned `yaw`) held up off a surface at
    height `base` on a threaded bolt at each corner, `inset` in from its edges: a nut under the
    plate and over it, each bolt's end standing `proud` above it."""
    o = np.asarray(at, float)
    R = rot_z(yaw)
    p.box(o - (0, 0, thick / 2), (size[0], size[1], thick), yaw, group=group)
    for sx in (-1, 1):
        for sy in (-1, 1):
            c = o + R @ np.array([sx * (size[0] / 2 - inset), sy * (size[1] / 2 - inset), 0.0])
            foot = np.array([c[0], c[1], base])
            p.cylinder(foot, foot + (0, 0, o[2] - base + proud), bolt, group=STEEL, sides=10)
            for z in (o[2] - thick - 0.004, o[2] + 0.004, base + 0.004):  # nuts: under, over, at its foot
                p.cylinder((c[0], c[1], z - 0.004), (c[0], c[1], z + 0.004), bolt * 1.8, group=STEEL, sides=6)


def leaning_box(p: Parts, foot, size, *, yaw: float = 0.0, lean: float = 0.0, group: str = "WhiteCard") -> None:
    """A box `size` (x across its front, y deep, z tall) standing at `foot` (its foot's middle),
    turned `yaw`, and leaning `lean` radians over to its right (+x): its top that far over."""
    c, s_ = math.cos(lean), math.sin(lean)
    R = rot_z(yaw) @ np.array([[c, 0, s_], [0, 1.0, 0], [-s_, 0, c]])
    p.box(np.asarray(foot, float) + R @ np.array([0.0, 0.0, size[2] / 2]), size, rot=R, group=group)


def mailer_box(p: Parts, at, size, *, yaw: float = 0.0, group: str = "WhiteCard", edge: str = "Corrugated") -> None:
    """A die-cut postal box standing at `at` (its footprint's middle), `size` (x along its front,
    y deep, z tall), its front facing -y before `yaw`: a white card body, the lid's front edge
    rolled over along its top, the lid a little proud, and the brown corrugated card showing in
    `edge` where it folds (down the front's right-hand edge, at the tuck flaps' corners)."""
    o, R = np.asarray(at, float), rot_z(yaw)
    w, d, h = size

    def at_(x, y, z):
        return o + R @ np.array([x, y, z])

    p.box(at_(0, 0, h / 2 - 0.001), (w, d, h - 0.002), yaw, group=group)
    p.box(at_(0, 0.001, h - 0.002), (w + 0.002, d + 0.002, 0.004), yaw, group=group)  # the lid, a little proud
    p.cylinder(
        at_(-w / 2, -d / 2 + 0.006, h - 0.008), at_(w / 2, -d / 2 + 0.006, h - 0.008), 0.009, group=group, sides=12
    )
    p.box(at_(w / 2 - 0.0015, -d / 2 - 0.0005, h / 2), (0.003, 0.0012, h * 0.96), yaw, group=edge)  # the fold's edge
    for z in (0.012, h - 0.02):  # the tuck flaps' brown corners
        p.box(at_(w / 2 - 0.012, -d / 2 - 0.0007, z), (0.024, 0.0012, 0.02), yaw, group=edge)
    p.box(at_(w / 2 - 0.03, -d / 2 + 0.002, h + 0.0005), (0.06, 0.004, 0.002), yaw, group=edge)  # its edge at the lid


def ladder(p: Parts, foot, top, *, width: float = 0.45, rung: float = 0.28, group: str = ALUMINIUM) -> None:
    """An aluminium ladder leaning from `foot` (the middle of its feet) to `top`: two rails, rungs."""
    foot, top = np.asarray(foot, float), np.asarray(top, float)
    up = top - foot
    L = float(np.linalg.norm(up))
    side = np.cross(up, [0, 0, 1.0])
    side = side / max(np.linalg.norm(side), 1e-9) * width / 2
    rail = np.array([0, 0, 0.035])  # half the rail's depth: its lower edge, not its middle, on the floor
    for s in (-1, 1):
        p.box_between(foot + rail + s * side, top + s * side, 0.025, 0.07, group=group)
    for k in range(1, int(L / rung)):
        c = foot + up * (k * rung / L)
        p.cylinder(c - side, c + side, 0.014, group=group, sides=8)


def curtain(p: Parts, a, b, *, top: float, bottom: float, folds: float = 0.12, depth: float = 0.04,
            group: str = FABRIC) -> None:  # fmt: skip
    """A gathered curtain hanging from `top` to `bottom` between a and b (on the floor plan),
    pleated `folds` metres apart, `depth` deep."""
    a, b = np.asarray(a, float)[:2], np.asarray(b, float)[:2]
    L = float(np.linalg.norm(b - a))
    u = (b - a) / L
    n = np.array([-u[1], u[0]])
    s = np.linspace(0, L, max(int(L / folds * 6), 2))
    line = a + u * s[:, None] + n * (depth / 2 * np.sin(2 * np.pi * s / folds))[:, None]
    path = np.c_[line, np.full(len(s), (top + bottom) / 2)]
    p.ribbon(path, top - bottom, group=group)


# --- frames, boxes, a room ---------------------------------------------------------------------------------


def portal(p: Parts, centre, *, span: float, height: float, yaw: float = 0.0, base: float = 0.0,
           doubled: bool = True, overhang: float = 0.04) -> None:  # fmt: skip
    """A portal frame standing on `base` at `centre` (its middle): two T-slot posts `span` apart
    along `yaw` (radians from +x), `height` to the top of the crossbar joining them, which runs on
    `overhang` past each post. `doubled`: each post and the crossbar two bars side by side (45x90)."""
    c = np.array([*np.asarray(centre, float)[:2], base])
    u = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    v = np.array([-u[1], u[0], 0.0])
    beside = (-0.0225, 0.0225) if doubled else (0.0,)
    top = base + height - 0.0225
    for su in (-1, 1):
        for sv in beside:
            foot = c + su * span / 2 * u + sv * v  # on `base`
            extrusion(p, foot + (0, 0, 0.005), (foot[0], foot[1], top - 0.0225))
    for sv in beside:
        a, b = c - (span / 2 + overhang) * u + sv * v, c + (span / 2 + overhang) * u + sv * v
        extrusion(p, a + (0, 0, top - base), b + (0, 0, top - base))


def ceiling_hanger(p: Parts, a, b, *, ceiling: float, bottom: float, bars: tuple[float, ...] = (),
                   rail_from=None, rail_past: float = 0.15) -> None:  # fmt: skip
    """Things hung from the ceiling on T-slot: posts at a and b (on the floor plan) from `bottom` up
    to a rail along the ceiling (from `rail_from`, default a, to `rail_past` beyond b), and
    crossbars between the posts at the heights in `bars`."""
    a, b = np.asarray(a, float)[:2], np.asarray(b, float)[:2]
    d = (b - a) / max(np.linalg.norm(b - a), 1e-9)
    start = np.asarray(rail_from, float)[:2] if rail_from is not None else a
    for x, y in (a, b):
        extrusion(p, (x, y, bottom), (x, y, ceiling - 0.045))
    end = b + d * rail_past
    extrusion(p, (*start, ceiling - 0.0225), (*end, ceiling - 0.0225))
    for z in bars:
        extrusion(p, (*a, z), (*b, z))


def metal_box(p: Parts, centre, size, *, yaw: float = 0.0, group: str = "ScuffedMetal") -> None:
    """A sheet-metal box `size` (x, y, z) about `centre`, turned `yaw`: worn, scuffed, tape residue on it."""
    p.box(centre, size, yaw, group=group)


def camera_body(p: Parts, at, *, yaw: float = 0.0, size=(0.14, 0.16, 0.12), lens: float = 0.04) -> None:
    """A machine-vision camera: a black body about `at`, its lens looking along -y before `yaw`."""
    c = np.asarray(at, float)
    p.box(c, size, yaw, group=BLACK)
    out = rot_z(yaw) @ np.array([0.0, -1.0, 0.0])
    p.cylinder(c + out * size[1] / 2, c + out * (size[1] / 2 + lens * 1.8), lens, group=BLACK, sides=20)


@dataclass(frozen=True)
class Ceiling:
    """A ceiling's underside: rising (or level) along the room, from height `front[1]` at y =
    `front[0]` to `back[1]` at y = `back[0]`."""

    front: tuple[float, float]
    back: tuple[float, float]

    @classmethod
    def level(cls, height: float) -> Ceiling:
        return cls((0.0, height), (1.0, height))

    @property
    def slope(self) -> float:
        """Its rise per metre along y."""
        return (self.back[1] - self.front[1]) / (self.back[0] - self.front[0])

    def at(self, y: float) -> float:
        """Its height above y (on the floor plan)."""
        return self.front[1] + self.slope * (y - self.front[0])

    @property
    def plane(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """A point on it and its normal (downward-looking surfaces up: +z mostly), for casting onto."""
        return (0.0, self.front[0], self.front[1]), (0.0, -self.slope, 1.0)


def room(*, left: float, right: float, front: float, back: float, height: float | Ceiling, floor: str = "Concrete",
         walls: str = WHITE, ceiling: str = WHITE, thick: float = 0.2) -> dict[str, Parts]:  # fmt: skip
    """A room's shell, x from `left` to `right`, y from `front` to `back`, its ceiling `height` up
    (or a sloping `Ceiling`): {"Floor", "Walls", "Ceiling"}, each a `Parts` of slabs `thick`
    thick outside the room, in the groups named; the walls run up past the ceiling's highest."""
    c = height if isinstance(height, Ceiling) else Ceiling.level(height)
    top = max(c.at(front), c.at(back)) + thick
    w, d = right - left, back - front
    cx, cy = (left + right) / 2, (front + back) / 2
    out = {name: Parts(texel=2.0) for name in ("Floor", "Walls", "Ceiling")}
    out["Floor"].box((cx, cy, -thick / 2), (w + 2 * thick, d + 2 * thick, thick), group=floor)
    a = math.atan(c.slope)  # the ceiling slab, tilted to its slope, its underside on it
    R = np.array([[1.0, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    under = np.array([cx, cy, c.at(cy)])
    out["Ceiling"].box(under + R @ np.array([0, 0, thick / 2]), (w + 2 * thick, (d + 2 * thick) / math.cos(a), thick),
                       rot=R, group=ceiling)  # fmt: skip
    for centre, size in (
        ((left - thick / 2, cy, top / 2), (thick, d, top)), ((right + thick / 2, cy, top / 2), (thick, d, top)),
        ((cx, back + thick / 2, top / 2), (w + 2 * thick, thick, top)),
        ((cx, front - thick / 2, top / 2), (w + 2 * thick, thick, top)),
    ):  # fmt: skip
        out["Walls"].box(centre, size, group=walls)
    return out


# --- writing it ---------------------------------------------------------------------------------------------


def write(stage, path: str, p: Parts, looks, *, overrides: dict | None = None, cls: str | None = None,
          double_sided: bool = False, glow: float = 600.0):  # fmt: skip
    """`p` as a mesh at `path`, each group in its look (`materials`, `overrides` first, glowing
    groups `glow` nits), labelled `cls` for segmentation (UsdSemantics, taxonomy class)."""
    from ..usd.mesh import write_mesh
    from ..usd.tags import semantics

    mesh = write_mesh(stage, path, p.mesh(), materials=materials(looks, p.names, overrides=overrides, glow=glow),
                      double_sided=double_sided)  # fmt: skip
    if cls:
        semantics(mesh.GetPrim(), cls)
    return mesh


def picture_look(looks, name: str, picture: str, *, glow: float = 0.0, glow_picture: str | None = None,
                 tag=("plastic", "none")):  # fmt: skip
    """A material showing `picture` (an asset path as the layer reads it: "./exit_sign.png"), and
    giving off `glow` nits of it if given (a lit sign), or of `glow_picture` (where it glows, how
    much: `looks.procedural.centre_glow`); tagged for lidar."""
    from ..looks.materials import Tex
    from ..usd.tags import nonvisual

    inputs = {"diffuse_texture": Tex(picture)}
    if glow:
        inputs |= {"enable_emission": True, "emissive_color_texture": Tex(glow_picture or picture),
                   "emissive_intensity": float(glow)}  # fmt: skip
    fallback = dict(colour=(1.0, 1.0, 1.0), rough=0.4, diffuse=picture)
    if glow:
        fallback |= {"emissive": (glow,) * 3, "glow": glow_picture}
    m = looks.omnipbr(name, inputs=inputs, fallback=fallback)
    nonvisual(m.GetPrim(), tag[0], tag[1], ("emissive",) if glow else ("none",))
    return m


# --- cabling --------------------------------------------------------------------------------------------------


def cabling(
    p: Parts, *, runs=(), heaps=(), loops=(), colliders=(), radius: float = 0.005, seed: int = 0,
    blue_every: int = 5,
) -> None:  # fmt: skip
    """A place's cables, let fall together (`settle`) and made round (`cable_mesh`):

    - `runs`: (from, to, slack, group): a cable plugged in at both ends, `slack` longer than the
      line between them; it hangs where it can and lies where it reaches;
    - `heaps`: (centre, across, strands): a tangle dropped on whatever is at `centre`; every
      `blue_every`-th strand a blue (network) cable, the rest black;
    - `loops`: (low corner, high corner, how many): cables hung between random points in that box
      (looped over a frame's bars, hung from hooks on a wall);
    - `colliders`: (centre, size, yaw degrees): boxes standing in for what they fall on."""
    rng = np.random.default_rng(seed)
    cables, groups, plugs = [], [], []
    for k, (a, b, slack, group) in enumerate(runs):
        cables.append(drape(a, b, slack=slack, radius=radius, seed=seed + k))
        groups.append(group)
        plugs.append(True)
    for k, (lo, hi, count) in enumerate(loops):
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        for j in range(count):
            a, b = rng.uniform(lo, hi), rng.uniform(lo, hi)
            cables.append(drape(a, b, slack=rng.uniform(0.5, 1.2), radius=radius, seed=seed + 100 * (k + 1) + j))
            groups.append(PLASTIC)
            plugs.append(True)
    strand = 0
    for k, (centre, across, strands) in enumerate(heaps):
        for c in heap(centre, size=across, strands=strands, radius=radius * 0.9, seed=seed + 1000 + k):
            cables.append(c)
            groups.append("BluePlastic" if strand % blue_every == 0 else PLASTIC)
            plugs.append(False)
            strand += 1
    boxes = [{"centre": c, "size": s, "yaw": math.radians(y)} for c, s, y in colliders]
    for line, group, plug, c in zip(settle(cables, colliders=boxes), groups, plugs, cables, strict=True):
        cable_mesh(p, line, radius=c["radius"], group=group, plugs=plug)
