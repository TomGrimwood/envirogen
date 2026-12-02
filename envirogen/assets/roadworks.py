"""Roadworks pieces made from simple solids (envirogen.assets.parts): traffic cones, steel road plates,
water-filled barriers, pipe, cast curb and gutter, a shovel, a surveyor's range pole; each part in a
material group (LOOKS) for write_mesh(materials=...)."""

from __future__ import annotations

import numpy as np

from ..meshdata import MeshData
from .parts import Parts

#: Materials for the groups: (colour, roughness, lidar tag, coating).
LOOKS = {
    "ConeOrange": ((0.95, 0.28, 0.03), 0.45, "plastic", "none"),
    "ConeWhite": ((0.92, 0.92, 0.9), 0.25, "plastic", "retroreflective"),
    "ConeBlack": ((0.04, 0.04, 0.04), 0.8, "rubber", "none"),
    "SteelPlate": ((0.075, 0.062, 0.052), 0.82, "steel", "none"),
    "BarrierRed": ((0.82, 0.12, 0.08), 0.5, "plastic", "none"),
    "BarrierWhite": ((0.9, 0.9, 0.88), 0.5, "plastic", "none"),
    "PipePVC": ((0.62, 0.64, 0.66), 0.5, "plastic", "none"),
    "Joint": ((0.16, 0.15, 0.14), 0.9, "concrete", "none"),
    "ShovelBlade": ((0.06, 0.06, 0.065), 0.55, "steel", "none"),
    "ShovelSteel": ((0.42, 0.41, 0.4), 0.4, "steel", "none"),
    "ShovelHandle": ((0.38, 0.26, 0.15), 0.7, "wood", "none"),
    "PoleRed": ((0.75, 0.06, 0.04), 0.45, "plastic", "paint"),
    "PoleWhite": ((0.9, 0.9, 0.88), 0.45, "plastic", "paint"),
    "PoleSteel": ((0.5, 0.5, 0.52), 0.4, "steel", "none"),
}
#: Concrete tones a curb's sections are cast in, one per pour (the build gives each the concrete
#: texture, tinted).
CONCRETE = {"Concrete0": (1.0, 0.98, 0.94), "Concrete1": (0.95, 0.93, 0.89), "Concrete2": (1.02, 1.0, 0.97)}


def traffic_cone(height: float = 0.7, base: float = 0.36, sides: int = 24) -> MeshData:
    """A traffic cone standing on z=0: a square rubber base with chamfered corners, a tapering orange
    body, two white reflective sleeves (as on a 700 mm highway cone), a rounded tip."""
    p = Parts(texel=0.5)
    h_base = 0.03
    half = base / 2
    c = 0.05  # the corners chamfered
    ring = np.array([(half - c, -half), (half, -half + c), (half, half - c), (half - c, half), (-half + c, half),
                     (-half, half - c), (-half, -half + c), (-half + c, -half)])  # counter-clockwise  # fmt: skip
    n = len(ring)
    bottom, top = np.c_[ring, np.zeros(n)], np.c_[ring, np.full(n, h_base)]
    p.add(np.r_[bottom, top], np.r_[ring, ring] / 0.5, [4] * n,
          np.ravel([[k, (k + 1) % n, n + (k + 1) % n, n + k] for k in range(n)]), "ConeBlack")  # fmt: skip
    p.add(top, ring / 0.5, [n], np.arange(n), "ConeBlack")
    r0, r1, tip = 0.15, 0.03, height
    z0 = h_base

    def radius(z):
        return r0 + (r1 - r0) * (z - z0) / (tip - z0)

    bands = [(0.33, 0.43), (0.5, 0.57)]  # sleeves, as shares of the height
    cuts = sorted({z0, tip - 0.01, *[f * height for b in bands for f in b]})
    for za, zb in zip(cuts[:-1], cuts[1:], strict=True):
        white = any(abs(za - a * height) < 1e-6 for a, _ in bands)
        p.cylinder((0, 0, za), (0, 0, zb), (radius(za) + white * 0.002, radius(zb) + white * 0.002), sides=sides,
                   caps=False, group="ConeWhite" if white else "ConeOrange")  # fmt: skip
    p.cylinder((0, 0, tip - 0.01), (0, 0, tip), (radius(tip - 0.01), 0.005), sides=sides, caps=True, group="ConeOrange")
    return p.mesh()


def road_plate(length: float = 2.4, width: float = 1.5, thickness: float = 0.025) -> MeshData:
    """A steel road plate lying on z=0, `length` along x: what bridges an open trench."""
    p = Parts(texel=0.5)
    p.box((0, 0, thickness / 2), (length, width, thickness), group="SteelPlate")
    return p.mesh()


def jersey_barrier(length: float = 1.8, height: float = 0.8, red: bool = True) -> MeshData:
    """A water-filled plastic barrier standing on z=0, `length` along x: a jersey profile, its foot
    wide and its top narrow, red (or white)."""
    half_foot, half_top = 0.22, 0.09
    # The profile across it (y) and up (z), counter-clockwise seen from +x.
    yz = np.array([(-half_foot, 0.0), (half_foot, 0.0), (half_foot - 0.04, 0.25 * height),
                   (half_top, height), (-half_top, height), (-half_foot + 0.04, 0.25 * height)])  # fmt: skip
    n = len(yz)
    ends = [np.c_[np.full(n, x), yz] for x in (-length / 2, length / 2)]
    pts = np.r_[ends[0], ends[1]]
    sides = [[k, (k + 1) % n, n + (k + 1) % n, n + k] for k in range(n)]
    caps = [list(range(n))[::-1], list(range(n, 2 * n))]
    faces = sides + caps
    st = np.c_[pts[:, 0] + pts[:, 1], pts[:, 2]]
    p = Parts(texel=0.5)
    p.add(pts, st, [len(f) for f in faces], np.concatenate(faces), "BarrierRed" if red else "BarrierWhite")
    return p.mesh()


def _extrude(p: Parts, path, profile, group: str, centre=None) -> None:
    """A `profile` ([k, 2]: across to the left, up; clockwise looking along the path) swept along a 3D
    `path`, kept upright, both ends capped: a closed solid. The caps are fans from `centre` (across,
    up; default the profile's mean), which must see every point of the profile (convex, or star-shaped
    about it)."""
    path = np.asarray(path, float)
    prof = np.asarray(profile, float)
    c = prof.mean(0) if centre is None else np.asarray(centre, float)
    p.sweep(path, prof, closed=True, group=group)
    t = np.gradient(path[:, :2], axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    k = len(prof)
    for r, outward in ((0, -1.0), (len(path) - 1, 1.0)):
        left = np.array([-t[r, 1], t[r, 0], 0.0])
        q = np.r_[prof, c[None]]
        ring = path[r] + q[:, :1] * left + q[:, 1:] * [0, 0, 1.0]
        tri = np.array([[k, j, (j + 1) % k] for j in range(k)])
        # Newell's normal of the outline as listed; the fans reversed if it points into the solid.
        n = np.cross(ring[:k], np.roll(ring[:k], -1, axis=0)).sum(0)
        if np.dot(n[:2], t[r]) * outward < 0:
            tri = tri[:, ::-1]
        p.add(ring, q / p.texel, [3] * k, tri.ravel(), group)


def _arc(centre, radius, a0, a1, n):
    """Points on a circular arc from angle a0 to a1 (degrees), n + 1 of them."""
    a = np.radians(np.linspace(a0, a1, n + 1))
    return np.c_[centre[0] + radius * np.cos(a), centre[1] + radius * np.sin(a)]


def curb_profile(*, gutter: float = 0.6, height: float = 0.15, top: float = 0.15, fall: float = 0.03,
                 depth: float = 0.3, pan_depth: float = 0.2, batter: float = 0.015, nose: float = 0.035,
                 fillet: float = 0.025, round_: float = 0.012) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """A cast vertical curb and gutter's section, across from the lip (the road edge of the gutter pan)
    to the left and up from the lip's top, clockwise looking along the lip: the pan `gutter` m wide,
    its lip edge rounded `round_`, falling `fall` to the flowline; a `fillet` where it meets the curb's
    face; the face battered `batter` m over its height; the curb `height` m above the flowline,
    `top` m across, its nose rounded `nose` m and its back edge `round_`. Returns the outline and a
    point inside it that sees all of it (for capping the ends)."""
    g, f, h = gutter, fall, height - fall
    pts = [(0.0, -pan_depth)]
    pts += _arc((round_, -round_), round_, 180, 90, 3).tolist()  # the lip's edge
    pts += [(g - fillet, -f)]
    # The fillet: concave, between the pan's top and the face.
    pts += _arc((g - fillet, -f + fillet), fillet, -90, -10, 4).tolist()[1:]
    pts += _arc((g + batter + nose, h - nose), nose, 180, 90, 6).tolist()  # the nose
    pts += _arc((g + top - round_, h - round_), round_, 90, 0, 3).tolist()  # the back edge
    pts += [(g + top, -depth), (g, -depth), (g, -pan_depth)]
    return np.array(pts), np.array([g + top * 0.45, -pan_depth * 0.6])


def curb_and_gutter(lip, *, gutter: float = 0.6, height: float = 0.15, top: float = 0.15, fall: float = 0.03,
                    joints: float = 3.0, gap: float = 0.012, settle: float = 0.002, seed: int = 0) -> tuple:  # fmt: skip
    """A cast concrete curb and gutter along `lip` ([n, 3]: the road edge of the pan, its top), the
    curb on the lip's left, its edges rounded (curb_profile): cast in sections about `joints` m long
    (US practice: 10 ft), `gap` m apart, each settled up to `settle` m differently from the next and
    in one of CONCRETE's tones, and in each gap a dark joint filler a little below the faces. Returns
    the mesh and the joints (m along)."""
    lip = np.asarray(lip, float)
    rng = np.random.default_rng(seed)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(lip[:, :2], axis=0), axis=1))]
    n = max(1, int(round(s[-1] / joints)))
    cuts = np.linspace(0.0, s[-1], n + 1)
    prof, centre = curb_profile(gutter=gutter, height=height, top=top, fall=fall)
    p = Parts(texel=1.0)

    def along(a, b):
        at = np.r_[a, s[(s > a) & (s < b)], b]
        return np.c_[[np.interp(at, s, lip[:, k]) for k in range(3)]].T

    tones = list(CONCRETE)
    for k in range(n):
        a = cuts[k] + (gap / 2 if k > 0 else 0.0)
        b = cuts[k + 1] - (gap / 2 if k < n - 1 else 0.0)
        piece = along(a, b) + [0, 0, rng.uniform(-settle, settle)]
        _extrude(p, piece, prof, tones[rng.integers(len(tones))], centre)
    # The joint fillers: the section shrunk 10 mm towards its middle.
    d = prof - centre
    inner = prof - 0.01 * d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    for c in cuts[1:-1]:
        _extrude(p, along(c - gap / 2 - 0.002, c + gap / 2 + 0.002), inner, "Joint", centre)
    return p.mesh(), cuts[1:-1]


def shovel(*, handle: float = 1.2, blade=(0.3, 0.23), radius: float = 0.018) -> MeshData:
    """A long-handled round-point shovel lying on its back on z=0, its grip at the origin and its
    blade towards +x: a wooden `handle`, a steel socket, a black blade `blade` (length, width) dished
    up at its sides, its point resting on the ground and its heel lifted where it meets the socket."""
    p = Parts(texel=0.5)
    sock = handle + 0.16
    p.cylinder((0, 0, radius), (handle, 0, radius + 0.022), radius, sides=10, group="ShovelHandle")
    p.cylinder((handle - 0.01, 0, radius + 0.021), (sock, 0, radius + 0.03), (radius + 0.003, radius + 0.008),
               sides=10, group="ShovelSteel")  # fmt: skip
    L, W = blade
    nu, nv = 14, 9
    u = np.linspace(0, 1, nu)
    v = np.linspace(-1, 1, nv)
    # Half-width along the blade: narrow at the socket, full at the shoulders, a rounded point.
    hw = W / 2 * np.where(u < 0.15, 0.55 + 0.45 * np.sin(u / 0.15 * np.pi / 2),
                          np.where(u < 0.5, 1.0, np.sqrt(np.clip(1 - ((u - 0.5) / 0.5) ** 2, 0, 1))))  # fmt: skip
    hw = np.maximum(hw, 0.004)
    U, V = np.meshgrid(u, v, indexing="ij")
    X = sock - 0.03 + U * L
    Y = V * hw[:, None]
    Z = 0.004 + (1 - U) * 0.045 + 0.028 * V**2  # heel lifted by the socket; sides curled up
    top = np.stack([X, Y, Z], -1)
    t = 0.0025
    bottom = top - [0, 0, t]
    idx = np.arange(nu * nv).reshape(nu, nv)
    quads = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
    n = nu * nv
    pts = np.r_[top.reshape(-1, 3), bottom.reshape(-1, 3)]
    rim = np.r_[idx[:, 0], idx[-1, 1:], idx[::-1, -1][1:], idx[0, ::-1][1:-1]]  # round the outline
    sides = np.stack([rim, np.roll(rim, -1), np.roll(rim, -1) + n, rim + n], -1)
    faces = np.r_[quads, quads[:, ::-1] + n, sides]
    st = np.c_[pts[:, 0], pts[:, 1]] / p.texel
    p.add(pts, st, [4] * len(faces), faces.ravel(), "ShovelBlade")
    return p.mesh()


def range_pole(length: float = 2.44, radius: float = 0.0145, band: float = 0.3048, shoe: float = 0.1) -> MeshData:
    """A surveyor's range pole lying on z=0 along +x: red and white bands `band` m long (US: one foot),
    a steel shoe `shoe` m long ending in a point at its far end."""
    p = Parts(texel=0.5)
    body = length - shoe
    edges = np.r_[np.arange(0.0, body, band), body]
    for k, (a, b) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        p.cylinder((a, 0, radius), (b, 0, radius), radius, sides=12, caps=k == 0,
                   group="PoleRed" if k % 2 == 0 else "PoleWhite")  # fmt: skip
    p.cylinder((body, 0, radius), (body + shoe * 0.6, 0, radius), (radius, radius * 0.8), sides=12, caps=False,
               group="PoleSteel")  # fmt: skip
    p.cylinder((body + shoe * 0.6, 0, radius), (length, 0, radius), (radius * 0.8, 0.0005), sides=12, caps=False,
               group="PoleSteel")  # fmt: skip
    return p.mesh()


#: What `Site.lay` puts on the ground, by kind.
LYING = {"shovel": shovel, "range_pole": range_pole}
