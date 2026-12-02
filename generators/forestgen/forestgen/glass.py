"""Stained glass for the church's windows, drawn as leaded glass: each piece its own colour, the lead cames
dark between them, the glass painted darker near its leads (as glass painters shade it), and streaked and
seeded as old hand-made glass is.

    lancet(width_m, height_m, spring_m, seed, file)   a tall pointed window
    rose(diameter_m, seed, file)                      a round window
    holy_minion(width_m, height_m, spring_m, seed, file)   the great east window: a Minion in glory

A lancet has a beaded border, a field of pale painted quarries (grisaille) with one to three medallions in
deep colours set in it, and a quatrefoil in its head. The rose has a jewel at its centre, a ring of
petals, a ring of twelve roundels and a beaded rim, divided by stone tracery. The image is the glass as
light comes through it: what a translucent material shows lit from behind.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

PX = 440  # pixels a metre

#: Glass colours (transmitted, linear-ish sRGB): deep pot-metal colours and pale grisaille.
GLASS = {
    "blue": (0.06, 0.16, 0.62), "deep_blue": (0.03, 0.07, 0.38), "ruby": (0.72, 0.03, 0.07),
    "gold": (0.95, 0.66, 0.08), "amber": (0.88, 0.45, 0.05), "green": (0.06, 0.48, 0.18),
    "emerald": (0.02, 0.32, 0.18), "purple": (0.38, 0.08, 0.45), "white": (0.9, 0.9, 0.82),
    "pale": (0.78, 0.84, 0.72), "pale_amber": (0.9, 0.8, 0.55), "rose": (0.85, 0.3, 0.42),
    "turquoise": (0.05, 0.55, 0.6),
}
#: Each window's scheme: its medallions' ground, petals (two), centre, pearls, the border and its beads.
SCHEMES = [
    ("blue", ("ruby", "gold"), "green", "white", "ruby", "gold"),
    ("ruby", ("blue", "gold"), "white", "gold", "deep_blue", "white"),
    ("emerald", ("gold", "ruby"), "blue", "white", "purple", "gold"),
    ("deep_blue", ("amber", "rose"), "ruby", "white", "green", "white"),
    ("purple", ("gold", "turquoise"), "ruby", "white", "blue", "gold"),
    ("blue", ("gold", "green"), "ruby", "gold", "ruby", "white"),
]


class _Pieces:
    """A map of which piece of glass each pixel is, and what glass each piece is."""

    def __init__(self, h: int, w: int):
        self.id = np.zeros((h, w), np.int64)
        self.colour: dict[int, str] = {0: "pale"}
        self.next = 1

    def put(self, mask, colour: str, ids=None) -> None:
        """Pieces where `mask`: one piece, or one per distinct value of `ids` there."""
        if ids is None:
            self.id[mask] = self.next
            self.colour[self.next] = colour
            self.next += 1
            return
        vals = np.unique(ids[mask])
        lut = {}
        for v in vals:
            lut[v] = self.next
            self.colour[self.next] = colour if isinstance(colour, str) else colour(v)
            self.next += 1
        sub = ids[mask]
        self.id[mask] = np.vectorize(lut.get, otypes=[np.int64])(sub) if len(vals) < 4000 else \
            np.searchsorted(vals, sub) + self.next - len(vals)


def _medallion(pc: _Pieces, X, Z, cx, cz, R, scheme, rng, petals: int = 8) -> None:
    ground, (pa, pb), centre, pearls = scheme[0], scheme[1], scheme[2], scheme[3]
    dx, dz = X - cx, Z - cz
    r = np.hypot(dx, dz)
    th = np.arctan2(dz, dx) + rng.uniform(0, 1)
    inside = r < R
    # Ground: a piece per sector.
    sector = np.floor((th % (2 * math.pi)) / (2 * math.pi) * petals).astype(int)
    pc.put(inside & (r >= R * 0.2), ground, sector)
    # Petals: a rosette, alternately coloured, each a piece.
    k = (th % (2 * math.pi)) / (2 * math.pi) * petals
    frac = k - np.floor(k)
    pr = R * (0.22 + 0.6 * np.sin(math.pi * frac) ** 0.8)
    petal = inside & (r < pr) & (r > R * 0.12)
    pc.put(petal, lambda v: pa if v % 2 == 0 else pb, sector)
    # Inner petals, smaller, offset half a petal.
    k2 = (th % (2 * math.pi)) / (2 * math.pi) * petals + 0.5
    f2 = k2 - np.floor(k2)
    pr2 = R * (0.12 + 0.22 * np.sin(math.pi * f2))
    pc.put(inside & (r < pr2) & (r > R * 0.12), "gold" if pa != "gold" else "white",
           np.floor(k2).astype(int))
    pc.put(r < R * 0.12, centre)
    # A ring of pearls.
    band = (r >= R * 0.86) & (r < R)
    nb = max(16, int(2 * math.pi * R / 0.05))
    pear = np.floor((th % (2 * math.pi)) / (2 * math.pi) * nb).astype(int)
    pc.put(band, lambda v: pearls if v % 2 == 0 else scheme[0], pear)


def _quatrefoil(pc: _Pieces, X, Z, cx, cz, R, scheme) -> None:
    lobes = np.zeros(X.shape, bool)
    which = np.zeros(X.shape, int)
    for k, (ox, oz) in enumerate(((1, 0), (0, 1), (-1, 0), (0, -1))):
        m = np.hypot(X - cx - ox * R * 0.5, Z - cz - oz * R * 0.5) < R * 0.5
        lobes |= m
        which[m] = k
    ring = lobes & ~np.zeros_like(lobes)
    pc.put(ring, lambda v: scheme[1][v % 2], which)
    pc.put(np.hypot(X - cx, Z - cz) < R * 0.28, scheme[2])
    pc.put(np.hypot(X - cx, Z - cz) < R * 0.12, "gold")


def _finish(pc: _Pieces, inside: np.ndarray, rng, lead_px: float = 3.0, stone=None, paint: bool = True) -> np.ndarray:
    """Colour each piece, lead between pieces, shade the glass near its leads, streak and seed it."""
    h, w = pc.id.shape
    ids = pc.id
    n = pc.next
    base = np.zeros((n, 3))
    for k in range(n):
        c = np.array(GLASS[pc.colour.get(k, "pale")])
        jitter = rng.uniform(0.82, 1.12) * (1 + rng.normal(0, 0.05, 3))
        base[k] = np.clip(c * jitter, 0, 1)
    rgb = base[ids]
    # Streaks along the glass (it was blown and flattened) and seeds (small bubbles).
    yy, xx = np.mgrid[0:h, 0:w]
    phase = rng.uniform(0, 100, n)[ids]
    streak = 1 + 0.08 * np.sin(xx * 0.09 + phase + 0.6 * np.sin(yy * 0.013 + phase))
    rgb *= streak[..., None]
    seeds = rng.random((h, w)) < 0.0015
    rgb[seeds] = np.minimum(rgb[seeds] * 1.4 + 0.05, 1)
    # Lead: where the piece changes.
    edge = np.zeros((h, w), bool)
    edge[:, 1:] |= ids[:, 1:] != ids[:, :-1]
    edge[1:, :] |= ids[1:, :] != ids[:-1, :]
    lead_img = Image.fromarray((edge * 255).astype(np.uint8))
    lead = np.asarray(lead_img.filter(ImageFilter.MaxFilter(int(2 * round(lead_px / 2) + 1)))) > 0
    # Paint: matting darkest against the lead, fading into each piece.
    soft = np.asarray(Image.fromarray((lead * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(lead_px * 3.5))) / 255
    rgb *= (1 - 0.55 * np.clip(soft * 1.8, 0, 1))[..., None]
    # Grisaille: faint painted lines in the pale pieces.
    pale = np.isin(ids, [k for k, c in pc.colour.items() if c in ("pale", "pale_amber", "white")])
    vine = (np.sin(xx * 0.11 + 3 * np.sin(yy * 0.05)) * np.sin(yy * 0.08 + 2 * np.sin(xx * 0.04))) > 0.92
    if paint:
        rgb[pale & vine] *= 0.55
    rgb[lead] = (0.025, 0.025, 0.028)
    if stone is not None:
        rgb[stone] = (0.18, 0.17, 0.16)
    rgb[~inside] = (0.02, 0.02, 0.02)
    return rgb


def _save(rgb: np.ndarray, file: Path) -> None:
    Image.fromarray((np.clip(rgb, 0, 1) ** (1 / 1.0) * 255).astype(np.uint8)).save(file)


def lancet(width: float, height: float, spring: float, seed: int, file: Path, medallions: int = 2,
           arch: str = "pointed") -> None:
    """A pointed (equilateral) lancet `width` wide, `height` from its sill to its apex, its arch springing
    `spring` above the sill. Rows run bottom-up as texture v does (v = 0 the sill)."""
    rng = np.random.default_rng(seed)
    scheme = SCHEMES[seed % len(SCHEMES)]
    W, H = int(width * PX), int(height * PX)
    xs = (np.arange(W) + 0.5) / PX - width / 2
    zs = (np.arange(H) + 0.5) / PX
    X, Z = np.meshgrid(xs, zs)
    dz = np.clip(Z - spring, 0, None)
    if arch == "round":
        half = np.where(Z <= spring, width / 2, np.sqrt(np.clip((width / 2) ** 2 - dz ** 2, 0, None)))
    else:
        half = np.where(Z <= spring, width / 2, np.sqrt(np.clip(width ** 2 - dz ** 2, 0, None)) - width / 2)
    inside = np.abs(X) < half
    edge = half - np.abs(X)
    edge = np.minimum(edge, Z)
    pc = _Pieces(H, W)
    # Quarries: diamonds of pale glass, a piece each.
    a, b = 0.11, 0.16
    q = (np.floor(X / a + Z / b) * 1000 + np.floor(X / a - Z / b)).astype(np.int64)
    pc.put(inside, lambda v: "pale" if (v * 7919) % 5 else "pale_amber", q)
    # The border: a band of the border colour, with beads every 9 cm.
    bw = 0.065
    band = inside & (edge < bw)
    along = np.where(Z <= spring, Z, spring + np.arctan2(dz, np.abs(X) + width / 2) * width)
    seg = np.floor(along / 0.09).astype(np.int64) * 2 + (X > 0)
    pc.put(band, scheme[4], seg)
    bead = band & (np.hypot(edge - bw / 2, (along % 0.09) - 0.045) < 0.018)
    pc.put(bead, scheme[5], seg)
    # Medallions down the field, and a quatrefoil in the head.
    R = width / 2 - bw - 0.04
    lo, hi = 0.25 + R, spring - R * 0.6
    for k in range(medallions):
        cz = lo + (hi - lo) * (k + 0.5) / medallions if medallions > 1 else (lo + hi) / 2
        _medallion(pc, X, Z, 0.0, cz, R, scheme, rng)
    _quatrefoil(pc, X, Z, 0.0, spring + width * 0.33, width * 0.26, scheme)
    # A base panel: a band of deep colour along the sill.
    pc.put(inside & (Z < 0.16) & (edge >= bw), scheme[0], np.floor(X / 0.12).astype(np.int64))
    rgb = _finish(pc, inside, rng)
    _save(rgb[::-1], file)


def rose(diameter: float, seed: int, file: Path) -> None:
    rng = np.random.default_rng(seed)
    scheme = SCHEMES[(seed + 2) % len(SCHEMES)]
    N = int(diameter * PX)
    R = diameter / 2
    cs = (np.arange(N) + 0.5) / PX - R
    X, Z = np.meshgrid(cs, cs)
    r = np.hypot(X, Z)
    th = np.arctan2(Z, X)
    inside = r < R
    pc = _Pieces(N, N)
    pc.put(inside, scheme[0], np.floor((th % (2 * math.pi)) / (2 * math.pi) * 24).astype(int))
    # Twelve roundels round the outer ring, each a small medallion.
    stone = np.zeros(X.shape, bool)
    for k in range(12):
        a = 2 * math.pi * k / 12
        cx, cz = math.cos(a) * R * 0.66, math.sin(a) * R * 0.66
        rr = R * 0.2
        m = np.hypot(X - cx, Z - cz)
        stone |= np.abs(m - rr) < 0.012
        _medallion(pc, X, Z, cx, cz, rr * 0.97, (scheme[0], scheme[1], scheme[2], scheme[3]), rng, petals=6)
    # Petals round the centre and a jewel in it.
    _medallion(pc, X, Z, 0.0, 0.0, R * 0.4, (scheme[4], (scheme[1][1], scheme[1][0]), "gold", "white"), rng, petals=12)
    pc.put(r < R * 0.07, scheme[2])
    # The rim: beads.
    rim = (r > R * 0.9) & inside
    beads = np.floor((th % (2 * math.pi)) / (2 * math.pi) * 48).astype(int)
    pc.put(rim, lambda v: scheme[5] if v % 2 else scheme[4], beads)
    # Stone tracery: spokes between the roundels, and rings.
    for k in range(12):
        a = 2 * math.pi * (k + 0.5) / 12
        d = np.abs(X * math.sin(a) - Z * math.cos(a))
        stone |= (d < 0.014) & (r > R * 0.42) & (r < R * 0.9) & ((X * math.cos(a) + Z * math.sin(a)) > 0)
    stone |= (np.abs(r - R * 0.42) < 0.015) | (np.abs(r - R * 0.9) < 0.013)
    stone &= inside
    rgb = _finish(pc, inside, rng, stone=stone)
    _save(rgb[::-1], file)


def ivy_leaf(file_rgb: Path, file_alpha: Path, px: int = 256) -> None:
    """Four ivy leaves in a 2x2 atlas (dark, glossy mid, young yellow-green, winter-bronzed): five-lobed,
    with pale veins. And their shape as a mask."""
    rgb = np.zeros((2 * px, 2 * px, 3))
    alpha = np.zeros((2 * px, 2 * px))
    tones = [(0.05, 0.16, 0.04), (0.09, 0.24, 0.06), (0.22, 0.36, 0.08), (0.16, 0.14, 0.05)]
    rng = np.random.default_rng(3)
    for k, tone in enumerate(tones):
        y0, x0 = (k // 2) * px, (k % 2) * px
        c = (np.arange(px) + 0.5) / px * 2 - 1
        X, Y = np.meshgrid(c, c)
        Y = -Y + 0.12  # where the stalk joins, a little below the middle
        r = np.hypot(X, Y)
        th = np.arctan2(X, Y)  # 0 straight up
        # Five pointed lobes (the middle longest), a heart-shaped notch at the stalk.
        lobe = 0.3 + sum(a_ * np.exp(-((np.abs(th) - c_) / w_) ** 2)
                         for c_, a_, w_ in ((0.0, 0.62, 0.42), (1.2, 0.5, 0.36), (2.3, 0.36, 0.42)))
        lobe *= 1 - 0.55 * np.exp(-((np.abs(th) - math.pi) / 0.32) ** 2)
        shape = r < lobe
        vein = np.zeros_like(r)
        for a in (0.0, 1.2, -1.2, 2.3, -2.3):
            d = np.abs(np.sin(th - a)) * r
            vein = np.maximum(vein, np.exp(-(d / 0.018) ** 2) * (np.cos(th - a) > 0) * (r < lobe * 0.85))
        col = np.array(tone) * (0.85 + 0.3 * (1 - r))[..., None]
        col = col * (1 - 0.0 * vein[..., None]) + vein[..., None] * np.array([0.32, 0.42, 0.2]) * 0.6
        col *= (1 + 0.06 * rng.normal(0, 1, col.shape[:2]))[..., None]
        rgb[y0:y0 + px, x0:x0 + px] = col
        alpha[y0:y0 + px, x0:x0 + px] = shape
    Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).save(file_rgb)
    Image.fromarray((alpha * 255).astype(np.uint8)).save(file_alpha)


def _voronoi(W: int, H: int, cell_px: float, rng) -> np.ndarray:
    """Which of a jittered grid of seeds each pixel is nearest: irregular pieces about `cell_px` across."""
    nx, ny = int(W / cell_px) + 3, int(H / cell_px) + 3
    sx = (np.arange(nx)[None, :] + rng.uniform(0.1, 0.9, (ny, nx))) * cell_px - cell_px
    sy = (np.arange(ny)[:, None] + rng.uniform(0.1, 0.9, (ny, nx))) * cell_px - cell_px
    yy, xx = np.mgrid[0:H, 0:W]
    ci, cj = (xx / cell_px).astype(int) + 1, (yy / cell_px).astype(int) + 1
    best = np.full((H, W), np.inf)
    ids = np.zeros((H, W), np.int64)
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            j, i = np.clip(cj + dj, 0, ny - 1), np.clip(ci + di, 0, nx - 1)
            d = (xx - sx[j, i]) ** 2 + (yy - sy[j, i]) ** 2
            closer = d < best
            best = np.where(closer, d, best)
            ids = np.where(closer, j * nx + i, ids)
    return ids


def _window_shape(W, H, width, height, spring, arch):
    xs = (np.arange(W) + 0.5) / PX - width / 2
    zs = (np.arange(H) + 0.5) / PX
    X, Z = np.meshgrid(xs, zs)
    dz = np.clip(Z - spring, 0, None)
    if arch == "round":
        half = np.where(Z <= spring, width / 2, np.sqrt(np.clip((width / 2) ** 2 - dz ** 2, 0, None)))
    elif arch == "pointed":
        half = np.where(Z <= spring, width / 2, np.sqrt(np.clip(width ** 2 - dz ** 2, 0, None)) - width / 2)
    else:
        half = np.full(X.shape, width / 2)
    return X, Z, np.abs(X) < half, half - np.abs(X)


#: Brighter jewel colours for the great east window, glowing rather than dark.
GLASS.update({"sapphire": (0.14, 0.32, 0.88), "ruby_bright": (0.86, 0.09, 0.11), "emerald_bright": (0.1, 0.62, 0.3),
              "amethyst": (0.52, 0.2, 0.68), "topaz": (0.98, 0.74, 0.2)})


def _light(pc: _Pieces, X, Z, cx, lw, spring, ground, petals, centre, border, beads, rng, medallions=3) -> np.ndarray:
    """One light of a traditional window into `pc`: round-headed, `lw` wide, its middle at `cx`, its head springing
    at `spring`. A ground of big diamonds, a beaded border, medallions down it, a base panel. Returns its mask."""
    dx = X - cx
    dz = np.clip(Z - spring, 0, None)
    half = np.where(Z <= spring, lw / 2, np.sqrt(np.clip((lw / 2) ** 2 - dz ** 2, 0, None)))
    inside = (np.abs(dx) < half) & (Z > 0)
    edge = np.minimum(half - np.abs(dx), Z)
    a, b = 0.17, 0.24  # the ground's diamonds: big pieces
    q = (np.floor(dx / a + Z / b) * 1000 + np.floor(dx / a - Z / b)).astype(np.int64)
    deep = {"sapphire": "blue", "ruby_bright": "ruby"}.get(ground, ground)
    pc.put(inside, lambda v: ground if (v * 7919) % 3 else deep, q)
    bw = 0.08
    band = inside & (edge < bw)
    along = np.where(Z <= spring, Z, spring + np.arctan2(dz, np.abs(dx) + 1e-9) * lw / 2)
    seg = np.floor(along / 0.14).astype(np.int64) * 2 + (dx > 0)
    pc.put(band, border, seg)
    pc.put(band & (np.hypot(edge - bw / 2, (along % 0.14) - 0.07) < 0.028), beads, seg)
    R = lw / 2 - bw - 0.05
    lo, hi = 0.3 + R, spring - R * 0.3
    for k in range(medallions):
        cz = lo + (hi - lo) * k / max(medallions - 1, 1)
        _medallion(pc, X, Z, cx, cz, R, (deep, petals, centre, "white"), rng, petals=6)
    pc.put(inside & (Z < 0.2) & (edge >= bw), "emerald_bright", np.floor(dx / 0.2).astype(np.int64))
    return inside


def great_window(width: float, height: float, spring: float, seed: int, file: Path) -> None:
    """A traditional great window: three round-headed lights between stone mullions, each a column of medallions
    on a ground of big diamonds in a beaded border, sapphire either side of a ruby middle; over them a rose and
    two roundels in the arch's head. Rich, bright glass in big pieces."""
    rng = np.random.default_rng(seed)
    W, H = int(width * PX), int(height * PX)
    X, Z, inside, edge = _window_shape(W, H, width, height, spring, "round")
    pc = _Pieces(H, W)
    m = 0.09  # a mullion's width
    lw = (width - 2 * m - 0.1) / 3
    ls = spring - 0.4  # the lights' heads spring lower than the arch's
    glazed = np.zeros(X.shape, bool)
    for k, cx in enumerate((-(lw + m), 0.0, lw + m)):
        middle = k == 1
        glazed |= _light(pc, X, Z, cx, lw, ls, "ruby_bright" if middle else "sapphire",
                         ("sapphire", "topaz") if middle else ("ruby_bright", "emerald_bright"),
                         "emerald_bright" if middle else "white", "topaz" if middle else "ruby_bright",
                         "white" if middle else "topaz", rng)
    # The rose in the head, and a roundel either side of it.
    rz = ls + lw / 2 + 0.14 + 0.5
    for cx, cz, R, sch, n in ((0.0, rz, 0.5, ("amethyst", ("topaz", "ruby_bright"), "sapphire", "white"), 8),
                              (-(lw + m) * 0.95, ls + lw / 2 + 0.34, 0.24, ("sapphire", ("topaz", "emerald_bright"), "ruby_bright", "white"), 6),
                              ((lw + m) * 0.95, ls + lw / 2 + 0.34, 0.24, ("sapphire", ("topaz", "emerald_bright"), "ruby_bright", "white"), 6)):
        ring = np.hypot(X - cx, Z - cz)
        _medallion(pc, X, Z, cx, cz, R, sch, rng, petals=n)
        glazed |= ring < R
    border = inside & (edge < 0.05)
    stone = inside & ~glazed
    rgb = _finish(pc, inside, rng, lead_px=3.0)
    rgb[stone] = (0.02, 0.02, 0.022)  # the stone tracery: dark against the light, solid
    rgb[border & ~glazed] = (0.02, 0.02, 0.022)
    _save(rgb[::-1], file)


def quarries(width: float, height: float, seed: int, file: Path, arch: str = "flat", spring: float | None = None) -> None:
    """Plain leaded glazing: rectangular quarries of pale, slightly tinted hand-made glass in a narrow amber
    border, as a monastery's tall windows have."""
    rng = np.random.default_rng(seed)
    W, H = int(width * PX), int(height * PX)
    X, Z, inside, edge = _window_shape(W, H, width, height, height if spring is None else spring, arch)
    pc = _Pieces(H, W)
    qw, qh = width / max(2, round((width - 0.08) / 0.14)), 0.2
    q = (np.floor((X + width / 2 - 0.04) / qw) * 1000 + np.floor((Z - 0.04) / qh)).astype(np.int64)
    tints = ["pale", "pale", "pale", "white", "pale_amber"]
    pc.put(inside, lambda v_: tints[(v_ * 2654435761) % 5], q)
    band = inside & (edge < 0.035)
    pc.put(band, "amber", np.floor(Z / 0.25).astype(np.int64) * 2 + (X > 0))
    pc.put(band & (Z < 0.035), "amber")
    rgb = _finish(pc, inside, rng, lead_px=2.6, paint=False)
    _save(rgb[::-1], file)

GLASS.update({"yellow": (0.98, 0.82, 0.08), "denim": (0.12, 0.3, 0.75), "sky": (0.45, 0.7, 0.95),
              "silver": (0.75, 0.78, 0.8), "brown": (0.45, 0.25, 0.08), "black": (0.06, 0.06, 0.07)})


def robin(width: float, height: float, spring: float, seed: int, file: Path, arch: str = "round") -> None:
    """A cheerful robin in leaded glass: round and brown, a red breast, a bright eye, perched singing on a
    leafy branch under a sun; a sky-blue ground with clouds and a beaded border."""
    rng = np.random.default_rng(seed)
    W, H = int(width * PX), int(height * PX)
    X, Z, inside, edge = _window_shape(W, H, width, height, spring, arch)
    u, v = X / width, Z / width  # both in widths: the bird keeps its shape whatever the window's height
    top = height / width
    design = np.full(X.shape, "sky", dtype=object)
    design[np.sin(u * 9 + v * 3) > 0.7] = "white"  # clouds in the sky
    # The sun, high up, its rays in pale amber.
    sz = top * 0.8
    ang = np.arctan2(v - sz, u - 0.15)
    rr = np.hypot(u - 0.15, v - sz)
    design[(rr < 0.36) & (np.sin(ang * 8) > 0.55)] = "pale_amber"
    design[rr < 0.15] = "gold"
    # The branch, and leaves along it.
    cz = max(0.75, top * 0.3)
    bz = cz - 0.27 + 0.12 * u
    design[np.abs(v - bz) < 0.035] = "brown"
    for lu in (-0.38, -0.22, 0.28, 0.4):
        lz = cz - 0.27 + 0.12 * lu
        for s_ in (-1, 1):
            design[np.hypot((u - lu) / 0.07, (v - lz - s_ * 0.06) / 0.035) < 1] = "green"
    # The bird: body, head, red breast and face, a darker wing, the tail cocked up behind.
    body = np.hypot(u / 0.27, (v - cz) / 0.22) < 1
    head = np.hypot(u - 0.1, v - cz - 0.2) < 0.15
    tail = (u < -0.18) & (u > -0.42) & (np.abs(v - cz - 0.05 - (-0.18 - u) * 0.9) < 0.05 + (-0.18 - u) * 0.15)
    design[body | head | tail] = "brown"
    design[np.hypot((u + 0.06) / 0.17, (v - cz + 0.02) / 0.14) < 1] = "brown"
    wing = np.hypot((u + 0.07) / 0.17, (v - cz - 0.02) / 0.11) < 1
    design[wing] = "amber"
    breast = (np.hypot((u - 0.12) / 0.15, (v - cz) / 0.17) < 1) | (np.hypot(u - 0.16, v - cz - 0.17) < 0.09)
    design[breast & (body | head)] = "ruby"
    design[np.hypot((u - 0.1) / 0.12, (v - cz + 0.14) / 0.06) < 1] = "white"  # its pale belly
    design[np.hypot(u - 0.13, v - cz - 0.25) < 0.035] = "white"
    design[np.hypot(u - 0.14, v - cz - 0.25) < 0.018] = "deep_blue"  # its eye, bright
    beak = (u > 0.23) & (u < 0.33) & (np.abs(v - cz - 0.2) < 0.03 * (0.33 - u) / 0.1)
    design[beak] = "gold"
    for lx in (-0.04, 0.06):  # its legs down to the branch
        design[(np.abs(u - lx) < 0.012) & (v < cz - 0.18) & (v > cz - 0.27 + 0.12 * lx)] = "deep_blue"
    # Notes of its song, little gold ovals rising from its beak.
    for k in range(3):
        nu, nv = 0.33 + 0.06 * k, cz + 0.33 + 0.13 * k
        design[np.hypot((u - nu) / 0.03, (v - nv) / 0.022) < 1] = "gold"
        design[(np.abs(u - nu - 0.025) < 0.007) & (v > nv) & (v < nv + 0.08)] = "gold"
    border = edge < 0.045
    design[border] = "blue"
    design[border & (np.sin(Z * 55) > 0.55)] = "gold"
    ids0 = _voronoi(W, H, 0.045 * PX, rng)  # pieces of one size all over
    colours = sorted(set(design.ravel()))
    cidx = np.searchsorted(colours, design.astype(str))
    uniq, inv = np.unique(ids0 * 32 + cidx, return_inverse=True)
    pc = _Pieces(H, W)
    pc.id = inv.reshape(ids0.shape) + 1
    pc.colour = {k + 1: colours[q % 32] for k, q in enumerate(uniq)}
    pc.colour[0] = "sky"
    pc.next = len(uniq) + 1
    rgb = _finish(pc, inside, rng, lead_px=2.2, paint=False)
    _save(rgb[::-1], file)


GLASS.update({"cloud": (0.92, 0.94, 0.98), "sun": (1.0, 0.93, 0.55)})


def _pieces_from(design: np.ndarray, cell_px: float, rng, background: str) -> _Pieces:
    """Cut a drawing (a glass colour's name per pixel) into pieces about `cell_px` across, a piece never
    spanning two colours, so the drawing's outlines are leads too."""
    h, w = design.shape
    ids0 = _voronoi(w, h, cell_px, rng)
    colours = sorted(set(design.ravel()))
    cidx = np.searchsorted(colours, design.astype(str))
    uniq, inv = np.unique(ids0 * 64 + cidx, return_inverse=True)
    pc = _Pieces(h, w)
    pc.id = inv.reshape(ids0.shape) + 1
    pc.colour = {k + 1: colours[q % 64] for k, q in enumerate(uniq)}
    pc.colour[0] = background
    pc.next = len(uniq) + 1
    return pc


def _segment(u, v, a, b, half: float) -> np.ndarray:
    """Where (u, v) is within `half` of the line from point `a` to point `b`: a limb, a strand, a strap."""
    (ax, ay), (bx, by) = a, b
    dx, dy = bx - ax, by - ay
    t = np.clip(((u - ax) * dx + (v - ay) * dy) / (dx * dx + dy * dy), 0, 1)
    return np.hypot(u - ax - t * dx, v - ay - t * dy) < half


def _text_mask(text: str, w: int, h: int) -> np.ndarray:
    """`text` in bold capitals filling a w x h box, as a mask (row 0 the top)."""
    from PIL import ImageDraw, ImageFont

    font = ImageFont.load_default(size=h)
    im = Image.new("L", (w, h))
    d = ImageDraw.Draw(im)
    x0, y0, x1, y1 = d.textbbox((0, 0), text, font=font, stroke_width=max(1, h // 30))
    d.text(((w - (x1 - x0)) / 2 - x0, (h - (y1 - y0)) / 2 - y0), text, fill=255, font=font,
           stroke_width=max(1, h // 30), stroke_fill=255)
    return np.asarray(im) > 0


def holy_minion(width: float, height: float, spring: float, seed: int, file: Path) -> None:
    """A Minion in glory, for the great east window: yellow, round-topped, in goggles and blue overalls, standing
    on clouds with his right hand raised in blessing and a banana held like a sceptre in his left; a halo round
    his head and the sun blazing behind him, its rays out to the window's edge; a banner across the foot reading
    BELLO, and a beaded border. Drawn across the whole round-headed opening, cut into large pieces along its
    outlines and leaded heavily, as old glass is."""
    rng = np.random.default_rng(seed)
    W, H = int(width * PX), int(height * PX)
    X, Z, inside, edge = _window_shape(W, H, width, height, spring, "round")
    u, v = X / width, Z / width  # in widths: the figure keeps its shape whatever the window's height
    s = height / width / 2.0  # the figure's scale: 1 for a window twice as tall as it is wide
    hx, hz = 0.0, 0.62 * height / width  # the middle of his head
    # The sky, darkening upwards, and the sun behind his head: a disc, a corona, and rays to the edge.
    design = np.full(X.shape, "deep_blue", dtype=object)
    design[v < hz + 0.25 * s] = "sapphire"
    rr = np.hypot(u - hx, v - hz)
    ang = np.arctan2(v - hz, u - hx)
    rays = np.sin(ang * 14) > 0.15
    design[rays & (rr < 1.4 * s)] = "pale_amber"
    design[rays & (rr < 0.75 * s)] = "topaz"
    design[(np.sin(ang * 14 + np.pi) > 0.6) & (rr < 0.55 * s)] = "gold"  # short rays between the long
    design[rr < 0.36 * s] = "gold"
    design[rr < 0.32 * s] = "sun"
    # The halo: a gilt ring round his head, jewelled.
    halo = (rr > 0.29 * s) & (rr < 0.335 * s)
    design[halo] = "topaz"
    design[halo & (np.sin(ang * 12) > 0.8)] = "ruby_bright"
    # Clouds he stands on, and smaller ones drifting either side.
    cl = np.zeros(X.shape, bool)
    for cx, cz, r in ((-0.38, 0.33, 0.12), (-0.24, 0.36, 0.13), (-0.08, 0.38, 0.14), (0.08, 0.37, 0.14),
                      (0.24, 0.35, 0.13), (0.38, 0.32, 0.12), (0.0, 0.3, 0.2), (-0.3, 0.27, 0.14), (0.3, 0.26, 0.14)):
        cl |= np.hypot(u - cx, (v - cz * s) / 0.8) < r
    cl |= v < 0.3 * s
    design[cl] = "cloud"
    for cx, cz in ((-0.36, 1.05), (0.37, 1.2), (-0.4, 1.6)):
        puff = (np.hypot(u - cx, (v - cz * s) / 0.6) < 0.06) | (np.hypot(u - cx - 0.05, (v - cz * s - 0.01) / 0.6) < 0.05) \
            | (np.hypot(u - cx + 0.05, (v - cz * s + 0.005) / 0.6) < 0.045)
        design[puff] = "cloud"
    sky = design.copy()  # what is behind him, to find his outline by
    # His body: a capsule, round at top and bottom, shaded orange at its sides.
    a = 0.19  # his half-width
    top_c, bot_c = hz, 0.62 * s  # the centres of his round top and bottom
    vc = np.clip(v, bot_c, top_c)
    body = np.hypot(u - hx, v - vc) < a
    # Legs and shoes, under him, standing on the cloud.
    legs = np.zeros(X.shape, bool)
    for side in (-1, 1):
        legs |= (np.abs(u - side * 0.075) < 0.04) & (v > 0.36 * s) & (v < bot_c)
        design[np.hypot((u - side * 0.09) / 0.065, (v - 0.36 * s) / 0.03) < 1] = "black"
    design[legs] = "denim"
    design[body] = "yellow"
    design[body & (np.hypot(u - hx, v - vc) > a * 0.82) & (u > 0.0)] = "gold"
    # The overalls: trousers up to his middle, a bib, straps over the shoulders, buttons and a pocket.
    waist = bot_c + 0.1 * s
    design[body & (v < waist)] = "denim"
    bib = (np.abs(u) < 0.105) & (v >= waist) & (v < waist + 0.17 * s)
    design[body & bib] = "denim"
    design[(np.abs(u) < 0.055) & (v > waist + 0.03 * s) & (v < waist + 0.11 * s)] = "blue"  # the pocket
    for side in (-1, 1):
        strap = _segment(u, v, (side * 0.09, waist + 0.15 * s), (side * 0.185, waist + 0.25 * s), 0.018)
        design[body & strap] = "denim"
        design[np.hypot(u - side * 0.085, v - waist - 0.15 * s) < 0.016] = "black"  # a button
    # The goggles: a black strap round his head and two round silver goggles, eyes looking up to heaven.
    gz = top_c - 0.02 * s
    design[body & (np.abs(v - gz) < 0.035)] = "black"
    for side in (-1, 1):
        ex = side * 0.082
        er = np.hypot(u - ex, v - gz)
        design[er < 0.078] = "silver"
        design[er < 0.06] = "white"
        design[np.hypot(u - ex, v - gz - 0.018) < 0.03] = "brown"  # the iris, rolled up
        design[np.hypot(u - ex, v - gz - 0.024) < 0.014] = "black"
        design[np.hypot(u - ex + 0.008, v - gz - 0.03) < 0.006] = "white"  # a glint
    # A broad, blissful smile.
    mz = gz - 0.105 * s
    mouth = (np.hypot(u / 0.085, (v - mz) / 0.06) < 1) & (v < mz)
    design[mouth] = "black"
    design[mouth & (v > mz - 0.016)] = "white"  # his teeth
    design[mouth & (np.hypot(u / 0.045, (v - mz + 0.06) / 0.03) < 1)] = "ruby"  # his tongue
    # A few hairs on top, standing up.
    for k, t in enumerate((-0.06, -0.02, 0.02, 0.06)):
        base = (hx + t, top_c + np.sqrt(a * a - t * t) - 0.01)
        design[_segment(u, v, base, (hx + t * 1.6, base[1] + (0.07 - 0.012 * (k % 2)) * s), 0.005)] = "black"
    # His right arm (on our left) raised in blessing, the black-gloved hand open.
    sh_r = (-a + 0.02, waist + 0.24 * s)
    elbow = (-a - 0.1, waist + 0.33 * s)
    wrist = (-a - 0.13, waist + 0.52 * s)
    design[_segment(u, v, sh_r, elbow, 0.035) | _segment(u, v, elbow, wrist, 0.032)] = "yellow"
    design[_segment(u, v, (wrist[0] + 0.005, wrist[1] - 0.04 * s), wrist, 0.038)] = "black"  # the glove's cuff
    px_, pz_ = wrist[0] - 0.005, wrist[1] + 0.04 * s  # the palm
    design[np.hypot(u - px_, (v - pz_) / 1.1) < 0.042] = "black"
    for fx, fl in ((-0.022, 0.065), (0.0, 0.085), (0.022, 0.08)):  # fingers up, the outer one bent down
        design[_segment(u, v, (px_ + fx, pz_), (px_ + fx * 1.4, pz_ + fl * s), 0.013)] = "black"
    design[_segment(u, v, (px_ + 0.03, pz_ - 0.01), (px_ + 0.065, pz_ + 0.03 * s), 0.013)] = "black"  # the thumb
    # His left arm (on our right) bent at the elbow, holding a banana upright like a sceptre: the banana an arc
    # bowing outwards, thickest in its middle, brown at its tips, through his fist.
    sh_l = (a - 0.02, waist + 0.22 * s)
    elbow_l = (a + 0.08, waist + 0.08 * s)
    hand_l = (a + 0.13, waist + 0.2 * s)
    design[_segment(u, v, sh_l, elbow_l, 0.035) | _segment(u, v, elbow_l, hand_l, 0.032)] = "yellow"
    bc, br = (hand_l[0] - 0.25, hand_l[1] + 0.11 * s), 0.27
    b_ang = np.arctan2(v - bc[1], u - bc[0]) / np.radians(40)  # -1 to 1 from its foot to its tip
    b_thick = 0.038 * np.sqrt(np.clip(1 - b_ang ** 2, 0, None))
    banana = (np.abs(np.hypot(u - bc[0], v - bc[1]) - br + 0.012 * (1 - b_ang ** 2)) < b_thick) & (u > bc[0])
    design[banana] = "yellow"
    design[banana & (np.abs(np.hypot(u - bc[0], v - bc[1]) - br) < b_thick * 0.25)] = "gold"  # its ridge
    design[banana & (np.abs(b_ang) > 0.85)] = "brown"  # its stalk and its tip
    design[np.hypot((u - hand_l[0]) / 1.2, v - hand_l[1]) < 0.034] = "black"  # his gloved fist round it
    # A dark line round him, as a glazier leads a figure, to stand him clear of the sun's rays.
    fig = design != sky
    ring = int(0.014 * width * PX) * 2 + 1
    fat = np.asarray(Image.fromarray((fig * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(ring))) > 0
    design[fat & ~fig] = "deep_blue"
    # The banner across the foot: a ruby ribbon reading BELLO in yellow.
    bz0, bz1 = 0.08 * s, 0.25 * s
    ribbon = (np.abs(u) < 0.36) & (v > bz0 + 0.02 * np.sin(u * 9)) & (v < bz1 + 0.02 * np.sin(u * 9))
    design[ribbon] = "ruby_bright"
    # Its tails, a little lower behind each end, a V cut into their outer ends.
    tmid, thalf = (bz0 + bz1) / 2 - 0.03, (bz1 - bz0) / 2
    tail = (np.abs(u) > 0.3) & (np.abs(u) < 0.46) & (np.abs(v - tmid) < thalf)
    tail &= 0.46 - np.abs(u) > 0.05 * (1 - np.abs(v - tmid) / thalf)
    design[tail & ~ribbon] = "ruby"
    rows = np.nonzero((Z[:, 0] / width > bz0 + 0.02) & (Z[:, 0] / width < bz1 - 0.01))[0]
    cols = np.nonzero(np.abs(u[0]) < 0.3)[0]
    txt = _text_mask("BELLO", len(cols), len(rows))[::-1]
    sub = design[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    sub[txt] = "yellow"
    # The border, beaded.
    border = edge < 0.06
    design[border] = "purple"
    design[border & (np.sin(np.where(Z < spring, Z, spring + np.arctan2(Z - spring, np.abs(X)) * width / 2) * 40) > 0.5)] = "topaz"
    pc = _pieces_from(design, 0.15 * PX, rng, "deep_blue")  # big pieces, as old glass was cut
    rgb = _finish(pc, inside, rng, lead_px=3.6, paint=False)
    _save(rgb[::-1, ::-1], file)  # mirrored, so that from inside the chapel he reads the right way round
