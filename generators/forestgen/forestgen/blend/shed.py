# The ore shed, for make_features.py (run in its namespace by exec, as chapel.py and adit.py are: it uses
# its helpers, `job`, `arr`, `rng`, Stones, Tubes, beam, frame, group, mesh_object, log, CATEGORY).
# The ground under it and its stockpiles come from the plan (envirogen's Site, as its worksites').
#
# A large open-sided roof over a stockpile of ore: rusty steel columns (I sections) on concrete footings,
# curved lattice trusses across the span (a barrel vault), Z purlins along it, curved corrugated sheets
# (their corrugations real: a scanner sees them), some gone, some newer galvanised ones, a tarp tied over
# a hole; one end half clad and rusted out at the foot; gutters, one hanging, downpipes; bracing.

import math

import numpy as np
from mathutils import Vector
from mathutils import noise as _noise

CATEGORY.update({"ShedDirt": (0.55, 0.5, 0.42), "ShedCobbles": (0.6, 0.58, 0.55), "ShedSteel": (0.45, 0.28, 0.2),
                 "ShedSheetsNew": (0.75, 0.77, 0.8), "ShedSheets": (0.5, 0.33, 0.25), "ShedTarp": (0.1, 0.3, 0.75),
                 "ShedConcrete": (0.7, 0.7, 0.68), "ShedGutters": (0.5, 0.35, 0.28), "ShedCladding": (0.48, 0.32, 0.24)})


class _Frame:
    """The shed's frame: along the ridge `a`, across `c`, up `z` (over its floor) to the world."""

    def __init__(self, sj):
        self.o = np.array(sj["centre"], float)
        self.al = np.r_[sj["along"], 0.0]
        self.ac = np.r_[sj["across"], 0.0]

    def w(self, a, c, z):
        return self.o + self.al * a + self.ac * c + np.array([0, 0, 1.0]) * z


def _roof_z(c, D, eave, crown):
    t = np.clip(np.asarray(c, float) / (D / 2), -1, 1)
    return eave + (crown - eave) * np.sqrt(1 - t * t)


def _roof_n(c, D, eave, crown):
    """The roof's outward normal across (c, z) at `c`."""
    e = 1e-3
    dz = (_roof_z(c + e, D, eave, crown) - _roof_z(c - e, D, eave, crown)) / (2 * e)
    n = np.array([-dz, 1.0])
    return n / np.linalg.norm(n)


def _arc_points(D, eave, crown, step):
    """Points (c, z) along the roof's arch, `step` m apart, and their distance along it."""
    c = np.linspace(-D / 2, D / 2, 2000)
    z = _roof_z(c, D, eave, crown)
    s = np.r_[0, np.cumsum(np.hypot(np.diff(c), np.diff(z)))]
    ss = np.arange(0, s[-1] + 1e-6, step)
    return np.interp(ss, s, c), np.interp(ss, s, z), ss, s[-1]


def _ground_at(x, y):
    """The planned ground's height under points (bilinear; arrays of any shape)."""
    xs, ys, z = arr["ground_x"], arr["ground_y"], arr["ground_z"]
    gx = np.clip((np.asarray(x) - xs[0]) / (xs[1] - xs[0]), 0, len(xs) - 1.001)
    gy = np.clip((np.asarray(y) - ys[0]) / (ys[1] - ys[0]), 0, len(ys) - 1.001)
    i, j = gx.astype(int), gy.astype(int)
    fx, fy = gx - i, gy - j
    return z[j, i] * (1 - fx) * (1 - fy) + z[j, i + 1] * fx * (1 - fy) + z[j + 1, i] * (1 - fx) * fy + z[j + 1, i + 1] * fx * fy


def shed_dirt(sj, parent):
    """The shed's worked ground and its stockpiles (made by envirogen's Site in the plan): heights over the
    floor's level on the planned ground, its outer edge tucked a few cm under the grass; its stones."""
    h = arr["shed_z"]
    lo = np.asarray(sj["dirt_lo"], float)
    cell = sj["dirt_cell"]
    ny, nx = h.shape
    inside = np.isfinite(h)
    ii, jj = np.meshgrid(np.arange(nx), np.arange(ny))
    X, Y = lo[0] + ii * cell, lo[1] + jj * cell
    edge = inside & ~(np.roll(inside, 1, 0) & np.roll(inside, -1, 0) & np.roll(inside, 1, 1) & np.roll(inside, -1, 1))
    Z = _ground_at(X, Y) + np.where(inside, np.nan_to_num(h), 0.0) - 0.03 * edge
    q = inside[:-1, :-1] & inside[1:, :-1] & inside[:-1, 1:] & inside[1:, 1:]
    ix = np.arange(nx * ny).reshape(ny, nx)
    quads = np.stack([ix[:-1, :-1], ix[:-1, 1:], ix[1:, 1:], ix[1:, :-1]], -1)[q]
    used = np.unique(quads)
    remap = -np.ones(nx * ny, int)
    remap[used] = np.arange(len(used))
    P = np.stack([X, Y, Z], -1).reshape(-1, 3)[used]
    dirt = mesh_object("ShedDirt", P, np.full(len(quads), 4), remap[quads].ravel(), P[:, :2] / 1.5, parent)
    rock = Stones(0.6)
    for x, y, z, size in arr["shed_stones"]:
        dims = np.array([1.0, rng.uniform(0.6, 0.9), rng.uniform(0.45, 0.7)]) * size
        rock.add(np.array([x, y, float(_ground_at(x, y)) + z + dims[2] * 0.15]), dims, rng.uniform(0, 6.3),
                 (rng.normal(0, 0.4), rng.normal(0, 0.4)))
    return [dirt, rock.object("ShedCobbles", parent)]


def _i_section(steel, a, b, size=0.25):
    """A universal column or beam from a to b: two flanges and a web."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    R = frame(b - a)
    L = float(np.linalg.norm(b - a))
    mid = (a + b) / 2
    for off in (-1, 1):
        steel.add(mid + R[:, 1] * off * (size / 2 - 0.008), (L, 0.016, size), 0.0, rough=0.004, rot=R)
    steel.add(mid, (L, size - 0.03, 0.012), 0.0, rough=0.004, rot=R)


def shed_frame(sj, F, parent):
    L, D, eave, crown, bay, sw, slen = sj["size"]
    steel, concrete, rods = Stones(0.8, sharp=True), Stones(1.2, sharp=True), Tubes(0.5)
    tops = {}
    for a, c, la, lc in sj["columns"]:
        foot = F.w(a, c, -0.15)
        top = F.w(a + la, c + lc, eave - 0.05)
        _i_section(steel, foot, top)
        concrete.add(F.w(a, c, -0.1), (0.7, 0.7, 0.35), math.atan2(F.al[1], F.al[0]) + rng.normal(0, 0.02), rough=0.02)
        tops[(round(a, 2), round(c, 2))] = top
    # curved lattice trusses over each line of columns: top chord under the sheets, bottom chord 0.6 m
    # below it, a zig-zag of rods between
    cs = np.linspace(-D / 2, D / 2, 41)
    for a in sorted({round(x[0], 2) for x in sj["columns"]}):
        zt = _roof_z(cs, D, eave, crown) - 0.12
        zb = np.maximum(zt - 0.6, eave - 0.15)
        topc = np.array([F.w(a, c, z) for c, z in zip(cs, zt)])
        botc = np.array([F.w(a, c * 0.97, z) for c, z in zip(cs, zb)])
        rods.add(topc, 0.05, 8)
        rods.add(botc[2:-2], 0.04, 8)
        for k in range(2, len(cs) - 3):
            rods.add(np.array([botc[k], topc[k + 1]]), 0.016, 6, caps=False)
            rods.add(np.array([topc[k + 1], botc[k + 2]]), 0.016, 6, caps=False)
    # Z purlins along the length, every 1.15 m round the arch
    pc, pz, _, _ = _arc_points(D, eave, crown, 1.15)
    for c, z in zip(pc, pz):
        n = _roof_n(c, D, eave, crown)
        q0 = F.w(-L / 2 - 0.35, c - n[0] * 0.07, z - n[1] * 0.07)
        q1 = F.w(L / 2 + 0.35, c - n[0] * 0.07, z - n[1] * 0.07)
        steel.add((q0 + q1) / 2, (L + 0.7, 0.06, 0.15), 0.0, rough=0.003, rot=frame(q1 - q0))
    # X bracing in the end bays, along both long sides
    for c in (-D / 2, D / 2):
        for a0, a1 in ((-L / 2, -L / 2 + bay), (L / 2 - bay, L / 2)):
            rods.add(np.array([F.w(a0, c, 0.4), F.w(a1, c, eave - 0.4)]), 0.012, 6)
            rods.add(np.array([F.w(a1, c, 0.4), F.w(a0, c, eave - 0.4)]), 0.012, 6)
    return [steel.object("ShedSteel", parent), concrete.object("ShedConcrete", parent), rods.object("ShedTrusses", parent)]


def _sheet(pts_out, faces_out, st_out, base, F, a0, w, s0, s1, sarc, carc, zarc, D, eave, crown, lift=0.0, sag=0.0):
    """One curved corrugated sheet: `w` wide from a0 along the ridge, from s0 to s1 round the arch; its
    corrugations (76 mm, 18 mm deep) along the arch. Points, faces and st appended; returns the count."""
    across = np.linspace(0, w, int(w / 0.019) + 1)
    up = np.arange(s0, s1 + 1e-6, 0.3)
    if up[-1] < s1 - 1e-6:
        up = np.r_[up, s1]
    c = np.interp(up, sarc, carc)
    z = np.interp(up, sarc, zarc)
    pts = []
    for k, (ck, zk) in enumerate(zip(c, z)):
        n = _roof_n(ck, D, eave, crown)
        f = (up[k] - s0) / max(s1 - s0, 1e-6)
        dip = -sag * math.sin(math.pi * f)
        for x in across:
            wave = 0.009 * math.sin(2 * math.pi * x / 0.076) + 0.009
            edge = lift * max(0.0, (x - w * 0.6) / (w * 0.4)) ** 2 * f
            off = wave + dip + edge + 0.005
            pts.append(F.w(a0 + x, ck + n[0] * off, zk + n[1] * off))
    m = len(across)
    ix = np.arange(len(up) * m).reshape(len(up), m) + base
    quads = np.stack([ix[:-1, :-1], ix[:-1, 1:], ix[1:, 1:], ix[1:, :-1]], -1).reshape(-1, 4)
    pts_out.append(np.array(pts))
    faces_out.append(quads)
    st_out.append(np.stack(np.meshgrid(across, up), -1).reshape(-1, 2) / 1.2)
    return len(pts)


def shed_roof(sj, F, parent):
    L, D, eave, crown, bay, sw, slen = sj["size"]
    _, _, sarc_full, total = _arc_points(D, eave, crown, 0.01)
    carc = np.linspace(-D / 2, D / 2, 2000)
    zarc = _roof_z(carc, D, eave, crown)
    sarc = np.r_[0, np.cumsum(np.hypot(np.diff(carc), np.diff(zarc)))]
    missing = {tuple(x) for x in sj["missing"]}
    patched = {tuple(x) for x in sj["patched"]}
    tarp = tuple(sj["tarp"])
    groups = {"old": ([], [], [], [0]), "new": ([], [], [], [0])}
    strips = int(math.ceil(L / sw))
    sheets = int(math.ceil(total / (slen - 0.15)))
    for i in range(strips):
        a0 = -L / 2 + i * sw - 0.02
        for j in range(sheets):
            if (i, j) in missing or (i, j) == tarp:
                continue
            s0 = j * (slen - 0.15)
            s1 = min(s0 + slen, total)
            g = groups["new" if (i, j) in patched else "old"]
            lift = 0.25 if (i * 7 + j) % 53 == 0 else 0.0  # here and there a sheet lifting at its edge
            g[3][0] += _sheet(g[0], g[1], g[2], g[3][0], F, a0, sw + 0.04, s0, s1, sarc, carc, zarc, D, eave, crown,
                              lift=lift, sag=0.012 + 0.01 * rng.random())
    made = []
    for name, key in (("ShedSheets", "old"), ("ShedSheetsNew", "new")):
        P, Q, S, _ = groups[key]
        if P:
            Q = np.vstack(Q)
            made.append(mesh_object(name, np.vstack(P), np.full(len(Q), 4), Q.ravel(), np.vstack(S), parent, smooth=True))
    # the tarp: tied over the hole (and the sheets round it), wrinkled, its corners pulled down
    i, j = tarp
    a0 = -L / 2 + (i - 1) * sw
    s0, s1 = max(j * (slen - 0.15) - 0.6, 0), min(j * (slen - 0.15) + slen + 0.6, total)
    us, vs = np.linspace(0, 3 * sw, 16), np.linspace(s0, s1, 22)
    pts = []
    for v in vs:
        c, z = np.interp(v, sarc, carc), np.interp(v, sarc, zarc)
        n = _roof_n(c, D, eave, crown)
        for u in us:
            wr = 0.025 * _noise.noise(Vector((u * 2.5, v * 2.5, 3.3))) + 0.03
            pts.append(F.w(a0 + u, c + n[0] * wr, z + n[1] * wr))
    ix = np.arange(len(vs) * len(us)).reshape(len(vs), len(us))
    quads = np.stack([ix[:-1, :-1], ix[:-1, 1:], ix[1:, 1:], ix[1:, :-1]], -1).reshape(-1, 4)
    made.append(mesh_object("ShedTarp", pts, np.full(len(quads), 4), quads.ravel(), np.stack(np.meshgrid(us, vs), -1).reshape(-1, 2), parent))
    return made


def shed_cladding(sj, F, parent):
    """Half of one end clad in vertical corrugated sheets to 3 m, rusted out along the foot in a ragged
    line; a gap where two sheets have gone."""
    L, D, eave, crown, bay, sw, slen = sj["size"]
    a = sj["clad_end"] * (L / 2 + 0.15)
    pts, faces, sts, n = [], [], [], 0
    for k, c0 in enumerate(np.arange(-D / 2, -0.01, sw)):
        if k in (4, 5):
            continue
        xs = np.linspace(0, sw + 0.03, int(sw / 0.019) + 1)
        zs = np.linspace(0, 3.0, 13)
        grid = []
        for z in zs:
            for x in xs:
                grid.append(F.w(a + sj["clad_end"] * (0.009 * math.sin(2 * math.pi * x / 0.076)), c0 + x, z))
        m = len(xs)
        ix = np.arange(len(zs) * m).reshape(len(zs), m) + n
        q = np.stack([ix[:-1, :-1], ix[:-1, 1:], ix[1:, 1:], ix[1:, :-1]], -1).reshape(-1, 4)
        cen = np.array(grid).reshape(len(zs), m, 3)
        zc = (cen[:-1, :-1, 2] + cen[1:, 1:, 2]) / 2 - F.o[2]
        xc = (xs[:-1] + xs[1:]) / 2
        rot = np.array([[0.25 + 0.35 * (0.5 + 0.5 * _noise.noise(Vector(((c0 + x) * 1.7, 9.1, 0.0)))) for x in xc]])
        q = q[(zc > rot).ravel()]
        pts.append(np.array(grid))
        faces.append(q)
        sts.append(np.stack(np.meshgrid(xs, zs), -1).reshape(-1, 2) / 1.2)
        n += len(grid)
    Q = np.vstack(faces)
    return mesh_object("ShedCladding", np.vstack(pts), np.full(len(Q), 4), Q.ravel(), np.vstack(sts), parent)


def _half_round(F, a0, a1, c, z, side, r=0.075, droop=0.0, n=9):
    """An open half-round gutter along the eave from a0 to a1 (along the ridge), under the sheets' edge at
    c across, z up: its points, faces. `droop` m: its far end sagged that far (a bracket gone)."""
    along = np.linspace(a0, a1, max(2, int(abs(a1 - a0) / 0.5) + 1))
    ang = np.linspace(0, math.pi, n)
    pts = []
    for k, a in enumerate(along):
        sag = droop * ((a - a0) / (a1 - a0)) ** 2
        for t in ang:  # its trough, open on top
            pts.append(F.w(a, c + side * r * math.cos(t), z - sag - r * math.sin(t)))
    m = len(ang)
    ix = np.arange(len(along) * m).reshape(len(along), m)
    quads = np.stack([ix[:-1, :-1], ix[:-1, 1:], ix[1:, 1:], ix[1:, :-1]], -1).reshape(-1, 4)
    return np.array(pts), quads


def shed_gutters(sj, F, parent):
    """Half-round gutters along both eaves under the sheets' edges, one length sagging where a bracket has
    gone; a downpipe from each corner to the ground."""
    L, D, eave, crown, bay, sw, slen = sj["size"]
    pts, faces, n = [], [], 0
    pipes = Tubes(0.5)
    for side in (-1, 1):
        c = side * (D / 2 + 0.1)
        z = eave - 0.06
        runs = [(-L / 2 - 0.3, L / 2 + 0.3, 0.0)] if side < 0 else [(-L / 2 - 0.3, -3.0, 0.0), (-3.0, 3.5, 0.45),
                                                                    (3.5, L / 2 + 0.3, 0.0)]  # fmt: skip
        for a0, a1, droop in runs:
            p, q = _half_round(F, a0, a1, c, z, side, droop=droop)
            pts.append(p)
            faces.append(q + n)
            n += len(p)
        for a in (-L / 2 - 0.15, L / 2 + 0.15):
            top = F.w(a, c + side * 0.02, z - 0.07)
            pipes.add(np.array([top, F.w(a, c + side * 0.02, 0.25), F.w(a, c + side * 0.25, 0.05)]), 0.045, 10, caps=False)
    Q = np.vstack(faces)
    P = np.vstack(pts)
    gut = mesh_object("ShedGutters", P, np.full(len(Q), 4), Q.ravel(), P[:, :2] / 0.5, parent)
    return [gut, pipes.object("ShedDownpipes", parent)]


def shed():
    """The ore shed, if the job has one, with random numbers of its own: what else is made stays as it was."""
    global rng
    sj = job.get("shed")
    if not sj:
        return []
    shared, rng = rng, np.random.default_rng(job["seed"] + 2900)
    try:
        parent = group("Shed", FEATURES)
        F = _Frame(sj)
        made = shed_dirt(sj, parent) + shed_frame(sj, F, parent) + shed_roof(sj, F, parent)
        made += [shed_cladding(sj, F, parent), *shed_gutters(sj, F, parent)]
        made = [o for o in made if o]
        log(f"shed: {sum(len(o.data.polygons) for o in made):,} faces")
        return made
    finally:
        rng = shared
