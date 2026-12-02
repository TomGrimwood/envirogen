# An old gold-mine adit, for make_features.py (run in its namespace by exec, as chapel.py is: it uses its
# helpers, `job`, `arr`, `rng`, Stones, Tubes, beam, surface_z, group, mesh_object, log, MEASURED).
#
# A level tunnel driven into a hill (the hill and the cutting to its mouth are in the terrain already),
# bending so the daylight is lost behind whoever walks in: its rock (AditRock), floor (AditFloor), the
# rock face its mouth is cut in (AditFace), timber sets near the mouth and the portal's frame
# (AditTimber), rails out to the spoil heap and an ore cart (AditIron), a timbered shaft with a ladder
# up to the hilltop, the spoil heap's stones (AditSpoil), and spads in its roof with numbered tags
# (AditPins, AditTags, AditPaint), as an underground survey is marked: no GNSS reaches in there.

import math

import numpy as np
from mathutils import Vector
from mathutils import noise as _noise


# quick_views' colours (chapel.py's CATEGORY), by name: rock grey, timber brown, iron rust
CATEGORY.update({"AditRock": (0.42, 0.4, 0.37), "AditFace": (0.5, 0.47, 0.42), "AditFloor": (0.33, 0.27, 0.2),
                 "AditTimber": (0.55, 0.38, 0.22), "AditLogs": (0.5, 0.35, 0.2), "AditSleepers": (0.45, 0.32, 0.2),
                 "AditRails": (0.45, 0.22, 0.12), "AditCart": (0.55, 0.3, 0.15), "AditWheels": (0.3, 0.2, 0.15),
                 "AditSpoil": (0.62, 0.6, 0.56), "AditPaint": (1.0, 1.0, 1.0), "AditTags": (0.85, 0.85, 0.9),
                 "AditPins": (0.2, 0.2, 0.22), "AditQuartz": (0.95, 0.93, 0.85), "AditCutRock": (0.5, 0.47, 0.42),
                 "AditCable": (0.05, 0.05, 0.05), "AditHooks": (0.3, 0.3, 0.3), "AditHolders": (0.1, 0.1, 0.1),
                 "AditBulbs": (1.0, 0.85, 0.4), "AditPipe": (0.4, 0.3, 0.25), "AditBrackets": (0.3, 0.25, 0.2),
                 "AditWater": (0.2, 0.3, 0.45), "AditSign": (0.9, 0.15, 0.1), "AditNo_": (1.0, 1.0, 1.0),
                 "AditHandles": (0.6, 0.45, 0.3), "AditTools": (0.35, 0.35, 0.38), "AditWoodwork": (0.55, 0.4, 0.25),
                 "AditIronwork": (0.4, 0.25, 0.18), "AditRope": (0.7, 0.6, 0.4), "AditPrisms": (0.95, 0.55, 0.05),
                 "AditPrismGlass": (0.7, 0.7, 0.75), "AditControl": (0.75, 0.75, 0.72), "AditWitness": (0.95, 0.8, 0.1),
                 "AditPegs": (0.6, 0.45, 0.3), "AditFlagging": (1.0, 0.2, 0.55), "AditCave": (0.45, 0.42, 0.38),
                 "AditStulls": (0.5, 0.36, 0.22)})


def _frame(a):
    """Along the centreline: points [n, 2], unit tangents and lefts, distance along."""
    c = np.asarray(a["centre"], float)
    tang = np.gradient(c, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    left = np.c_[-tang[:, 1], tang[:, 0]]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    return c, tang, left, s


def _profile(W, WALL, H, n_arc=14, n_wall=4):
    """The tunnel's section, (across, up), from the left wall's foot over the crown to the right's:
    in this order its faces look inward. Vertical walls, an elliptical crown."""
    left = [(W / 2, WALL * k / n_wall) for k in range(n_wall)]
    arc = [(W / 2 * math.cos(a), WALL + (H - WALL) * math.sin(a)) for a in np.linspace(0, math.pi, n_arc)]
    right = [(-W / 2, WALL * (1 - k / n_wall)) for k in range(1, n_wall + 1)]
    return np.array(left + arc + right)


def _rock_disp(p, k=1.0):
    """How far (m) a rock surface stands out or in at a point: broad bulges, joints (Voronoi F2-F1: ridges
    between cells, continuous, unlike cell noise, whose jumps tore slots in the face), pitting."""
    q = Vector(p)
    return k * (0.09 * _noise.noise(q * 0.7) - 0.12 * _noise.noise(q * 1.3, noise_basis="VORONOI_F2F1")
                + 0.025 * _noise.noise(q * 5.0))


def _shaft_frame(a, c, tang):
    k = a["shaft_at"]
    return c[k], tang[k], np.array([-tang[k][1], tang[k][0]])


def adit_tunnel(a, parent):
    W, WALL, H = a["size"]
    c, tang, left, s = _frame(a)
    floor = np.asarray(a["floor"], float)
    # Rings every ~0.15 m, from just outside the mouth (it meets the face there) to the end.
    step = 0.15
    ss = np.arange(-0.35, s[-1] + 1e-6, step)
    cx, cy = np.interp(ss, s, c[:, 0]), np.interp(ss, s, c[:, 1])
    tx, ty = np.interp(ss, s, tang[:, 0]), np.interp(ss, s, tang[:, 1])
    nrm = np.hypot(tx, ty)
    tx, ty = tx / nrm, ty / nrm
    lx, ly = -ty, tx
    fz = np.interp(ss, s, floor) if len(floor) > 1 else np.full_like(ss, floor[0])
    prof = _profile(W, WALL, H)
    m = len(prof)
    pts = np.zeros((len(ss), m, 3))
    for j, (t, z) in enumerate(prof):
        pts[:, j, 0] = cx + lx * t
        pts[:, j, 1] = cy + ly * t
        pts[:, j, 2] = fz + z
    # Rough rock, pushed in and out along the section's own outward direction; less at the mouth,
    # where the tunnel meets the face it was cut from.
    out2 = np.c_[prof[:, 0] / (W / 2), (prof[:, 1] - WALL) / (H - WALL)]
    out2[prof[:, 1] < WALL, 1] = 0.0
    out2 /= np.linalg.norm(out2, axis=1, keepdims=True)
    calm = np.clip((ss + 0.35) / 1.2, 0.25, 1.0)
    for i in range(len(ss)):
        for j in range(m):
            o3 = np.array([lx[i] * out2[j, 0], ly[i] * out2[j, 0], out2[j, 1]])
            pts[i, j] += o3 * _rock_disp(pts[i, j], calm[i])
    # Each metre's section as dug (the rock's outline and the floor's line): against the design's, the
    # over- and underbreak a scan of it is checked against.
    design = W * WALL + math.pi * W * (H - WALL) / 4
    rows, over, under = [], 0.0, 0.0
    for i in range(len(ss)):
        t = (pts[i, :, 0] - cx[i]) * lx[i] + (pts[i, :, 1] - cy[i]) * ly[i]
        z = pts[i, :, 2] - fz[i]
        area = 0.5 * abs(np.sum(t * np.roll(z, -1) - np.roll(t, -1) * z))
        if ss[i] >= 0:
            over += max(area - design, 0) * step
            under += max(design - area, 0) * step
            if abs(ss[i] - round(ss[i])) < step / 2:
                rows.append({"chainage_m": round(float(ss[i]), 2), "area_m2": round(float(area), 3)})
    MEASURED["adit_sections"] = {"design_area_m2": round(design, 3), "overbreak_m3": round(over, 2),
                                 "underbreak_m3": round(under, 2), "every_metre": rows}
    ix = np.arange(len(ss) * m).reshape(len(ss), m)
    quads = np.stack([ix[:-1, :-1], ix[1:, :-1], ix[1:, 1:], ix[:-1, 1:]], -1).reshape(-1, 4)
    # Open over the shaft: no roof where it rises.
    sc, st_, sl = _shaft_frame(a, c, tang)
    P = pts.reshape(-1, 3)
    cen = P[quads].mean(1)
    rel = cen[:, :2] - sc
    half = a["shaft_side"] / 2 - 0.03
    under = (np.abs(rel @ st_) < half) & (np.abs(rel @ sl) < half) & (cen[:, 2] > np.interp(s[a["shaft_at"]], s, floor) + WALL)
    quads = quads[~under]
    log(f"adit: shaft opening: {int(under.sum())} faces of roof cut away")
    faces = [list(q) for q in quads]
    # st: round the section by its length, and along the tunnel (m), over a 1.4 m tile.
    around = np.r_[0, np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))]
    st = np.stack(np.meshgrid(around, ss), -1).reshape(-1, 2) / 1.4
    # The face at the end, the rock the miners stopped at: rings drawn in to its middle, bulging
    # a little forward, rough like the rest.
    fwd = np.r_[tx[-1], ty[-1], 0.0]
    rim = P[ix[-1]]
    mid = rim.mean(0)
    prev = ix[-1]
    rings_ = []
    for r in ((0.75, 0.5, 0.25) if not a.get("cavern") else ()):  # open into the cavern, if there is one
        ring = mid + (rim - mid) * r + fwd * (0.18 * (1 - r))
        ring = np.array([q - fwd * _rock_disp(q, 0.8) for q in ring])
        rings_.append(ring)
    for ring in rings_:
        start = len(P)
        P = np.vstack([P, ring])
        st = np.vstack([st, ring[:, :2] / 1.4])
        cur = np.arange(start, start + m)
        faces += [[int(prev[j]), int(prev[j + 1]), int(cur[j + 1]), int(cur[j])] for j in range(m - 1)]
        prev = cur
    if not a.get("cavern"):
        P = np.vstack([P, mid + fwd * 0.2])
        st = np.vstack([st, [[0, 0]]])
        ci = len(P) - 1
        faces += [[int(prev[j]), int(prev[j + 1]), ci] for j in range(m - 1)]
    quartz = _quartz(a, P, faces, st, cx, cy, fz, ss, H, parent)
    rock = mesh_object("AditRock", P, [len(f) for f in faces], np.concatenate(faces), st, parent)
    rock["quartz"] = quartz.name if quartz else ""
    # The floor: packed mud and stones, a little uneven, a drain along one side.
    across = np.linspace(-W / 2 - 0.35, W / 2 + 0.35, 11)  # its edges under the walls, however they bulge
    fp = np.zeros((len(ss), len(across), 3))
    for k, t in enumerate(across):
        fp[:, k, 0] = cx + lx * t
        fp[:, k, 1] = cy + ly * t
        dip = -0.06 * math.exp(-(((t + W / 2 - 0.25) / 0.15) ** 2))  # the drain by the right wall
        under = -0.12 * max(abs(t) - W / 2, 0) / 0.35  # dipping under the walls' feet
        fp[:, k, 2] = fz + 0.02 + dip + under
    for i in range(len(ss)):
        for k in range(len(across)):
            fp[i, k, 2] += 0.025 * _noise.noise(Vector(fp[i, k] * 2.0))
    fi = np.arange(len(ss) * len(across)).reshape(len(ss), len(across))
    fq = np.stack([fi[:-1, :-1], fi[1:, :-1], fi[1:, 1:], fi[:-1, 1:]], -1).reshape(-1, 4)  # facing up: walked on
    fst = np.stack(np.meshgrid(across, ss), -1).reshape(-1, 2) / 1.5
    floor_ob = mesh_object("AditFloor", fp.reshape(-1, 3), np.full(len(fq), 4), fq.ravel(), fst, parent)
    return rock, floor_ob, (cx, cy, tx, ty, fz, ss)


def _quartz(a, P, faces, st, cx, cy, fz, ss, H, parent):
    """The reef they were after: a band of white quartz a hand or two thick, dipping steeply, crossing
    the tunnel near its end (on its walls, roof and the face): the rock's faces near the vein's plane,
    copied a centimetre in from the rock."""
    s_v = ss[-1] - 2.6
    i = int(np.searchsorted(ss, s_v))
    o = np.array([cx[i], cy[i], fz[i] + H / 2])
    strike = math.atan2(cy[i + 1] - cy[i], cx[i + 1] - cx[i]) + math.radians(rng.uniform(55, 75))
    dip = math.radians(rng.uniform(60, 75))
    n = np.array([math.sin(dip) * math.cos(strike), math.sin(dip) * math.sin(strike), math.cos(dip)])
    dip_dir = math.degrees(math.atan2(n[0], n[1])) % 360  # azimuth the plane falls towards (x east, y north)
    MEASURED["adit_vein"] = {"through": [round(float(v), 3) for v in o], "dip_deg": round(math.degrees(dip), 2),
                             "dip_direction_deg": round(dip_dir, 2), "strike_deg": round((dip_dir - 90) % 360, 2)}
    keep, verts = [], {}
    for f in faces:
        cen = P[f].mean(0)
        d = (cen - o) @ n + 0.05 * _noise.noise(Vector(cen * 0.8))  # wandering a little, unbroken
        if abs(d) < 0.13:
            keep.append(f)
            verts.update({v: None for v in f})
    if not keep:
        return None
    order = list(verts)
    at = {v: k for k, v in enumerate(order)}
    pts = P[order].copy()
    for k, v in enumerate(order):  # a centimetre towards the tunnel's middle
        r = min(int(v // len(_profile(*a["size"]))), len(ss) - 1)
        axis = np.array([cx[r], cy[r], fz[r] + H / 2])
        d = axis - pts[k]
        pts[k] += d / max(np.linalg.norm(d), 1e-6) * 0.012
    fl = [[at[v] for v in f] for f in keep]
    return mesh_object("AditQuartz", pts, [len(f) for f in fl], np.concatenate(fl), st[order], parent)


def adit_face(a, parent):
    """The rock face the mouth is cut into: across the cutting's end and up to the hillside, leaning
    back a little, the tunnel's section open in it."""
    W, WALL, H = a["size"]
    px, py, z0 = a["portal"]
    u = np.array([math.cos(a["heading"]), math.sin(a["heading"])])
    v = np.array([-u[1], u[0]])
    ts = np.arange(-4.6, 4.61, 0.2)
    tops = []
    for t in ts:  # up to the hillside just behind it, and a little into it (the planned ground: the
        q = np.array([px, py]) + v * t  # terrain made has a gap here, for this face)
        ragged = 0.3 * _noise.noise(Vector((t * 0.9, 3.7, 1.1))) - 0.05  # broken, not a straight edge
        tops.append(max(ground_height(*(q + u * k)) for k in (0.3, 0.7, 1.1)) + 0.08 + ragged)
    zs = np.arange(z0 - 0.3, max(tops) + 0.01, 0.2)
    pts = np.zeros((len(zs), len(ts), 3))
    for i, z in enumerate(zs):
        for j, t in enumerate(ts):
            lean = 0.16 * max(z - z0, 0.0)  # leaning back into the hill as it rises
            q = np.array([px, py]) + v * t + u * (0.05 + lean)
            pts[i, j] = [q[0], q[1], min(z, tops[j])]
            pts[i, j, :2] -= u * _rock_disp(pts[i, j], 1.2)  # out towards the cutting
    ix = np.arange(len(zs) * len(ts)).reshape(len(zs), len(ts))
    quads = np.stack([ix[:-1, :-1], ix[:-1, 1:], ix[1:, 1:], ix[1:, :-1]], -1).reshape(-1, 4)
    P = pts.reshape(-1, 3)
    cen = P[quads].mean(1)
    rel = cen[:, :2] - np.array([px, py])
    t_, h_ = rel @ v, cen[:, 2] - z0
    open_ = (np.abs(t_) < W / 2 + 0.05) & ((h_ < WALL) | ((t_ / (W / 2 + 0.05)) ** 2 + ((h_ - WALL) / (H - WALL + 0.05)) ** 2 < 1))
    flat = (np.diff(P[quads][:, :, 2], axis=1) == 0).all(1) & (cen[:, 2] >= np.array(tops).max())
    quads = quads[~open_ & ~flat]
    st = np.stack(np.meshgrid(ts, zs), -1).reshape(-1, 2) / 1.4
    return mesh_object("AditFace", P, np.full(len(quads), 4), quads.ravel(), st, parent)


def adit_timber(a, parent, rings):
    """The portal's frame (two posts and a cap, boards over it to the rock), sets of timber every
    1.2 m for the first few metres where the rock is weak, a shaft's cribbing and ladder, a windlass."""
    W, WALL, H = a["size"]
    cx, cy, tx, ty, fz, ss = rings
    wood = Stones(0.8, sharp=True)

    def at(s_, t, z):
        i = int(np.clip(np.searchsorted(ss, s_), 0, len(ss) - 1))
        return np.array([cx[i] - ty[i] * t, cy[i] + tx[i] * t, fz[i] + z])

    # the portal: heavy, a little out of square
    for side in (-1, 1):
        foot = at(0.12, side * (W / 2 + 0.05), -0.1)
        beam(wood, foot, foot + np.array([rng.normal(0, 0.02), rng.normal(0, 0.02), WALL + 0.62]), 0.3, 0.3)
    beam(wood, at(0.12, -W / 2 - 0.45, WALL + 0.67), at(0.12, W / 2 + 0.45, WALL + 0.7), 0.34, 0.3)
    for k in range(4):  # lagging boards over the cap, back to the rock
        z = WALL + 0.9 + k * 0.17
        beam(wood, at(0.18, -W / 2 - 0.25, z), at(0.18, W / 2 + 0.25, z + rng.normal(0, 0.01)), 0.15, 0.04)
    # sets inside, where the rock near the surface needs holding up; one sagging, one leaning
    for k, s_ in enumerate(np.arange(1.2, 6.1, 1.2)):
        lean = rng.normal(0, 0.03)
        for side in (-1, 1):
            foot = at(s_, side * (W / 2 - 0.16), -0.05)
            beam(wood, foot, foot + np.array([0, 0, WALL + 0.28]) + np.r_[lean * np.array([tx[0], ty[0]]), 0], 0.18, 0.18)
        sag = 0.06 if k == 2 else 0.0
        beam(wood, at(s_, -W / 2 + 0.05, WALL + 0.35), at(s_, W / 2 - 0.05, WALL + 0.35 - sag), 0.2, 0.18)
    # the shaft: cribbing (logs laid square, stacked) from the tunnel's crown to the hilltop
    c, tang, left, s = _frame(a)
    sc, su, sv = _shaft_frame(a, c, tang)
    k0 = a["shaft_at"]
    bottom = float(np.interp(s[k0], s, np.asarray(a["floor"]))) + H - 0.1
    top = a["shaft_top"] + 0.35
    hs = a["shaft_side"] / 2
    logs = Tubes(0.6)
    for j, z in enumerate(np.arange(bottom, top, 0.22)):
        for side in (-1, 1):
            if j % 2:
                a_, b_ = sc + su * (hs + 0.1) * side - sv * (hs + 0.25), sc + su * (hs + 0.1) * side + sv * (hs + 0.25)
            else:
                a_, b_ = sc + sv * (hs + 0.1) * side - su * (hs + 0.25), sc + sv * (hs + 0.1) * side + su * (hs + 0.25)
            logs.add(np.array([[*a_, z], [*b_, z]]), 0.1 + rng.uniform(-0.01, 0.015), 8)
    # its ladder, up the shaft's side away from the lights' cable (out of the way through), from the
    # tunnel's floor to above the collar
    fl = float(np.interp(s[k0], s, np.asarray(a["floor"])))
    for t in (-0.22, 0.22):
        q = sc - sv * (hs - 0.12) + su * t
        beam(wood, np.r_[q, fl], np.r_[q + sv * 0.05, top + 0.7], 0.06, 0.08, rough=0.02)
    for z in np.arange(fl + 0.3, top + 0.6, 0.3):
        q = sc - sv * (hs - 0.14 - 0.05 * (z - fl) / (top + 0.7 - fl))
        beam(wood, np.r_[q - su * 0.24, z], np.r_[q + su * 0.24, z], 0.04, 0.04, rough=0.01)
    # a windlass over the collar: two posts, a barrel between them
    for side in (-1, 1):
        foot = np.r_[sc + sv * side * (hs + 0.5), a["shaft_top"]]
        beam(wood, foot - np.array([0, 0, 0.3]), foot + np.array([0, 0, 1.05]), 0.14, 0.14)
    logs.add(np.array([[*(sc - sv * (hs + 0.5)), a["shaft_top"] + 0.85], [*(sc + sv * (hs + 0.5)), a["shaft_top"] + 0.85]]), 0.11, 10)
    return [o for o in (wood.object("AditTimber", parent), logs.object("AditLogs", parent)) if o]


def adit_rails(a, parent, rings):
    """Rails from near the end out of the mouth and down the cutting to the spoil heap; their
    sleepers (some gone, some askew); an ore cart left in the cutting."""
    cx, cy, tx, ty, fz, ss = rings
    W, WALL, H = a["size"]
    u = np.array([math.cos(a["heading"]), math.sin(a["heading"])])
    px, py, z0 = a["portal"]
    # The rails' centre, inside then out: the tunnel's centreline, and on straight down the cutting.
    inside = [(cx[i], cy[i], fz[i] + 0.03) for i in range(len(ss) - 6, 0, -3) if ss[i] > 0.0]
    out_len = a["cut_len"] + 2.5
    outside = []
    for d in np.arange(0.0, out_len, 0.3):
        q = np.array([px, py]) - u * d
        outside.append((q[0], q[1], surface_z(q[0], q[1], z0) + 0.03))
    line = np.array(inside + outside)
    seg = np.diff(line[:, :2], axis=0)
    seg /= np.maximum(np.linalg.norm(seg, axis=1, keepdims=True), 1e-9)
    side = np.r_[np.c_[-seg[:, 1], seg[:, 0]], np.c_[-seg[-1:, 1], seg[-1:, 0]]]
    iron = Stones(0.5, sharp=True)
    for g in (-0.3, 0.3):
        rail = line.copy()
        rail[:, :2] += side * g
        rail[:, 2] += 0.12
        for k in range(len(rail) - 1):
            beam(iron, rail[k], rail[k + 1], 0.05, 0.07, rough=0.006)
    wood = Stones(0.6, sharp=True)
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line[:, :2], axis=0), axis=1))]
    for d in np.arange(0.2, along[-1], 0.65):
        if rng.random() < 0.15:
            continue  # rotted away
        k = int(np.searchsorted(along, d)) - 1
        k = int(np.clip(k, 0, len(line) - 2))
        q = line[k] + (line[k + 1] - line[k]) * ((d - along[k]) / max(along[k + 1] - along[k], 1e-9))
        sk = rng.normal(0, 0.08)
        ax = np.r_[side[k] * math.cos(sk) + seg[k] * math.sin(sk), 0]
        beam(wood, q + np.array([0, 0, 0.04]) - ax * 0.45, q + np.array([0, 0, 0.04]) + ax * 0.45, 0.13, 0.09)
    # The ore cart: an open iron box on four wheels, left on the rails in the cutting, a little askew.
    q = np.array([px, py]) - u * 4.2
    zc = surface_z(q[0], q[1], z0) + 0.15
    yaw = a["heading"] + rng.normal(0, 0.05)
    fwd, lat = np.array([math.cos(yaw), math.sin(yaw), 0.0]), np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    base = np.r_[q, zc]
    cart = Stones(0.6, sharp=True)
    L_, B_, D_ = 1.1, 0.78, 0.55
    for off, size, axis in ((np.r_[0, 0, 0.32], (L_, B_, 0.04), fwd),
                            (fwd * L_ / 2 + np.r_[0, 0, 0.6], (B_, 0.04, D_), lat), (-fwd * L_ / 2 + np.r_[0, 0, 0.6], (B_, 0.04, D_), lat),
                            (lat * B_ / 2 + np.r_[0, 0, 0.6], (L_, 0.04, D_), fwd), (-lat * B_ / 2 + np.r_[0, 0, 0.6], (L_, 0.04, D_), fwd)):
        cart.add(base + off, size, 0.0, rough=0.01, rot=frame(axis))
    wheels = Tubes(0.4)
    for fsg in (-1, 1):
        for lsg in (-1, 1):
            hub = base + fwd * fsg * 0.32 + lat * lsg * 0.3 + np.array([0, 0, 0.05])
            wheels.add(np.array([hub - lat * 0.035, hub + lat * 0.035]), 0.16, 14)
        axle = base + fwd * fsg * 0.32 + np.array([0, 0, 0.05])
        wheels.add(np.array([axle - lat * 0.36, axle + lat * 0.36]), 0.025, 8)
    return [o for o in (iron.object("AditRails", parent), wood.object("AditSleepers", parent),
                        cart.object("AditCart", parent), wheels.object("AditWheels", parent)) if o]


def adit_spoil(a, parent):
    """Broken rock tipped over the spoil heap from the rails' end."""
    sx, sy, _ = a["spoil"]
    rock = Stones(0.6)
    for _ in range(240):
        r, ang = 4.8 * math.sqrt(rng.random()), rng.uniform(0, 2 * math.pi)
        q = np.array([sx + r * math.cos(ang), sy + r * math.sin(ang)])
        size = np.array([rng.uniform(0.1, 0.4), rng.uniform(0.08, 0.3), rng.uniform(0.06, 0.2)])
        rock.add(np.r_[q, surface_z(q[0], q[1], 0.0) + size[2] * 0.15], size, rng.uniform(0, 6.3),
                 (rng.normal(0, 0.4), rng.normal(0, 0.4)))
    return rock.object("AditSpoil", parent)


def adit_marks(a, parent, rock):
    """A spad (a pin with an eye) driven up into the roof over each mark, a numbered aluminium tag
    hung from it, a dab of white paint round it so a surveyor finds it in a lamp's beam. Where each
    spad's eye is goes into MEASURED (adit_marks): what a traverse through the tunnel is checked against."""
    from mathutils.bvhtree import BVHTree

    bvh = BVHTree.FromObject(rock, bpy.context.evaluated_depsgraph_get())
    pins, tags, paint = Tubes(0.2), Stones(0.1, sharp=True), Tubes(0.2)
    c, tang, left, s = _frame(a)
    floor = np.asarray(a["floor"], float)
    found = []
    for name, x, y in a["marks"]:
        k = int(np.argmin(np.hypot(c[:, 0] - x, c[:, 1] - y)))
        hit = bvh.ray_cast(Vector((x, y, float(floor[k]) + 1.0)), Vector((0, 0, 1)))
        if hit[0] is None:
            continue
        roof = np.array(hit[0])
        eye = roof - np.array([0, 0, 0.06])
        pins.add(np.array([roof + np.array([0, 0, 0.02]), eye]), 0.006, 6)
        paint.add(np.array([roof + np.array([0, 0, 0.004]), roof - np.array([0, 0, 0.004])]), 0.07, 16)
        tags.add(eye - np.array([0, 0, 0.035]), (0.05, 0.003, 0.03), math.atan2(tang[k][1], tang[k][0]), rough=0.0)
        found.append({"name": name, "eye": [round(float(v), 4) for v in eye]})
    MEASURED["adit_marks"] = found
    return [o for o in (pins.object("AditPins", parent), tags.object("AditTags", parent),
                        paint.object("AditPaint", parent)) if o]


def adit():
    """The adit, if the job has one, with random numbers of its own: what else is made stays as it was."""
    global rng
    a = job.get("adit")
    if not a:
        return []
    shared, rng = rng, np.random.default_rng(job["seed"] + 1900)
    try:
        parent = group("Adit", FEATURES)
        rock, floor_ob, rings = adit_tunnel(a, parent)
        made = [rock, floor_ob, adit_face(a, parent)]
        made += adit_timber(a, parent, rings)
        made += adit_rails(a, parent, rings)
        made.append(adit_spoil(a, parent))
        made += adit_marks(a, parent, rock)
        made += adit_cutting_rock(a, parent)
        made += adit_lights(a, parent, rock)
        made += adit_pipe(a, parent)
        made.append(adit_water(a, parent))
        made += adit_props(a, parent)
        made += adit_control(a, parent) + adit_prisms(a, parent, rock) + adit_settlement(a, parent)
        made += adit_cavern(a, parent)
        made = [o for o in made if o]
        log(f"adit: {a['marks'] and len(a['marks'])} spads, {len(rings[5])} rings, "
            f"{sum(len(o.data.polygons) for o in made):,} faces")
        return made
    finally:
        rng = shared


def adit_cutting_rock(a, parent):
    """Rock showing in the cutting's sides near the mouth, where they stand too steep for earth: a rough
    skin over the ground's steep faces there, fading into earth banks further out."""
    px, py, z0 = a["portal"]
    u = np.array([math.cos(a["heading"]), math.sin(a["heading"])])
    v = np.array([-u[1], u[0]])
    ss_ = np.arange(-6.0, 0.31, 0.2)
    ws = np.arange(-0.1, 4.0, 0.15)
    made = []
    for side in (-1, 1):
        pts = np.zeros((len(ss_), len(ws), 3))
        for i, s_ in enumerate(ss_):
            for j, w in enumerate(ws):
                q = np.array([px, py]) + u * s_ + v * side * (a["cut_half"] + w)
                # on the terrain as made (winter's snow raises it), or where it has a gap (at the face) the plan
                z = surface_z(q[0], q[1], ground_height(q[0], q[1])) + 0.02
                p = np.array([q[0], q[1], z])
                p[:2] -= v * side * (0.04 + max(_rock_disp(p, 1.0), -0.03))  # proud of the ground, rough
                pts[i, j] = p
        ix = np.arange(len(ss_) * len(ws)).reshape(len(ss_), len(ws))
        quads = np.stack([ix[:-1, :-1], ix[1:, :-1], ix[1:, 1:], ix[:-1, 1:]], -1).reshape(-1, 4)
        if side < 0:  # facing into the cutting, both sides
            quads = quads[:, ::-1]
        P = pts.reshape(-1, 3)
        # On each cross-section, from the floor up to where the side lays back into the hillside (its
        # slope under 1 in 1); none where the side is low (the cutting's outer end).
        keep = np.zeros((len(ss_) - 1, len(ws) - 1), bool)
        for i in range(len(ss_) - 2, -1, -1):  # from the mouth outward, unbroken, until the side is low
            z = pts[i, :, 2]
            slope = np.diff(z) / np.diff(ws)
            stop = int(np.argmax(slope < 1.0)) if (slope[2:] < 1.0).any() else len(ws) - 1
            stop = max(stop, 2)
            if z[stop] - z0 <= 0.6:
                break
            keep[i, :stop] = True
        quads = quads[keep.ravel()]
        if len(quads):
            st = np.stack(np.meshgrid(ws, ss_), -1).reshape(-1, 2)
            st = np.c_[st[:, 1], P[:, 2]] / 1.4
            made.append(mesh_object(f"AditCutRock{'L' if side > 0 else 'R'}", P, np.full(len(quads), 4), quads.ravel(), st, parent))
    return made


def adit_lights(a, parent, rock):
    """The lighting: a cable along the roof on hooks driven into the rock, sagging between them, and at
    each bulb in the plan a lampholder hung from it and its bulb (the broken ones a jagged neck of glass)."""
    from mathutils.bvhtree import BVHTree

    bvh = BVHTree.FromObject(rock, bpy.context.evaluated_depsgraph_get())
    t_off, z_bulb = a["cable"]
    c, tang, left, s = _frame(a)
    floor = np.asarray(a["floor"], float)
    hooks = []
    for at in np.arange(0.6, s[-1] - 0.4, 1.8):
        i = int(np.argmin(np.abs(s - at)))
        q = c[i] + left[i] * t_off
        hit = bvh.ray_cast(Vector((q[0], q[1], float(floor[i]) + 1.2)), Vector((0, 0, 1)))
        roof = float(hit[0].z) if hit[0] is not None else float(floor[i]) + a["size"][2]
        hooks.append((np.array([q[0], q[1], roof]), float(floor[i]) + z_bulb + 0.16))
    cable, iron, holders, glass, broken = Tubes(0.3), Tubes(0.2), Tubes(0.2), Tubes(0.1), Tubes(0.1)
    line = []
    for k in range(len(hooks) - 1):
        (h0, z0_), (h1, z1_) = hooks[k], hooks[k + 1]
        for f in np.linspace(0, 1, 7)[:-1]:
            sag = 0.05 * 4 * f * (1 - f)
            q = h0[:2] + (h1[:2] - h0[:2]) * f
            line.append([q[0], q[1], min(z0_ + (z1_ - z0_) * f, min(h0[2], h1[2]) - 0.06) - sag])
    for h, zc in hooks:  # each hook: a bent pin from the rock down to the cable
        iron.add(np.array([h + np.array([0, 0, 0.03]), [h[0], h[1], min(zc, h[2] - 0.06) - 0.01]]), 0.005, 6)
    line.append([hooks[-1][0][0], hooks[-1][0][1], min(hooks[-1][1], hooks[-1][0][2] - 0.06)])
    cv = a.get("cavern")
    if cv:  # on through the cavern, along its length, on hooks in its roof
        cx_, cy_, hd, cfl = cv
        RX, RY, RZ = a["cave_size"]
        u2, v2 = np.array([math.cos(hd), math.sin(hd)]), np.array([-math.sin(hd), math.cos(hd)])
        for at in np.arange(-RX + 0.8, RX - 0.6, 1.4):
            q = np.array([cx_, cy_]) + u2 * at + v2 * 0.6
            roof = cfl + _dome_z(at / RX, 0.6 / RY) * RZ - 0.35
            h = np.array([q[0], q[1], roof])
            iron.add(np.array([h + np.array([0, 0, 0.3]), h - np.array([0, 0, 0.05])]), 0.005, 6)
            line.append([q[0], q[1], roof - 0.06])
    line = np.array(line)
    cable.add(line, 0.006, 6)
    # and out of the mouth, down the portal's post, to where a generator once stood
    px, py, z0 = a["portal"]
    u = np.array([math.cos(a["heading"]), math.sin(a["heading"])])
    v = np.array([-u[1], u[0]])
    post = np.array([px, py]) + v * (a["size"][0] / 2 + 0.25) + u * 0.0
    cable.add(np.array([line[0], [*post, line[0][2]], [*post, z0 + 0.3], [*(post - u * 1.5), z0 + 0.05]]), 0.006, 6)
    for x, y, z, lit in a["bulbs"]:
        k = int(np.argmin(np.hypot(line[:, 0] - x, line[:, 1] - y)))
        top = np.array([x, y, line[k, 2]])
        holders.add(np.array([top, top - [0, 0, 0.035]]), 0.004, 6)  # its flex
        holders.add(np.array([top - [0, 0, 0.035], top - [0, 0, 0.085]]), np.array([0.013, 0.016]), 12)  # holder
        neck = np.array([x, y, z + 0.04])
        if lit:  # a pear-shaped bulb, its widest a little below its middle
            prof = np.array([0.012, 0.022, 0.03, 0.031, 0.026, 0.012, 0.001])
            zz = np.linspace(z + 0.05, z - 0.035, len(prof))
            glass.add(np.c_[np.full(len(zz), x), np.full(len(zz), y), zz], prof, 14, caps=False)
        else:  # broken: a jagged ring of glass left in the holder
            broken.add(np.array([[x, y, z + 0.05], [x, y, z + 0.02]]), np.array([0.012, 0.02]), 9, caps=False)
        iron.add(np.array([top - [0, 0, 0.085], neck + [0, 0, 0.012]]), 0.011, 10)  # the brass cap
    return [o for o in (cable.object("AditCable", parent), iron.object("AditHooks", parent),
                        holders.object("AditHolders", parent), glass.object("AditBulbs", parent),
                        broken.object("AditBulbsBroken", parent)) if o]


def _on_wall(a, i, side, height, c, left, floor):
    """A point on a wall: `side` +1 left, -1 right, `height` m over the floor at centreline index i, found by
    a ray out from the middle; and the wall's inward normal there."""
    from mathutils.bvhtree import BVHTree

    if "rock" not in BVH:
        BVH["rock"] = BVHTree.FromObject(bpy.data.objects["AditRock"], bpy.context.evaluated_depsgraph_get())
    o = Vector((float(c[i, 0]), float(c[i, 1]), float(floor[i]) + height))
    d = Vector((float(left[i, 0] * side), float(left[i, 1] * side), 0.0))
    hit = BVH["rock"].ray_cast(o, d)
    if hit[0] is None:
        return np.array(o) + np.array(d) * a["size"][0] / 2, -np.array(d)
    return np.array(hit[0]), -np.array(d)


def adit_pipe(a, parent):
    """A compressed-air main along the right-hand wall at waist height, on iron brackets, its flanged
    joints every 3 m; a valve near the mouth."""
    c, tang, left, s = _frame(a)
    floor = np.asarray(a["floor"], float)
    pipe, iron = Tubes(0.4), Tubes(0.3)
    pts = []
    for at in np.arange(0.4, s[-1] - 1.0, 0.5):
        i = int(np.argmin(np.abs(s - at)))
        wall, inward = _on_wall(a, i, -1, 1.25, c, left, floor)
        pts.append(wall + inward * 0.16)
    pts = np.array(pts)
    pipe.add(pts, 0.045, 12)
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    for d in np.arange(1.0, along[-1], 3.0):  # flanges
        k = int(np.searchsorted(along, d))
        t_ = pts[min(k + 1, len(pts) - 1)] - pts[k - 1]
        t_ /= max(np.linalg.norm(t_), 1e-9)
        pipe.add(np.array([pts[k] - t_ * 0.02, pts[k] + t_ * 0.02]), 0.075, 12)
    for d in np.arange(0.6, along[-1], 2.2):  # brackets: a bar from the wall under the pipe, a strap over it
        k = int(np.searchsorted(along, d))
        i = int(np.argmin(np.abs(s - (0.4 + d))))
        wall, inward = _on_wall(a, i, -1, 1.18, c, left, floor)
        iron.add(np.array([wall - inward * 0.03, pts[k] - [0, 0, 0.055] + inward * 0.03]), 0.012, 6)
    k = 3  # a valve: its body, its wheel
    iron.add(np.array([pts[k] + [0, 0, 0.04], pts[k] + [0, 0, 0.16]]), 0.018, 8)
    a_ = np.linspace(0, 2 * math.pi, 17)
    iron.add(np.c_[pts[k, 0] + 0.07 * np.cos(a_), pts[k, 1] + 0.07 * np.sin(a_), np.full(17, pts[k, 2] + 0.17)], 0.006, 6, caps=False)
    return [o for o in (pipe.object("AditPipe", parent), iron.object("AditBrackets", parent)) if o]


def adit_water(a, parent):
    """Water lying in the drain by the right-hand wall, in the stretch nearest the mouth where it collects."""
    W = a["size"][0]
    c, tang, left, s = _frame(a)
    floor = np.asarray(a["floor"], float)
    pts, faces = [], []
    for at in np.arange(0.8, min(9.0, s[-1]), 0.25):
        i = int(np.argmin(np.abs(s - at)))
        for t in (-W / 2 + 0.1, -W / 2 + 0.42):
            q = c[i] + left[i] * t
            pts.append([q[0], q[1], floor[i] - 0.025])
    n = len(pts) // 2
    faces = [[2 * k, 2 * k + 2, 2 * k + 3, 2 * k + 1] for k in range(n - 1)]
    st = np.array(pts)[:, :2] / 1.5
    return mesh_object("AditWater", pts, [4] * len(faces), np.concatenate(faces), st, parent)


def adit_props(a, parent):
    """What was left: a pick and a shovel leaning on the wall, a bucket, a box that held explosives (its
    lid off), the gate that once shut the mouth (hanging open, rusted), a DANGER sign on stakes where the
    cutting starts, a painted plate by each spad with its name, the windlass's rope and its bucket (a
    kibble) hung part way down the shaft, a stop block where the rails end."""
    W, WALL, H = a["size"]
    c, tang, left, s = _frame(a)
    floor = np.asarray(a["floor"], float)
    px, py, z0 = a["portal"]
    u = np.array([math.cos(a["heading"]), math.sin(a["heading"])])
    v = np.array([-u[1], u[0]])
    handles, heads, wood, iron, plates, rope = Stones(0.5, sharp=True), Stones(0.3, sharp=True), Stones(0.6, sharp=True), Tubes(0.3), [], Tubes(0.2)
    # pick and shovel against the left wall, 4 m in
    i = int(np.argmin(np.abs(s - 4.0)))
    wall, inward = _on_wall(a, i, 1, 0.9, c, left, floor)
    foot = np.r_[(wall + inward * 0.38)[:2], floor[i] + 0.02]
    top = wall + inward * 0.05
    beam(handles, foot, top, 0.035, 0.035, rough=0.01)
    beam(heads, top + [0, 0, -0.05] - np.r_[tang[i] * 0.25, 0], top + [0, 0, -0.08] + np.r_[tang[i] * 0.25, 0], 0.03, 0.04, rough=0.01)
    foot2 = foot + np.r_[tang[i] * 0.7, 0]
    top2 = top + np.r_[tang[i] * 0.55, 0] + [0, 0, -0.1]
    beam(handles, foot2 + (top2 - foot2) * 0.28, top2, 0.03, 0.03, rough=0.01)
    blade = foot2 + (top2 - foot2) * 0.12
    heads.add(blade, (0.3, 0.24, 0.006), 0.0, rough=0.0, rot=frame(top2 - foot2))
    # a bucket and the explosives box near the face, on the floor by the right wall
    i = int(np.argmin(np.abs(s - (s[-1] - 3.2))))
    wall, inward = _on_wall(a, i, -1, 0.3, c, left, floor)
    b = np.r_[(wall + inward * 0.3)[:2], floor[i] + 0.02]
    iron.add(np.array([b, b + [0, 0, 0.28]]), np.array([0.12, 0.14]), 16, caps=False)
    iron.add(np.array([b + [0, 0, 0.005], b + [0, 0, 0.012]]), 0.12, 16)
    j = int(np.argmin(np.abs(s - (s[-1] - 4.6))))
    wall, inward = _on_wall(a, j, -1, 0.3, c, left, floor)
    bx = np.r_[(wall + inward * 0.35)[:2], floor[j] + 0.17]
    yaw = math.atan2(tang[j][1], tang[j][0]) + 0.2
    fwd, lat = np.array([math.cos(yaw), math.sin(yaw), 0]), np.array([-math.sin(yaw), math.cos(yaw), 0])
    for off, size, axis in ((np.r_[0, 0, -0.14], (0.5, 0.32, 0.02), fwd), (fwd * 0.25, (0.32, 0.02, 0.28), lat), (-fwd * 0.25, (0.32, 0.02, 0.28), lat),
                            (lat * 0.16, (0.5, 0.02, 0.28), fwd), (-lat * 0.16, (0.5, 0.02, 0.28), fwd)):
        wood.add(bx + off, size, 0.0, rough=0.005, rot=frame(axis))
    wood.add(bx + lat * 0.45 + np.r_[0, 0, -0.15], (0.52, 0.34, 0.02), 0.0, rough=0.005, rot=frame(fwd + lat * 0.3))  # its lid
    # the gate: a frame of bars hinged on the portal's left post, swung open against the cutting's side
    hinge = np.r_[np.array([px, py]) + v * (W / 2 + 0.1) - u * 0.25, z0]
    swing = math.radians(rng.uniform(100, 125))
    along = np.r_[-v * math.cos(swing) - u * math.sin(swing), 0]  # closed, it would run across the mouth (-v)
    along /= np.linalg.norm(along)
    gw, gh = W - 0.05, WALL + 0.45
    for e in (0.0, gw):
        iron.add(np.array([hinge + along * e + [0, 0, 0.05], hinge + along * e + [0, 0, gh]]), 0.022, 8)
    for z in (0.12, gh / 2, gh - 0.05):
        iron.add(np.array([hinge + [0, 0, z], hinge + along * gw + [0, 0, z + rng.normal(0, 0.01)]]), 0.018, 8)
    for e in np.arange(0.12, gw, 0.13):
        iron.add(np.array([hinge + along * e + [0, 0, 0.12], hinge + along * e + [0, 0, gh - 0.05]]), 0.011, 6)
    # the sign: a board on two stakes at the cutting's start, its face the texture forestgen draws
    q = np.array([px, py]) - u * (a["cut_len"] - 0.5) + v * (a["cut_half"] + 1.6)
    zg = surface_z(q[0], q[1], z0)
    for t in (-0.42, 0.42):
        stake = q + v * t
        beam(wood, np.r_[stake, zg - 0.3], np.r_[stake, zg + 1.25], 0.07, 0.07, rough=0.02)
    face_c = np.r_[q - u * 0.05, zg + 1.0]
    lean = np.r_[0, 0, 1.0]
    sx, sz = np.r_[v * 0.5, 0.0], lean * 0.3
    # facing out of the cutting, to whoever comes to it (its left edge at +v's side, as they see it)
    corners = [face_c + sx - sz, face_c - sx - sz, face_c - sx + sz, face_c + sx + sz]
    wood.add(face_c + np.r_[u * 0.015, 0], (0.03, 1.02, 0.62), a["heading"], rough=0.005)
    sign = mesh_object("AditSign", corners, [4], [0, 1, 2, 3], [[0, 0], [1, 0], [1, 1], [0, 1]], parent, smooth=False)
    # a painted plate on the left wall by each spad: its name, for whoever comes with a lamp
    made = [sign]
    for name, x, y in a["marks"]:
        i = int(np.argmin(np.hypot(c[:, 0] - x, c[:, 1] - y)))
        wall, inward = _on_wall(a, i, 1, 1.5, c, left, floor)
        p0 = wall + inward * 0.02
        along_w = np.r_[tang[i], 0]
        quad = [p0 - along_w * 0.14 - [0, 0, 0.08], p0 + along_w * 0.14 - [0, 0, 0.08], p0 + along_w * 0.14 + [0, 0, 0.08], p0 - along_w * 0.14 + [0, 0, 0.08]]
        if float(np.cross(quad[1] - quad[0], quad[3] - quad[0]) @ inward) < 0:
            quad = [quad[1], quad[0], quad[3], quad[2]]
        made.append(mesh_object(f"AditNo_{name}", quad, [4], [0, 1, 2, 3], [[0, 0], [1, 0], [1, 1], [0, 1]], parent, smooth=False))
    # the kibble: rope from the windlass's barrel down the shaft, its bucket hanging a third of the way down
    k0 = a["shaft_at"]
    sc = c[k0]
    top = a["shaft_top"] + 0.85
    down = top - (top - (floor[k0] + H)) * 0.35
    rope.add(np.array([[sc[0], sc[1], top - 0.1], [sc[0], sc[1], down + 0.45]]), 0.012, 6)
    iron.add(np.array([[sc[0], sc[1], down], [sc[0], sc[1], down + 0.4]]), np.array([0.17, 0.21]), 16, caps=False)
    iron.add(np.array([[sc[0], sc[1], down + 0.005], [sc[0], sc[1], down + 0.012]]), 0.17, 16)
    iron.add(np.array([[sc[0] - 0.2, sc[1], down + 0.4], [sc[0], sc[1], down + 0.6], [sc[0] + 0.2, sc[1], down + 0.4]]), 0.008, 6)
    # a stop block where the rails end on the spoil heap
    end = np.array([px, py]) - u * (a["cut_len"] + 2.3)
    ze = surface_z(end[0], end[1], z0)
    beam(wood, np.r_[end - v * 0.55, ze + 0.15], np.r_[end + v * 0.55, ze + 0.15], 0.25, 0.25)
    made += [handles.object("AditHandles", parent), heads.object("AditTools", parent),
             wood.object("AditWoodwork", parent), iron.object("AditIronwork", parent), rope.object("AditRope", parent)]
    return made


def adit_control(a, parent):
    """Survey control in open sky for the traverse in: a brass disc set in a concrete block flush with the
    ground, a yellow witness post beside it. Where each disc's centre is goes into MEASURED (adit_control)."""
    conc, disc, post = Tubes(0.5), Tubes(0.1), Stones(0.5, sharp=True)
    found = []
    for name, x, y in a["control"]:
        z = surface_z(x, y, ground_height(x, y))
        conc.add(np.array([[x, y, z - 0.45], [x, y, z + 0.02]]), 0.16, 16)
        disc.add(np.array([[x, y, z + 0.02], [x, y, z + 0.028]]), 0.045, 20)
        ang = rng.uniform(0, 2 * math.pi)
        w = np.array([x + 0.7 * math.cos(ang), y + 0.7 * math.sin(ang)])
        zw = surface_z(*w, z)
        beam(post, np.r_[w, zw - 0.4], np.r_[w, zw + 1.1], 0.08, 0.08, rough=0.01)
        found.append({"name": name, "disc": [round(float(x), 4), round(float(y), 4), round(z + 0.028, 4)]})
    MEASURED["adit_control"] = found
    return [o for o in (conc.object("AditControlConcrete", parent), disc.object("AditControlDisc", parent),
                        post.object("AditWitness", parent)) if o]


#: A convergence ring's prisms: (name, angle up from the left wall, how much of the ring's closure it moved).
PRISMS = (("LW", 0.0, 1.0), ("LS", 50.0, 0.8), ("C", 90.0, 0.6), ("RS", 130.0, 0.8), ("RW", 180.0, 1.0))


def adit_prisms(a, parent, rock):
    """Convergence monitoring: at each ring a monitoring prism on a bracket bolted to the rock at the walls,
    shoulders and crown, facing out along the tunnel to a total station's set-ups. MEASURED (adit_prisms)
    has each prism's centre now, and where it was when put in (the ring has closed since: walls in,
    crown down, by the plan's millimetres): their difference is what a monitoring survey finds."""
    from mathutils.bvhtree import BVHTree

    bvh = BVHTree.FromObject(rock, bpy.context.evaluated_depsgraph_get())
    c, tang, left, s = _frame(a)
    floor = np.asarray(a["floor"], float)
    housing, glass, brackets = Tubes(0.1), Tubes(0.1), Tubes(0.2)
    found = []
    for k, (at, closed) in enumerate(a["rings"]):
        i = int(np.argmin(np.abs(s - at)))
        axis = np.array([c[i, 0], c[i, 1], floor[i] + 1.2])
        t3 = np.r_[tang[i], 0.0]
        for name, ang, share in PRISMS:
            d = np.r_[left[i] * math.cos(math.radians(ang)), math.sin(math.radians(ang))]
            hit = bvh.ray_cast(Vector(axis), Vector(d))
            if hit[0] is None:
                continue
            wall = np.array(hit[0])
            p = wall - d * 0.12
            brackets.add(np.array([wall + d * 0.03, p]), 0.009, 6)
            housing.add(np.array([p + t3 * 0.022, p - t3 * 0.022]), 0.032, 16)
            glass.add(np.array([p - t3 * 0.022, p - t3 * 0.026]), 0.024, 16)
            moved = d * closed / 1000 * share  # it has moved in (towards the axis) by this since it was put in
            found.append({"name": f"R{k + 1}{name}", "chainage_m": round(float(at), 2),
                          "now": [round(float(v), 4) for v in p], "installed": [round(float(v), 4) for v in p + moved],
                          "moved_mm": round(closed * share, 1)})
    MEASURED["adit_prisms"] = found
    return [o for o in (housing.object("AditPrisms", parent), glass.object("AditPrismGlass", parent),
                        brackets.object("AditPrismBrackets", parent)) if o]


def adit_settlement(a, parent):
    """Settlement points on the hill over the tunnel: a nail in the top of a peg driven flush, a strip of
    flagging tape tied to it. Where each nail's head is goes into MEASURED (adit_settlement)."""
    pegs, nails, tape = Stones(0.3, sharp=True), Tubes(0.1), Stones(0.2, sharp=True)
    found = []
    for name, x, y in a["settlement"]:
        z = surface_z(x, y, ground_height(x, y))
        beam(pegs, np.array([x, y, z - 0.35]), np.array([x, y, z + 0.06]), 0.05, 0.05, rough=0.01)
        nails.add(np.array([[x, y, z + 0.06], [x, y, z + 0.068]]), 0.007, 8)
        ang = rng.uniform(0, 2 * math.pi)
        tape.add(np.array([x + 0.03 * math.cos(ang), y + 0.03 * math.sin(ang), z - 0.05]), (0.02, 0.003, 0.28), ang,
                 tilt=(rng.normal(0, 0.3), 0.0), rough=0.0)
        found.append({"name": name, "nail": [round(float(x), 4), round(float(y), 4), round(z + 0.068, 4)]})
    MEASURED["adit_settlement"] = found
    return [o for o in (pegs.object("AditPegs", parent), nails.object("AditNails", parent),
                        tape.object("AditFlagging", parent)) if o]


def _dome_z(fu, fv):
    """The cavern's roof over its floor, as a share of its height, at (fu, fv): shares of its half length and
    half width from its middle. Steep walls, a flattish crown."""
    r = min(math.hypot(fu, fv), 1.0)
    return (1 - r ** 2.6) ** 0.42


def adit_cavern(a, parent):
    """The stope at the tunnel's end, where the reef was worked out: a rough rock dome (steep walls, its
    crown CAVE_RZ up) opening off the tunnel, its floor strewn with rubble fallen from the walls, the
    quartz across it, two old stulls (logs wedged wall to wall). MEASURED (adit_cavern) has its volume,
    floor and crown as dug, for a scan of it to be checked against."""
    from mathutils.bvhtree import BVHTree

    cv = a.get("cavern")
    if not cv:
        return []
    cx, cy, hd, fl = cv
    RX, RY, RZ = a["cave_size"]
    W, WALL, H = a["size"]
    u, v = np.array([math.cos(hd), math.sin(hd), 0.0]), np.array([-math.sin(hd), math.cos(hd), 0.0])
    C = np.array([cx, cy, fl])
    nth, nph = 128, 40  # fine enough that the quartz band along it has smooth edges
    pts = []
    for i in range(nph + 1):  # rings from the floor up to the crown
        ph = (i / nph) * (math.pi / 2)
        for j in range(nth):
            th = 2 * math.pi * j / nth
            r = math.cos(ph) ** 0.42
            p = C + u * RX * r * math.cos(th) + v * RY * r * math.sin(th) + np.array([0, 0, RZ * math.sin(ph) ** 0.85])
            out = p - (C + np.array([0, 0, RZ * 0.35]))
            out /= np.linalg.norm(out)
            pts.append(p + out * _rock_disp(p, 1.8) - np.array([0, 0, 0.12 * (i == 0)]))
    pts = np.array(pts)
    ix = np.arange((nph + 1) * nth).reshape(nph + 1, nth)
    quads = np.stack([ix[:-1], np.roll(ix[:-1], -1, 1), np.roll(ix[1:], -1, 1), ix[1:]], -1).reshape(-1, 4)
    top = len(pts)
    pts = np.vstack([pts, C + np.array([0, 0, RZ])])
    faces = [list(q) for q in quads] + [[int(ix[-1, j]), int(ix[-1, (j + 1) % nth]), top] for j in range(nth)]
    # facing in: flip if the first face looks out
    f0 = pts[faces[0]]
    nrm = np.cross(f0[1] - f0[0], f0[2] - f0[0])
    if float(nrm @ (C + np.array([0, 0, RZ * 0.35]) - f0.mean(0))) < 0:
        faces = [f[::-1] for f in faces]
    # open where the tunnel comes in: its end and section
    c, tang, left, s = _frame(a)
    E = np.r_[c[-1], np.asarray(a["floor"])[-1]]
    te = np.r_[tang[-1], 0.0]
    le = np.r_[left[-1], 0.0]
    keep = []
    for f in faces:
        q = pts[f].mean(0) - E
        al, ac, z = q @ te, q @ le, q[2]
        arch = WALL + (H - WALL) * math.sqrt(max(0.0, 1 - (ac / (W / 2)) ** 2)) if abs(ac) < W / 2 else WALL
        if -1.5 < al < 1.6 and abs(ac) < W / 2 + 0.25 and z < arch + 0.25:
            continue
        keep.append(f)
    st = np.c_[pts[:, 0] + pts[:, 2] * 0.7, pts[:, 1] - pts[:, 2] * 0.7] / 1.6
    cave = mesh_object("AditCave", pts, [len(f) for f in keep], np.concatenate(keep), st, parent)
    made = [cave]
    vein = MEASURED.get("adit_vein")
    if vein:  # the reef on its walls: faces near the plane the tunnel's quartz is on, a centimetre in
        dip, dd = math.radians(vein["dip_deg"]), math.radians(vein["dip_direction_deg"])
        n = np.array([math.sin(dip) * math.sin(dd), math.sin(dip) * math.cos(dd), math.cos(dip)])
        o = np.asarray(vein["through"], float)
        qf = [f for f in keep if abs((pts[f].mean(0) - o) @ n + 0.05 * _noise.noise(Vector(pts[f].mean(0) * 0.8))) < 0.18]
        if qf:
            order = sorted({k for f in qf for k in f})
            at = {k: i for i, k in enumerate(order)}
            qp = pts[order] + (C + np.array([0, 0, RZ * 0.35]) - pts[order]) * 0.004
            made.append(mesh_object("AditQuartzCave", qp, [len(f) for f in qf], np.concatenate([[at[k] for k in f] for f in qf]),
                                    st[order], parent))
    # its floor, out under its walls; rubble along them
    rs, ths = np.linspace(0, 1.08, 14), np.linspace(0, 2 * math.pi, nth, endpoint=False)
    fp = [C + np.array([0, 0, 0.02])]
    for r in rs[1:]:
        for th in ths:
            p = C + u * RX * r * math.cos(th) + v * RY * r * math.sin(th)
            pile = 0.35 * max(0.0, (r - 0.72) / 0.36) ** 1.5 * (0.6 + 0.4 * _noise.noise(Vector((th * 2, 1.3, 0.0))))
            fp.append(p + np.array([0, 0, 0.02 + 0.03 * _noise.noise(Vector(p * 1.5)) + pile]))
    fp = np.array(fp)
    ff = [[0, 1 + j, 1 + (j + 1) % nth] for j in range(nth)]  # facing up: walked on
    for k in range(len(rs) - 2):
        b0, b1 = 1 + k * nth, 1 + (k + 1) * nth
        ff += [[b0 + j, b1 + j, b1 + (j + 1) % nth, b0 + (j + 1) % nth] for j in range(nth)]
    made.append(mesh_object("AditCaveFloor", fp, [len(f) for f in ff], np.concatenate(ff), fp[:, :2] / 1.5, parent))
    rubble = Stones(0.6)
    for _ in range(90):
        th, r = rng.uniform(0, 2 * math.pi), rng.uniform(0.7, 0.98)
        size = np.array([rng.uniform(0.12, 0.5), rng.uniform(0.1, 0.4), rng.uniform(0.08, 0.3)])
        p = C + u * RX * r * math.cos(th) + v * RY * r * math.sin(th)
        rubble.add(p + np.array([0, 0, 0.1 + 0.3 * (r - 0.7)]), size, rng.uniform(0, 6.3), (rng.normal(0, 0.4), rng.normal(0, 0.4)))
    made.append(rubble.object("AditCaveRubble", parent))
    # two stulls, logs wedged across from wall to wall high up, found by rays across
    bvh = BVHTree.FromObject(cave, bpy.context.evaluated_depsgraph_get())
    stulls = Tubes(0.6)
    for at, z in ((-1.2, 3.1), (1.6, 2.9)):
        mid = C + u * at + np.array([0, 0, z])
        ends = []
        for sg in (-1, 1):
            hit = bvh.ray_cast(Vector(mid), Vector(v * sg))
            ends.append(np.array(hit[0]) + v * sg * 0.15 if hit[0] is not None else mid + v * sg * RY)
        stulls.add(np.array(ends), 0.13, 12)
    made.append(stulls.object("AditStulls", parent))
    # what it holds, as dug: rays up from its floor to its roof every 0.25 m
    vol, area, crown = 0.0, 0.0, 0.0
    for fu in np.arange(-1, 1, 0.25 / RX):
        for fv in np.arange(-1, 1, 0.25 / RY):
            if fu * fu + fv * fv > 1:
                continue
            p = C + u * RX * fu + v * RY * fv + np.array([0, 0, 0.05])
            hit = bvh.ray_cast(Vector(p), Vector((0, 0, 1)))
            if hit[0] is None:
                continue
            h = float(hit[0].z) - fl
            vol += h * 0.0625
            area += 0.0625
            crown = max(crown, h)
    MEASURED["adit_cavern"] = {"volume_m3": round(vol, 1), "floor_m2": round(area, 1), "crown_m": round(crown, 2)}
    return made
