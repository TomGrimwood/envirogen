# The woodcutter's hut, for make_features.py (run in its namespace by exec, as chapel.py, adit.py and shed.py
# are: it uses its helpers, `job`, `rng`, Stones, Tubes, beam, frame, group, mesh_object, log, CATEGORY).
#
# Weatherboards lapped on a timber frame, up on piles; a door ajar in its front, windows of the chapel's
# pale green leaded quarries (Glass_<key>, the build draws them); a corrugated-iron gable roof, its ridge
# along the front, barge boards and fascias; a stovepipe; inside, a lining and a lantern (its light the
# build's). Round it: split wood stacked along one end, a chopping block with an axe in it and chips, a
# sawhorse with a log on it, a rain barrel.

import math

import numpy as np

CATEGORY.update({"HutBoards": (0.62, 0.55, 0.45), "HutFrame": (0.4, 0.3, 0.2), "HutRoof": (0.5, 0.35, 0.28),
                 "HutLogs": (0.65, 0.5, 0.33), "HutLining": (0.3, 0.24, 0.18), "HutFlue": (0.6, 0.6, 0.62),
                 "HutAxe": (0.35, 0.35, 0.38), "Glass_hut": (0.6, 0.8, 0.6)})


class _HutFrame:
    def __init__(self, hj):
        self.o = np.array(hj["centre"], float)
        self.al = np.r_[hj["along"], 0.0]
        self.out = np.r_[hj["out"], 0.0]
        self.up = np.array([0, 0, 1.0])

    def w(self, a, o, z):
        """A point: `a` along the front (to the right facing out), `o` out of the front, `z` over the ground."""
        return self.o + self.al * a + self.out * o + self.up * z


def _walls(W, D):
    """Each wall: (name, start (a, o), direction (a, o), length, outward (a, o))."""
    return {"front": ((-W / 2, D / 2), (1, 0), W, (0, 1)), "back": ((-W / 2, -D / 2), (1, 0), W, (0, -1)),
            "left": ((-W / 2, -D / 2), (0, 1), D, (-1, 0)), "right": ((W / 2, -D / 2), (0, 1), D, (1, 0))}


def _wall_point(F, wall, s, z, off=0.0):
    (a0, o0), (da, do), _, (na, no) = wall
    return F.w(a0 + da * s + na * off, o0 + do * s + no * off, z)


def _openings(hj):
    """Each wall's openings, (from, to along it, bottom, top over the ground): its windows, the door."""
    W, D, FL, WALL, PITCH, EAVES = hj["size"]
    openings = {k: [] for k in _walls(W, D)}
    for wall, s, sill, w, h, key in hj["windows"]:
        openings[wall].append((s - w / 2 - 0.06, s + w / 2 + 0.06, FL + sill - 0.08, FL + sill + h + 0.08))
    dw, ds, dwid, dh = hj["door"]
    openings[dw].append((ds - dwid / 2 - 0.05, ds + dwid / 2 + 0.05, FL - 0.02, FL + dh + 0.06))
    return openings


def hut_walls(hj, F, parent):
    W, D, FL, WALL, PITCH, EAVES = hj["size"]
    tanp = math.tan(math.radians(PITCH))
    walls = _walls(W, D)
    openings = _openings(hj)
    dw, ds, dwid, dh = hj["door"]
    boards, timber = Stones(1.2, sharp=True), Stones(0.8, sharp=True)
    for name, wall in walls.items():
        (a0, o0), (da, do), length, (na, no) = wall
        gable = name in ("left", "right")
        for z in np.arange(FL - 0.3, FL + WALL + (D / 2 * tanp if gable else 0) + 0.01, 0.17):
            lo, hi = 0.0, length
            if gable and z + 0.2 > FL + WALL:  # the gable narrows up to the ridge: each board as wide as
                half = D / 2 - (z + 0.2 - FL - WALL) / tanp - 0.04  # the roof is over its top edge
                lo, hi = D / 2 - half, D / 2 + half
                if hi - lo < 0.15:
                    continue
            spans = [(lo, hi)]
            for s0, s1, z0, z1 in openings[name]:
                if z0 - 0.1 < z < z1:
                    spans = [p for a_, b_ in spans for p in ((a_, min(b_, s0)), (max(a_, s1), b_)) if p[1] - p[0] > 0.04]
            for a_, b_ in spans:
                p0, p1 = _wall_point(F, wall, a_, z + 0.1, 0.03), _wall_point(F, wall, b_, z + 0.1, 0.03)
                # a weatherboard: 20 cm, its foot standing out over the board below (lapped)
                boards.add((p0 + p1) / 2, (float(np.linalg.norm(p1 - p0)), 0.022, 0.2), 0.0, rough=0.004,
                           rot=frame(p1 - p0) @ _tilt(0.09))
        for s in (0.0, length):  # corner boards
            q = _wall_point(F, wall, s, 0, 0.05)
            beam(timber, q + np.array([0, 0, FL - 0.32]), q + np.array([0, 0, FL + WALL]), 0.1, 0.1, rough=0.01)
    # window and door frames, sills
    glass = []
    for wall_name, s, sill, w, h, key in hj["windows"]:
        wall = walls[wall_name]
        z0, z1 = FL + sill, FL + sill + h
        for ss in (s - w / 2 - 0.035, s + w / 2 + 0.035):
            beam(timber, _wall_point(F, wall, ss, z0 - 0.04, 0.05), _wall_point(F, wall, ss, z1 + 0.04, 0.05), 0.07, 0.09)
        for zz in (z0 - 0.035, z1 + 0.035):
            beam(timber, _wall_point(F, wall, s - w / 2 - 0.08, zz, 0.05), _wall_point(F, wall, s + w / 2 + 0.08, zz, 0.05), 0.07, 0.09)
        beam(timber, _wall_point(F, wall, s - w / 2 - 0.12, z0 - 0.09, 0.1), _wall_point(F, wall, s + w / 2 + 0.12, z0 - 0.09, 0.1),
             0.16, 0.04)  # the sill, standing out to shed the rain
        # the glass: its picture's left edge at the window's left as seen from outside
        quad = [_wall_point(F, wall, s - w / 2, z0, 0.0), _wall_point(F, wall, s + w / 2, z0, 0.0),
                _wall_point(F, wall, s + w / 2, z1, 0.0), _wall_point(F, wall, s - w / 2, z1, 0.0)]
        if wall_name in ("back", "left"):  # these run right to left as seen from outside
            quad = [quad[1], quad[0], quad[3], quad[2]]
        glass.append(mesh_object(f"Glass_{key}", quad, [4], [0, 1, 2, 3], [[0, 0], [1, 0], [1, 1], [0, 1]], parent, smooth=False))
    wall = walls[dw]
    for ss in (ds - dwid / 2 - 0.04, ds + dwid / 2 + 0.04):
        beam(timber, _wall_point(F, wall, ss, FL, 0.05), _wall_point(F, wall, ss, FL + dh + 0.05, 0.05), 0.08, 0.1)
    beam(timber, _wall_point(F, wall, ds - dwid / 2 - 0.1, FL + dh + 0.06, 0.05), _wall_point(F, wall, ds + dwid / 2 + 0.1, FL + dh + 0.06, 0.05), 0.08, 0.1)
    return boards.object("HutBoards", parent), timber.object("HutFrame", parent), glass


def _tilt(a):
    """A small turn about a board's length (x): lapped boards lean out at their foot."""
    return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])


def hut_door(hj, F, parent):
    """The door: vertical boards on ledges and a brace, standing ajar into the hut; two steps up to it."""
    W, D, FL, WALL, PITCH, EAVES = hj["size"]
    dw, ds, dwid, dh = hj["door"]
    side = hj["side"]
    wall = _walls(W, D)[dw]
    hinge_s = ds + side * dwid / 2 * (-1)  # the hinge on the side nearer the hut's corner
    hinge = _wall_point(F, wall, hinge_s, FL + 0.02, -0.02)
    ang = math.radians(35) * (1 if side > 0 else -1)
    toward = F.al * (1 if hinge_s < ds else -1)  # from the hinge across the doorway
    leaf_dir = toward * math.cos(ang) - F.out * abs(math.sin(ang))  # swung in
    door = Stones(0.8, sharp=True)
    n = 5
    for k in range(n):
        c = hinge + leaf_dir * (dwid * (k + 0.5) / n) + np.array([0, 0, dh / 2])
        door.add(c, (dwid / n - 0.006, 0.03, dh), math.atan2(leaf_dir[1], leaf_dir[0]), rough=0.004)
    for z in (0.25, dh - 0.25):  # ledges, inside
        q0 = hinge + np.array([0, 0, z]) + np.cross(np.array([0, 0, 1.0]), leaf_dir) * 0.03
        beam(door, q0 + leaf_dir * 0.05, q0 + leaf_dir * (dwid - 0.05), 0.1, 0.025)
    for k, (o, z) in enumerate(((D / 2 + 0.3, FL * 0.66), (D / 2 + 0.58, FL * 0.33))):  # steps
        c = F.w(ds - W / 2 + (0 if dw == "front" else 0), o, z - 0.04)
        door.add(c, (dwid + 0.3, 0.28, 0.06), math.atan2(F.al[1], F.al[0]), rough=0.01)
    return door.object("HutDoor", parent)


def hut_base(hj, F, parent):
    """Piles under it, bearers on them, a floor; a lining inside, so its windows show a room."""
    W, D, FL, WALL, PITCH, EAVES = hj["size"]
    wood, lining = Tubes(0.6), Stones(1.0, sharp=True)
    for a in (-W / 2 + 0.15, 0.0, W / 2 - 0.15):
        for o in (-D / 2 + 0.15, D / 2 - 0.15):
            wood.add(np.array([F.w(a, o, -0.3), F.w(a, o, FL - 0.12)]), 0.09, 8)
    beams = Stones(0.8, sharp=True)
    for o in (-D / 2 + 0.15, D / 2 - 0.15):
        beam(beams, F.w(-W / 2 + 0.05, o, FL - 0.08), F.w(W / 2 - 0.05, o, FL - 0.08), 0.1, 0.12)
    lining.add(F.w(0, 0, FL - 0.01), (W - 0.1, D - 0.1, 0.03), math.atan2(F.al[1], F.al[0]), rough=0.0)  # floor
    openings = _openings(hj)
    for name, ((a0, o0), (da, do), length, (na, no)) in _walls(W, D).items():  # the walls' inner face,
        yaw = math.atan2(F.al[1] * da + F.out[1] * do, F.al[0] * da + F.out[0] * do)  # open at the windows, the door

        def panel(s0, s1, z0, z1):
            if s1 - s0 > 0.02 and z1 - z0 > 0.02:
                c = F.w(a0 + da * (s0 + s1) / 2 - na * 0.03, o0 + do * (s0 + s1) / 2 - no * 0.03, (z0 + z1) / 2)
                lining.add(c, (s1 - s0, 0.02, z1 - z0), yaw, rough=0.0)

        at = 0.04
        for s0, s1, z0, z1 in sorted(openings[name]):
            panel(at, s0, FL, FL + WALL)  # the wall up to the opening
            panel(s0, s1, FL, z0)  # under it
            panel(s0, s1, z1, FL + WALL)  # over it
            at = s1
        panel(at, length - 0.04, FL, FL + WALL)
    return [wood.object("HutPiles", parent), beams.object("HutBearers", parent), lining.object("HutLining", parent)]


def hut_roof(hj, F, parent):
    """Corrugated iron on two slopes from a ridge along the front, overhanging at the eaves and gables;
    a ridge cap, barge boards up the gables, fascias along the eaves; the stovepipe out through the back."""
    W, D, FL, WALL, PITCH, EAVES = hj["size"]
    tanp = math.tan(math.radians(PITCH))
    ridge = FL + WALL + D / 2 * tanp
    a_s = np.arange(-W / 2 - 0.25, W / 2 + 0.2501, 0.019)
    run = D / 2 + EAVES
    o_s = np.linspace(0.0, run, 9)
    pts, faces, sts, n = [], [], [], 0
    nrm_up, nrm_out = math.cos(math.radians(PITCH)), math.sin(math.radians(PITCH))
    for sgn in (1, -1):
        grid = []
        for o in o_s:
            for a in a_s:
                wave = 0.009 * math.sin(2 * math.pi * a / 0.076) + 0.012
                grid.append(F.w(a, sgn * (o + wave * nrm_out), ridge + 0.04 - o * tanp + wave * nrm_up))
        m = len(a_s)
        ix = np.arange(len(o_s) * m).reshape(len(o_s), m) + n
        q = np.stack([ix[:-1, :-1], ix[:-1, 1:], ix[1:, 1:], ix[1:, :-1]], -1).reshape(-1, 4)
        faces.append(q if sgn > 0 else q[:, ::-1])
        pts.append(np.array(grid))
        sts.append(np.stack(np.meshgrid(a_s, o_s), -1).reshape(-1, 2) / 1.2)
        n += len(grid)
    Q = np.vstack(faces)
    roof = mesh_object("HutRoof", np.vstack(pts), np.full(len(Q), 4), Q.ravel(), np.vstack(sts), parent)
    trim, flue = Stones(0.8, sharp=True), Tubes(0.4)
    beam(trim, F.w(-W / 2 - 0.27, 0, ridge + 0.07), F.w(W / 2 + 0.27, 0, ridge + 0.07), 0.3, 0.012, rough=0.0)  # ridge cap
    for a in (-W / 2 - 0.24, W / 2 + 0.24):  # barge boards
        for sgn in (1, -1):
            beam(trim, F.w(a, 0, ridge - 0.06), F.w(a, sgn * run, ridge - 0.06 - run * tanp), 0.03, 0.18)
    for sgn in (1, -1):  # fascias
        beam(trim, F.w(-W / 2 - 0.25, sgn * run, ridge - run * tanp - 0.08), F.w(W / 2 + 0.25, sgn * run, ridge - run * tanp - 0.08), 0.03, 0.16)
    fa = -hj["side"] * (W / 2 - 0.7)  # the stove at the end away from the woodpile, its pipe out the back slope
    flue.add(np.array([F.w(fa, -0.7, FL + 1.6), F.w(fa, -0.7, ridge + 0.75)]), 0.075, 14)
    flue.add(np.array([F.w(fa, -0.7, ridge + 0.75), F.w(fa, -0.7, ridge + 0.85)]), np.array([0.075, 0.16]), 14)
    flue.add(np.array([F.w(fa, -0.7, ridge + 0.85), F.w(fa, -0.7, ridge + 0.95)]), np.array([0.16, 0.02]), 14)
    return [roof, trim.object("HutTrim", parent), flue.object("HutFlue", parent)]


def hut_yard(hj, F, parent):
    """Split wood stacked along the end the woodpile is on, a chopping block with an axe in it and chips
    round it, a sawhorse with a log on it, a rain barrel at the other end; a lantern hung inside."""
    W, D, FL, WALL, PITCH, EAVES = hj["size"]
    side = hj["side"]
    logs, iron, chips, sawn = Tubes(0.4), Stones(0.3, sharp=True), Stones(0.2, sharp=True), Stones(0.6, sharp=True)
    lamp_metal, lamp_glass, flames = Tubes(0.2), Tubes(0.2), Tubes(1.0)
    a = side * (W / 2 + 0.42)
    for z in np.arange(0.07, 1.35, 0.12):
        for o in np.arange(-D / 2 + 0.25, D / 2 - 0.2, 0.13):
            if z > 1.1 and rng.random() < 0.4:
                continue
            r = rng.uniform(0.05, 0.075)
            q = F.w(a + rng.normal(0, 0.02), o + rng.normal(0, 0.01), z + rng.normal(0, 0.01))
            logs.add(np.array([q - F.al * 0.22, q + F.al * 0.22]), r, int(rng.choice([4, 5, 6])))
    c = F.w(side * 1.4, D / 2 + 2.3, 0.0)  # the chopping block, the axe in it
    logs.add(np.array([c - np.array([0, 0, 0.05]), c + np.array([0, 0, 0.48])]), 0.24, 14)
    top = c + np.array([0.04, 0.0, 0.48])
    beam(sawn, top + np.array([0, 0, 0.02]), top + F.out * 0.55 + np.array([0, 0, 0.35]), 0.035, 0.03, rough=0.005)  # its haft
    iron.add(top + np.array([0, 0, 0.03]), (0.18, 0.025, 0.11), math.atan2(F.out[1], F.out[0]), rough=0.0)
    for _ in range(90):  # chips round it
        q = c + np.r_[rng.normal(0, 0.6, 2), 0.0]
        chips.add(q + np.array([0, 0, 0.01]), (rng.uniform(0.03, 0.1), rng.uniform(0.02, 0.05), 0.012), rng.uniform(0, 6.3),
                  (rng.normal(0, 0.2), rng.normal(0, 0.2)), rough=0.0)
    s = F.w(-side * (W / 2 + 1.2), D / 2 + 1.6, 0.0)  # the sawhorse and a log on it, out past the corner
    for k in (-0.35, 0.35):
        p = s + F.al * k
        for sg in (-1, 1):
            beam(sawn, p + F.out * sg * 0.32, p + np.array([0, 0, 0.75]) - F.out * sg * 0.05, 0.06, 0.06, rough=0.005)
    beam(sawn, s - F.al * 0.45 + np.array([0, 0, 0.7]), s + F.al * 0.45 + np.array([0, 0, 0.7]), 0.07, 0.07)
    logs.add(np.array([s - F.al * 0.8 + np.array([0, 0, 0.85]), s + F.al * 0.9 + np.array([0, 0, 0.83])]), 0.11, 12)
    b = F.w(-side * (W / 2 + 0.4), -D / 2 + 0.45, 0.0)  # the rain barrel
    logs.add(np.array([b, b + np.array([0, 0, 0.85])]), np.array([0.27, 0.3]), 18, caps=False)
    logs.add(np.array([b + np.array([0, 0, 0.02]), b + np.array([0, 0, 0.05])]), 0.27, 18)
    for z in (0.15, 0.7):
        lamp_metal.add(np.array([b + np.array([0, 0, z]), b + np.array([0, 0, z + 0.04])]), 0.3, 18, caps=False)
    lt = F.w(0.0, 0.0, FL + 1.95)  # the lantern, hung from the roof
    lamp_metal.add(np.array([lt + np.array([0, 0, 0.12]), lt + np.array([0, 0, 0.5])]), 0.004, 6)
    lamp_metal.add(np.array([lt + np.array([0, 0, 0.08]), lt + np.array([0, 0, 0.13])]), np.array([0.07, 0.02]), 10)
    lamp_glass.add(np.array([lt - np.array([0, 0, 0.07]), lt + np.array([0, 0, 0.08])]), 0.055, 12)
    flames.add(np.array([lt - np.array([0, 0, 0.03]), lt, lt + np.array([0, 0, 0.03])]), np.array([0.004, 0.009, 0.001]), 10)
    return [o for o in (logs.object("HutLogs", parent), iron.object("HutAxe", parent), chips.object("HutChips", parent),
                        sawn.object("HutSawn", parent),
                        lamp_metal.object("LanternMetal_hut", parent), lamp_glass.object("LanternGlass_hut", parent),
                        flames.object("Flames_hut", parent)) if o]


def hut():
    """The hut, if the job has one, with random numbers of its own: what else is made stays as it was."""
    global rng
    hj = job.get("hut")
    if not hj:
        return []
    shared, rng = rng, np.random.default_rng(job["seed"] + 3900)
    try:
        parent = group("Hut", FEATURES)
        F = _HutFrame(hj)
        boards, frame_ob, glass = hut_walls(hj, F, parent)
        made = [boards, frame_ob, *glass, hut_door(hj, F, parent)]
        made += hut_base(hj, F, parent) + hut_roof(hj, F, parent) + hut_yard(hj, F, parent)
        made = [o for o in made if o]
        log(f"hut: {sum(len(o.data.polygons) for o in made):,} faces")
        return made
    finally:
        rng = shared
