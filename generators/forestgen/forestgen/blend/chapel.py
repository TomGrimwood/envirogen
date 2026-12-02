# forestgen's Blender step: the mountain chapel and its cloister (sitework.Church), wall by wall.
# Run inside make_features.py (exec'd there): it uses its helpers (mesh_object, bake, Stones, Tubes, beam,
# frame, group, rng, log, ground_height, WINTER). The chapel's job (job["chapel"]) gives every wall in the
# world (a, b, thickness, top, finishes, openings), the tower, the roofs, floors, furniture and lights.

# --------------------------------------------------------------------------- walls


class Wall:
    def __init__(self, ch, w):
        self.ch, self.w = ch, w
        self.a, self.b = np.asarray(w["a"], float), np.asarray(w["b"], float)
        self.u = (self.b - self.a) / np.linalg.norm(self.b - self.a)
        self.n = np.array([self.u[1], -self.u[0]])  # outward
        self.span = float(w["span"])
        self.G = ch["ground"]
        self.t = w["thick"]

    def top_at(self, s):
        s = np.asarray(s, float)
        kind, *h = self.w["top"]
        if kind == "flat":
            return np.full_like(s, h[0])
        if kind == "lean":
            return h[0] + (h[1] - h[0]) * s / self.span
        return h[0] + (h[1] - h[0]) * (1 - np.abs(2 * s / self.span - 1)) - 0.02

    def world(self, s, z, off=0.0):
        s, z, off = np.broadcast_arrays(np.asarray(s, float), np.asarray(z, float), np.asarray(off, float))
        xy = self.a[None] + np.outer(s.ravel(), self.u) + np.outer(off.ravel(), self.n)
        return np.c_[xy, self.G + z.ravel()].reshape(*s.shape, 3)


def hole_half(o, z):
    """Half an opening's width at height z (above the chapel's ground), 0 where it is not open."""
    w, sill, spring, arch = o["width"], o["sill"], o["spring"], o["arch"]
    if arch == "circle":
        dz = z - spring
        return math.sqrt(max((w / 2) ** 2 - dz * dz, 0.0)) if abs(dz) < w / 2 else 0.0
    if z < sill:
        return 0.0
    if z <= spring:
        return w / 2
    if arch == "flat":
        return 0.0
    dz = z - spring
    if arch == "pointed":
        return max(math.sqrt(max(w * w - dz * dz, 0.0)) - w / 2, 0.0)
    return math.sqrt(max((w / 2) ** 2 - dz * dz, 0.0))


def outline(o, grow=0.0, n=40):
    """An opening's outline, (s offsets, z), going round it; `grow` makes it that much bigger."""
    w, sill, spring, arch = o["width"] + 2 * grow, o["sill"] - grow, o["spring"], o["arch"]
    if arch == "circle":
        a = np.linspace(0, 2 * math.pi, 2 * n + 1)[:-1]
        return (w / 2) * np.cos(a), spring + (w / 2) * np.sin(a)
    if arch == "flat":
        top = spring + grow
        return np.array([-w / 2, w / 2, w / 2, -w / 2]), np.array([sill, sill, top, top])
    if arch == "round":
        a = np.linspace(0, math.pi, n)
        return np.r_[-w / 2, w / 2, (w / 2) * np.cos(a)], np.r_[sill, sill, spring + (w / 2) * np.sin(a)]
    a = np.linspace(0, math.pi / 3, n // 2)
    right = (-w / 2 + w * np.cos(a), spring + w * np.sin(a))
    left = (w / 2 - w * np.cos(a[::-1]), spring + w * np.sin(a[::-1]))
    return np.r_[-w / 2, w / 2, right[0], left[0][1:]], np.r_[sill, sill, right[1], left[1][1:]]


def _prism(name, ring_lo, ring_hi):
    """A closed prism between two rings of points (the same count, in order)."""
    bm = bmesh.new()
    lo = [bm.verts.new(p) for p in ring_lo]
    hi = [bm.verts.new(p) for p in ring_hi]
    m = len(lo)
    bm.faces.new(lo[::-1])
    bm.faces.new(hi)
    for k in range(m):
        bm.faces.new([lo[k], lo[(k + 1) % m], hi[(k + 1) % m], hi[k]])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    SCENE.collection.objects.link(ob)
    return ob


def _cut(ob, cutters):
    for co in cutters:
        mod = ob.modifiers.new("cut", "BOOLEAN")
        mod.operation, mod.solver, mod.object = "DIFFERENCE", "EXACT", co
    bake(ob)
    for co in cutters:
        bpy.data.objects.remove(co)


def _uv_planar(ob, origin, along, tile):
    """Texture coordinates by which way each face points: on the wall's faces along it and up, on the reveals
    of its openings across the wall's thickness and up, on sills and soffits along it and across. So a
    reveal is not one streak of the texture stretched through it."""
    me = ob.data
    loops = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", loops)
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    p = co.reshape(-1, 3)[loops]
    nf = np.empty(len(me.polygons) * 3, np.float32)
    me.polygons.foreach_get("normal", nf)
    nf = nf.reshape(-1, 3)
    starts = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_start", starts)
    totals = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_total", totals)
    n_loop = np.repeat(nf, totals, axis=0)
    across = np.array([-along[1], along[0]])
    s = (p[:, :2] - origin) @ along
    d = (p[:, :2] - origin) @ across
    z = p[:, 2]
    a_along = np.abs(n_loop[:, :2] @ along)
    a_up = np.abs(n_loop[:, 2])
    uv = np.c_[s, z]
    uv = np.where((a_along > 0.6)[:, None], np.c_[d + 0.37, z], uv)
    uv = np.where((a_up > 0.6)[:, None], np.c_[s, d + 0.61], uv)
    me.uv_layers.new(name="st").data.foreach_set("uv", (uv / tile).astype(np.float32).ravel())


def wall_slab(W: Wall, off_lo, off_hi, name, parent, tile, extra=()):
    s = np.linspace(0, W.span, 2 if W.w["top"][0] == "flat" else 33)
    top = W.top_at(s)
    poly = [(0.0, -0.3), (W.span, -0.3)] + list(zip(s[::-1], top[::-1]))
    lo = [W.world(a, b, off_lo).ravel() for a, b in poly]
    hi = [W.world(a, b, off_hi).ravel() for a, b in poly]
    ob = _prism(name, lo, hi)
    ob.parent = parent
    cutters = []
    for o in W.w["openings"]:
        ss, zs = outline(o)
        a_ = [W.world(o["s"] + x, z, -W.t).ravel() for x, z in zip(ss, zs)]
        b_ = [W.world(o["s"] + x, z, W.t).ravel() for x, z in zip(ss, zs)]
        cutters.append(_prism(f"{name}_cut", a_, b_))
    for poly in extra:
        a_ = [W.world(x, z, -W.t).ravel() for x, z in poly]
        b_ = [W.world(x, z, W.t).ravel() for x, z in poly]
        cutters.append(_prism(f"{name}_cut", a_, b_))
    _cut(ob, cutters)
    _uv_planar(ob, W.a, W.u, tile)
    return ob


dress_boards = []


def chapel_walls(ch, parent, stone: Stones, glass_out: list):
    made = []
    bricks, stones = Bricks(), Rubble()
    exterior_walls = set(ch["grounded"] + ch["upper"])
    for w in ch["walls"]:
        W = Wall(ch, w)
        t = W.t
        top_max = float(W.top_at(np.linspace(0, W.span, 9)).max())
        arcade = w["name"].startswith("arc_")
        # The wall's core: mortar between the faces, its openings cut through.
        made.append(wall_slab(W, -t / 2, t / 2, f"WallMortar_{w['name']}", parent, 1.4))
        if arcade:  # the cloister's arcades: limewashed, plain
            made.append(wall_slab(W, t / 2 - 0.002, t / 2 + 0.008, f"WallLime_{w['name']}_o", parent, 1.4))
            made.append(wall_slab(W, -t / 2 - 0.008, -t / 2 + 0.002, f"WallLime_{w['name']}_i", parent, 1.4))
            continue
        # Outside: fieldstone in rough courses, every face of the building.
        lay_stones(stones, W, t / 2, 1, (0.0, W.span), (-0.25, top_max), w["openings"])
        # Inside: stone too, with brick round the windows and doors, and a band of brick under the eaves;
        # the cloister's and sacristy's limewashed.
        s_in = (t + 0.002, W.span - t - 0.002)
        if w["in"] == "Lime":
            made.append(wall_slab(W, -t / 2 - 0.008, -t / 2 + 0.002, f"WallLime_{w['name']}_i", parent, 1.4))
        else:
            brick_zone = near_opening(w, 0.34)
            band = lambda s_, z_, W=W: z_ > float(W.top_at(s_)) - 0.75  # noqa: E731
            lay_stones(stones, W, -t / 2, -1, s_in, (ch["floor"] - 0.05, top_max), w["openings"],
                       keep=lambda s_, z_: not (brick_zone(s_, z_) or band(s_, z_)), big=0.85)
            lay_bricks(bricks, W, -t / 2, -1, s_in, (ch["floor"] - 0.02, top_max), w["openings"],
                       keep=lambda s_, z_: brick_zone(s_, z_) or band(s_, z_))
        yaw = math.atan2(W.u[1], W.u[0])
        for o in w["openings"]:
            if o.get("glass") in ch.get("boarded", ()):  # boarded up: planks across it outside, not quite level
                ztop = o["spring"]
                zz = o["sill"] - 0.05
                while zz < ztop + 0.05:
                    h_ = rng.uniform(0.14, 0.2)
                    dress_boards.append((W.world(o["s"] + rng.normal(0, 0.02), zz + h_ / 2, W.t / 2 + 0.03),
                                         (o["width"] + rng.uniform(0.15, 0.3), 0.025, h_ - 0.01),
                                         yaw, (rng.normal(0, 0.05), 0.0)))
                    zz += h_ + rng.uniform(0.0, 0.06)
            if o.get("glass") and o["arch"] != "circle":
                stone.add(W.world(o["s"], o["sill"] - 0.04, W.t / 2 - 0.08), (o["width"] + 0.16, 0.24, 0.08), yaw, rough=0.01)
            if o.get("door"):
                stone.add(W.world(o["s"], ch["floor"] - 0.04, 0.0), (o["width"] + 0.04, W.t, 0.1), yaw, rough=0.01)
            if o.get("glass"):
                ss, zs = outline(o, 0.03, 32)
                if o["arch"] == "circle":
                    uv = np.c_[(ss / (o["width"] + 0.06)) + 0.5, (zs - o["spring"]) / (o["width"] + 0.06) + 0.5]
                else:
                    zt = o["spring"] + (o["width"] / 2 if o["arch"] == "round" else 0) + 0.03
                    zb = o["sill"] - 0.03
                    uv = np.c_[(ss + o["width"] / 2 + 0.03) / (o["width"] + 0.06), (zs - zb) / (zt - zb)]
                pts = W.world(o["s"] + ss, zs, W.t / 2 - 0.11).reshape(-1, 3)
                glass_out.append((f"Glass_{o['glass']}", pts, uv))
    for name, st in (("Bricks", bricks), ("WallStones", stones)):
        o_ = st.object(name, parent)
        if o_:
            made.append(o_)
    log(f"chapel: {stones.count:,} stones and {bricks.count:,} bricks laid")
    return made


def paintings(ch, parent):
    """Each painting: its canvas (`Painting_<name>`, its picture across it) a little off the wall, in a gilt
    frame, with a brass picture light on an arm over it."""
    frame = Stones(1.0, True)
    made = []
    for p in ch.get("paintings", []):
        c = np.asarray(p["centre"], float)
        a, n = np.r_[p["along"], 0.0], np.r_[p["into"], 0.0]
        w, h, z = p["width"], p["height"], np.array([0.0, 0.0, 1.0])
        yaw = math.atan2(a[1], a[0])
        face = c + n * 0.07  # clear of the stones' faces
        corners = [face + a * sx * w / 2 + z * sz * h / 2 for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        made.append(mesh_object(f"Painting_{p['name']}", corners, [4], [0, 1, 2, 3], [(0, 0), (1, 0), (1, 1), (0, 1)],
                                parent, smooth=False))
        fw, fd = 0.09, 0.1  # the frame's moulding, its depth off the wall
        for sz in (-1, 1):
            frame.add(c + n * fd / 2 + z * sz * (h / 2 + fw / 2), (w + 2 * fw, fd, fw), yaw, rough=0.0)
        for sx in (-1, 1):
            frame.add(c + n * fd / 2 + a * sx * (w / 2 + fw / 2), (fw, fd, h), yaw, rough=0.0)
        frame.add(c + n * (fd + 0.015) + z * (h / 2 + fw / 2), (w + 2 * fw - 0.06, 0.03, 0.03), yaw, rough=0.0)
        # The picture light: a bracket on the frame's top, an arm out over it, a brass hood on its end.
        top = c + z * (h / 2 + fw + 0.03)
        frame.add(top + n * 0.04, (0.08, 0.06, 0.06), yaw, rough=0.0)
        for k in range(6):
            t = (k + 0.5) / 6
            frame.add(top + n * (0.05 + 0.38 * t) + z * (0.18 * t), (0.025, 0.07, 0.025), yaw, rough=0.0)
        frame.add(top + n * 0.45 + z * 0.17, (0.5, 0.09, 0.06), yaw, rough=0.0)
    ob = frame.object("PaintingFrame", parent)
    return made + ([ob] if ob else [])


def glass_panes(glass, parent):
    gl = group("Windows", parent)
    for name, pts, uv in glass:
        c = pts.mean(0)
        P = np.vstack([c[None], pts])
        UV = np.vstack([uv.mean(0)[None], uv])
        m = len(pts)
        faces = [[0, 1 + k, 1 + (k + 1) % m] for k in range(m)]
        mesh_object(name, P, [3] * m, np.array(faces).ravel(), UV, gl, smooth=False)


# --------------------------------------------------------------------------- the tower


def tower(ch, parent, wood: Stones, iron: Tubes, glass_out: list):
    tw = ch["tower"]
    stair_mass = Stones(0.8, True)
    c = np.asarray(tw["centre"])
    G, r_out, t = ch["ground"], tw["r"], tw["thick"]
    r_in, r_mid = r_out - t, r_out - t / 2
    n = 72
    ang = np.linspace(0, 2 * math.pi, n + 1)[:-1]
    made = []
    for name, ra, rb in ((f"TowerStone_o", r_mid, r_out), (f"WallLime_tower_i", r_in, r_mid)):
        rings = []
        for r in (ra, rb):
            rings.append([(c[0] + r * math.cos(a), c[1] + r * math.sin(a)) for a in ang])
        lo_in = [(*p, G - 0.3) for p in rings[0]]
        lo_out = [(*p, G - 0.3) for p in rings[1]]
        hi_in = [(*p, G + tw["top"]) for p in rings[0]]
        hi_out = [(*p, G + tw["top"]) for p in rings[1]]
        bm = bmesh.new()
        V = {}
        for key, ring in (("li", lo_in), ("lo", lo_out), ("hi", hi_in), ("ho", hi_out)):
            V[key] = [bm.verts.new(p) for p in ring]
        for k in range(n):
            j = (k + 1) % n
            bm.faces.new([V["lo"][k], V["lo"][j], V["ho"][j], V["ho"][k]])
            bm.faces.new([V["li"][j], V["li"][k], V["hi"][k], V["hi"][j]])
            bm.faces.new([V["ho"][k], V["ho"][j], V["hi"][j], V["hi"][k]])
            bm.faces.new([V["li"][k], V["li"][j], V["lo"][j], V["lo"][k]])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        me = bpy.data.meshes.new(name)
        bm.to_mesh(me)
        bm.free()
        ob = bpy.data.objects.new(name, me)
        SCENE.collection.objects.link(ob)
        ob.parent = parent
        cutters = []
        for o in tw["openings"]:
            d = np.asarray(o["dir"], float)
            tdir = np.array([-d[1], d[0]])
            ss, zs = outline(o)
            a_ = [(*(c + tdir * x + d * (r_in - 0.3)), G + z) for x, z in zip(ss, zs)]
            b_ = [(*(c + tdir * x + d * (r_out + 0.3)), G + z) for x, z in zip(ss, zs)]
            cutters.append(_prism(f"{name}_cut", a_, b_))
        _cut(ob, cutters)
        # Texture: round the tower and up it.
        me = ob.data
        loops = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", loops)
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        p = co.reshape(-1, 3)[loops]
        around = np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]) * r_out
        me.uv_layers.new(name="st").data.foreach_set("uv", (np.c_[around, p[:, 2]] / 1.4).astype(np.float32).ravel())
        made.append(ob)
    for o in tw["openings"]:
        if not o.get("glass"):
            continue
        d = np.asarray(o["dir"], float)
        tdir = np.array([-d[1], d[0]])
        ss, zs = outline(o, 0.03, 32)
        pts = np.array([(*(c + tdir * x + d * (r_mid + 0.05)), G + z) for x, z in zip(ss, zs)])
        uv = np.c_[(ss / (o["width"] + 0.06)) + 0.5, (zs - o["spring"]) / (o["width"] + 0.06) + 0.5]
        glass_out.append((f"Glass_{o['glass']}", pts, uv))
    # Its stair: winding up the wall from beside the door to the landing.
    door = next(o for o in tw["openings"] if o.get("door"))
    d0 = np.asarray(door["dir"], float)
    a0 = math.atan2(d0[1], d0[0]) + 0.55 * ch["flip"]
    rise, z, k = 0.18, ch["floor"], 0
    rail = []
    while z + rise < tw["landing"] - 0.01:
        z += rise
        a = a0 + ch["flip"] * k * 0.26
        rad = np.array([math.cos(a), math.sin(a)])
        # A solid step, down to the floor (under it, a winding mass of masonry, as old stairs are built):
        # walkable as a stair, not a set of floating treads.
        R = np.stack([np.r_[rad, 0], np.r_[-rad[1], rad[0], 0], [0, 0, 1]], 1)
        wood.add(np.r_[c + rad * (r_in - 0.48), G + z - 0.035], (0.95, 0.34, 0.07), 0.0, rough=0.01, rot=R)
        base = ch["floor"] + 0.0
        under_h = min(z - 0.07 - base, 0.3)  # a thick block, not a column: the turn below keeps its headroom
        if under_h > 0.02:
            stair_mass.add(np.r_[c + rad * (r_in - 0.48), G + z - 0.07 - under_h / 2], (0.95, 0.34, under_h), 0.0,
                           rough=0.0, rot=R)
        rail.append(np.r_[c + rad * (r_in - 0.95), G + z + 0.9])
        k += 1
    a_end = a0 + ch["flip"] * (k - 1) * 0.26
    if len(rail) > 2:
        iron.add(np.array(rail), 0.02, 6, caps=True)
        for q in rail[::4]:
            iron.add(np.array([q - [0, 0, 0.9], q]), 0.012, 5)
    # The landing: boards across the tower, open where the stair comes up through it.
    L = tw["landing"]
    for kk in range(-6, 7):
        off = kk * 0.24
        half = math.sqrt(max(r_in ** 2 - off ** 2, 0)) - 0.02
        if half < 0.1:
            continue
        u_ = np.array([math.cos(a_end + math.pi / 2), math.sin(a_end + math.pi / 2)])
        v_ = np.array([-u_[1], u_[0]])
        for seg in (-1, 1):
            x0, x1 = (-half, 0.0) if seg < 0 else (0.0, half)
            mid = (x0 + x1) / 2
            q = c + u_ * mid + v_ * off
            # Leave the stairwell (the quarter the stair climbs through) open.
            to = q - c
            aq = math.atan2(to[1], to[0])
            if np.linalg.norm(to) > 0.4 and math.cos(aq - (a_end - ch["flip"] * 0.8)) > 0.55:
                continue
            wood.add(np.r_[q, G + L - 0.03], (x1 - x0 - 0.01, 0.23, 0.05), math.atan2(u_[1], u_[0]), rough=0.01)
    m = stair_mass.object("StairMasonry", parent)
    if m:
        made.append(m)
    return made


# --------------------------------------------------------------------------- roofs


class Roofs:
    """Slate roofs, laid course by course, each slate a little proud of the one below; timber under."""

    def __init__(self):
        self.pts, self.idx, self.st, self.n = [], [], [], 0
        self.under = []  # boarding under each plane: its four corners, a little below the slates

    def _quad(self, q, uv):
        self.pts += list(q)
        self.st += list(uv)
        self.idx.append([self.n, self.n + 1, self.n + 2, self.n + 3])
        self.n += 4

    def plane(self, e0, e1, t0, t1, course=0.19, slate=0.3):
        """A roof plane: its eave from e0 to e1, its top from t0 to t1 (3D points)."""
        e0, e1, t0, t1 = (np.asarray(p, float) for p in (e0, e1, t0, t1))
        length = np.linalg.norm(t0 - e0)
        nc = max(2, int(length / course))
        up_n = np.cross(e1 - e0, t0 - e0)
        up_n /= np.linalg.norm(up_n)
        if up_n[2] < 0:
            up_n = -up_n
        for c_ in range(nc):
            f0, f1 = c_ / nc, (c_ + 1.6) / nc
            f1 = min(f1, 1.0)
            l0, r0 = e0 + (t0 - e0) * f0, e1 + (t1 - e1) * f0
            l1, r1 = e0 + (t0 - e0) * f1, e1 + (t1 - e1) * f1
            width = np.linalg.norm(r0 - l0)
            x, shift = 0.0, rng.uniform(0, slate) if c_ % 2 else 0.0
            cuts = [0.0]
            x = shift or rng.uniform(0.12, slate)
            while x < width - 0.08:
                cuts.append(x)
                x += slate * rng.uniform(0.8, 1.2)
            cuts.append(width)
            for a_, b_ in zip(cuts[:-1], cuts[1:]):
                fa, fb = a_ / width, (b_ - 0.006) / width
                butt = up_n * (0.014 + rng.uniform(0, 0.006))
                lift = up_n * 0.004
                p0 = l0 + (r0 - l0) * fa + butt
                p1 = l0 + (r0 - l0) * fb + butt
                p2 = l1 + (r1 - l1) * fb + lift
                p3 = l1 + (r1 - l1) * fa + lift
                off = rng.uniform(0, 1, 2)
                self._quad([p0, p1, p2, p3], [off, off + [0.3, 0], off + [0.3, 0.3], off + [0, 0.3]])
                self._quad([p0 - butt, p1 - butt, p1, p0], [off, off + [0.3, 0], off + [0.3, 0.02], off + [0, 0.02]])
        # Boarding under it, seen from inside: the same shape (a trapezoid where it is mitred), just below.
        self.under.append([q - up_n * 0.035 for q in (e0, e1, t1, t0)])

    def cone(self, c, r0, z0, r1, z1, course=0.17, slate=0.24):
        c = np.asarray(c, float)
        slant = math.hypot(r0 - r1, z1 - z0)
        nc = max(2, int(slant / course))
        for c_ in range(nc):
            f0, f1 = c_ / nc, min((c_ + 1.6) / nc, 1.0)
            ra, za = r0 + (r1 - r0) * f0, z0 + (z1 - z0) * f0
            rb, zb = r0 + (r1 - r0) * f1, z0 + (z1 - z0) * f1
            m = max(6, int(2 * math.pi * ra / slate))
            phase = rng.uniform(0, 2 * math.pi)
            for k in range(m):
                a0_, a1_ = phase + 2 * math.pi * k / m, phase + 2 * math.pi * (k + 0.96) / m
                out0 = np.array([math.cos(a0_), math.sin(a0_), 0])
                out1 = np.array([math.cos(a1_), math.sin(a1_), 0])
                b_ = 0.012
                p0 = np.r_[c[:2], 0] + out0 * (ra + b_) + [0, 0, za]
                p1 = np.r_[c[:2], 0] + out1 * (ra + b_) + [0, 0, za]
                p2 = np.r_[c[:2], 0] + out1 * rb + [0, 0, zb]
                p3 = np.r_[c[:2], 0] + out0 * rb + [0, 0, zb]
                off = rng.uniform(0, 1, 2)
                self._quad([p0, p1, p2, p3], [off, off + [0.25, 0], off + [0.25, 0.25], off + [0, 0.25]])

    def objects(self, parent):
        made = []
        if self.pts:
            made.append(mesh_object("RoofSlates", np.array(self.pts), [4] * len(self.idx), np.array(self.idx).ravel(),
                                    np.array(self.st), parent, smooth=False))
        if self.under:
            P = np.array(self.under).reshape(-1, 3)
            along = np.array([np.linalg.norm(P[k] - P[k - (k % 4)]) for k in range(len(P))])
            st = np.c_[P[:, 0] + P[:, 1] * 0.3, P[:, 2] + P[:, 1] * 0.7] / 1.2
            made.append(mesh_object("RoofBoards", P, [4] * len(self.under), np.arange(len(P)), st, parent, smooth=False))
        return made


def chapel_roofs(ch, parent):
    G = ch["ground"]
    P = lambda x, y, z: np.r_[ch_world(ch, x, y), G + z]  # noqa: E731
    R = Roofs()
    for spec in ch["roofs"]:
        if spec["kind"] == "plane":
            R.plane(*[P(*q) for q in spec["corners"]])
        else:
            R.cone(ch_world(ch, *spec["centre"]), spec["r0"], G + spec["z0"], spec["r1"], G + spec["z1"])
    return R.objects(parent)


def ch_world(ch, x, y):
    u = np.array([math.cos(ch["yaw"]), math.sin(ch["yaw"])])
    v = np.array([-u[1], u[0]]) * ch["flip"]
    return np.asarray(ch["centre"], float) + u * x + v * y


# --------------------------------------------------------------------------- inside, the belfry


def chapel_inside(ch, parent):
    G, yaw, flip = ch["ground"], ch["yaw"], ch["flip"]
    P = lambda x, y, z: np.r_[ch_world(ch, x, y), G + z]  # noqa: E731
    floors = {"FloorBrick": Stones(1.6, True), "FloorStone": Stones(1.1, True), "FloorTimber": Stones(1.2, True)}
    for kind, (x0, x1, y0, y1, z) in ch["floors"]:
        floors[kind].add(P((x0 + x1) / 2, (y0 + y1) / 2, z - 0.1), (x1 - x0, y1 - y0, 0.2), yaw, rough=0.0)
    chairs, altar, wood, timber = Stones(0.6, True), Stones(0.9, True), Stones(1.2, True), Stones(1.2, True)

    def box(st, x, y, z, size, turn=0.0):
        st.add(P(x, y, z), size, yaw + turn * flip, rough=0.01)

    seating(ch, chairs)
    for x, y, z, size in ch["debris"]:
        altar.add(P(x, y, z + size * 0.25), (size, size * rng.uniform(0.5, 1.0), size * 0.4), rng.uniform(0, 6.3),
                  (rng.normal(0, 0.3), rng.normal(0, 0.3)))
    well = Stones(0.6)
    for kind, (x, y, z, sx, sy, sz) in ch["furniture"]:
        if kind == "well":  # a ring of stones, a timber frame over it with its windlass
            for k in range(16):
                a = 2 * math.pi * k / 16
                q = ch_world(ch, x, y) + 0.62 * np.array([math.cos(a), math.sin(a)])
                for row in range(3):
                    well.add(np.r_[q, G + z + 0.12 + row * 0.22], (0.3, 0.24, 0.21), a + math.pi / 2 + row * 0.2, rough=0.6)
            for sgn in (-1, 1):
                box(timber, x, y + sgn * 0.78, z + 1.0, (0.12, 0.12, 2.0))
            box(timber, x, y, z + 1.95, (0.14, 1.7, 0.12))
            box(timber, x, y, z + 1.35, (0.16, 1.5, 0.16))
            continue
        box({"altar": altar, "wood": wood}[kind], x, y, z + sz / 2, (sx, sy, sz))
    # Roof trusses over the nave, rafters under the lean-tos.
    for tr in ch["trusses"]:
        a, b, w_, d_ = tr
        beam(timber, P(*a), P(*b), w_, d_)
    made = [st.object(name, parent) for name, st in floors.items()]
    made += [chairs.object("Chairs", parent), altar.object("Altar", parent), wood.object("Furniture", parent),
             timber.object("RoofTimber", parent), well.object("WellStones", parent)]
    return [m for m in made if m]


CHAIR = [((0, 0, 0.45), (0.44, 0.42, 0.04))] + [((dx, dy, 0.22), (0.035, 0.035, 0.45)) for dx in (-0.19, 0.19)
                                                    for dy in (-0.18, 0.18)] + \
    [((-0.19, dy, 0.7), (0.035, 0.035, 0.5)) for dy in (-0.18, 0.18)] + \
    [((0.0, dy, 0.66), (0.4, 0.035, 0.03)) for dy in (-0.212, 0.212)] + [((-0.19, 0, 0.85), (0.025, 0.4, 0.14))]


def _pew(length):
    return [((0, 0, 0.45), (0.4, length, 0.05)), ((-0.2, 0, 0.75), (0.04, length, 0.5)),
            ((-0.18, 0, 0.53), (0.03, length, 0.12)), ((0.24, 0, 0.12), (0.18, length - 0.1, 0.05))] + \
        [((0.0, s * length / 2, 0.47), (0.5, 0.05, 0.95)) for s in (-1, 1)]


def seating(ch, st: Stones):
    """Pews and chairs, standing or fallen: each built of its parts, turned, and set down on the floor (or on
    the chair below it)."""
    yaw, flip, G = ch["yaw"], ch["flip"], ch["ground"]
    for kind, x, y, z, turn, fall in ch["seating"]:
        parts = CHAIR if kind == "chair" else _pew(2.6)
        a = yaw + turn * flip
        Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
        if fall == 1:  # over on its back
            b = math.radians(rng.uniform(70, 95))
            Rf = np.array([[math.cos(b), 0, -math.sin(b)], [0, 1, 0], [math.sin(b), 0, math.cos(b)]])
        elif fall == 2:  # on its side
            b = math.radians(rng.choice([-90, 90]))
            Rf = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
        elif fall == 3:  # upside down
            Rf = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])
        else:
            Rf = np.eye(3)
        R = Rz @ Rf
        lowest = min((R @ (np.asarray(c) + np.asarray(sz) * np.array(sg) / 2))[2]
                     for c, sz in parts for sg in ((1, 1, 1), (1, 1, -1), (-1, -1, -1), (-1, 1, -1), (1, -1, -1)))
        base = np.r_[ch_world(ch, x, y), G + z - lowest]
        for c, sz in parts:
            st.add(base + R @ np.asarray(c), sz, 0.0, rough=0.0, rot=R)


def belfry(ch, parent):
    tw = ch["tower"]
    c = np.asarray(tw["centre"], float)
    G = ch["ground"]
    b = ch["belfry"]
    stone, iron, bronze, gold = Stones(0.8, True), Tubes(0.4), Tubes(0.3), Tubes(0.3)
    stone.add(np.r_[c, G + b["base"] - 0.06], (2 * b["ring"] + 0.3, 2 * b["ring"] + 0.3, 0.12), 0.0, rough=0.01)
    for k in range(8):
        a = 2 * math.pi * k / 8 + math.pi / 8
        q = c + b["ring"] * np.array([math.cos(a), math.sin(a)])
        iron.add(np.array([np.r_[q, G + b["base"]], np.r_[q, G + b["top"]]]), 0.075, 12)
    stone.add(np.r_[c, G + b["top"] + 0.06], (2 * b["ring"] + 0.36, 2 * b["ring"] + 0.36, 0.12), math.pi / 8, rough=0.01)
    bz = G + b["top"] - 0.15
    bronze.add(np.array([[*c, bz], [*c, bz - 0.06], [*c, bz - 0.25], [*c, bz - 0.42], [*c, bz - 0.5]]),
               np.array([0.05, 0.14, 0.16, 0.21, 0.27]), 18)
    # The spire, and its cross.
    sp_ = b["spire"]
    zs = np.linspace(sp_[0], sp_[1], 8)
    iron.add(np.array([np.r_[c, G + z] for z in zs]), np.linspace(0.17, 0.012, 8), 10)
    cz = G + sp_[1]
    gold.add(np.array([np.r_[c, cz - 0.05], np.r_[c, cz + 0.85]]), 0.025, 6)
    u = np.array([math.cos(ch["yaw"]), math.sin(ch["yaw"])])
    gold.add(np.array([np.r_[c - u * 0.25, cz + 0.55], np.r_[c + u * 0.25, cz + 0.55]]), 0.022, 6)
    return [o for o in (stone.object("BelfryStone", parent), iron.object("BelfryIron", parent),
                        bronze.object("ChurchBell", parent), gold.object("Cross", parent)) if o]


# --------------------------------------------------------------------------- ivy


def chapel_ivy(ch, parent):
    """Vines on the walls: ivy and Virginia creeper, in small colonies here and there, climbing from the ground
    or trailing down from the eaves; round the windows, ragged at their ends."""
    stems = Tubes(0.4)
    sets = {"ivy": ([], []), "creeper": ([], [])}
    for w in ch["walls"]:
        cover = ch["ivy"].get(w["name"])
        if not cover:
            continue
        W = Wall(ch, w)
        for face, seeds, reach, kind, mode in cover:
            leaves, uvs = sets[kind]
            down = mode == "hang"
            for _ in range(seeds):
                s0 = rng.uniform(0.4, W.span - 0.4)
                if any(o.get("door") and abs(s0 - o["s"]) < o["width"] / 2 + 0.3 for o in w["openings"]):
                    continue
                base = 0.0 if face > 0 else ch["floor"]
                top = float(W.top_at(s0)) - 0.12
                if down:  # from the eaves down: zcap is how low it reaches
                    zcap0 = top - (top - base) * rng.uniform(0.25, 1.0) * reach
                    start = np.array([s0, top])
                else:
                    zcap0 = base + (top - base) * rng.uniform(0.3, 1.0) * reach + 0.3
                    start = np.array([s0, base - 0.05])
                up = -math.pi / 2 if down else math.pi / 2
                tips = [(start, up, 0.014, zcap0)]
                nodes = 0
                while tips and nodes < 900:
                    p, ang, rad, zcap = tips.pop()
                    path = [p.copy()]
                    for _ in range(rng.integers(25, 60)):
                        ang = 0.8 * (ang + rng.normal(0, 0.32)) + 0.2 * up
                        q = p + 0.05 * np.array([math.cos(ang), math.sin(ang)])
                        if any(hole_half(o, q[1]) > abs(q[0] - o["s"]) - 0.05 for o in w["openings"]):
                            ang = math.pi if rng.random() < 0.5 else 0.0
                            continue
                        over = q[1] < zcap if down else q[1] > zcap
                        if over or q[1] > float(W.top_at(q[0])) - 0.06 or q[1] < base - 0.1 or not 0.05 < q[0] < W.span - 0.05:
                            break
                        p = q
                        path.append(p.copy())
                        nodes += 1
                        if rng.random() < 0.07 and len(tips) < 24:
                            tips.append((p.copy(), ang + rng.choice([-1, 1]) * rng.uniform(0.6, 1.2), rad * 0.7,
                                         zcap + (top - base) * rng.uniform(-0.12, 0.12)))
                    if len(path) < 2:
                        continue
                    path = np.array(path)
                    wp = W.world(path[:, 0], path[:, 1], face * (W.t / 2 + 0.03)).reshape(-1, 3)
                    stems.add(wp, np.linspace(rad, max(rad * 0.4, 0.003), len(wp)), 5, caps=False)
                    big = 1.5 if kind == "creeper" else 1.0
                    for j in range(len(path)):
                        for _ in range(int(rng.integers(1, 3))):
                            size = rng.uniform(0.05, 0.095) * big
                            q = path[j] + rng.normal(0, 0.035, 2)
                            centre = W.world(q[0], q[1], face * (W.t / 2 + rng.uniform(0.03, 0.08))).ravel()
                            nrm = np.array([*W.n, 0.0]) * face * 0.8 + np.array([0, 0, 0.45]) + rng.normal(0, 0.25, 3)
                            nrm /= np.linalg.norm(nrm)
                            tip = np.array([*(W.u * rng.normal(0, 0.6)), -rng.uniform(0.3, 1.0)])
                            tip -= nrm * (tip @ nrm)
                            tip /= max(np.linalg.norm(tip), 1e-6)
                            side = np.cross(nrm, tip)
                            leaves.append([centre + (-side - tip) * size / 2, centre + (side - tip) * size / 2,
                                           centre + (side + tip) * size / 2, centre + (-side + tip) * size / 2])
                            k = int(rng.choice(4, p=[0.35, 0.35, 0.22, 0.08]))
                            u0, v0 = (k % 2) * 0.5, (1 - k // 2) * 0.5
                            uvs.append([(u0, v0 + 0.5), (u0 + 0.5, v0 + 0.5), (u0 + 0.5, v0), (u0, v0)])
    made = [stems.object("IvyStems", parent)]
    for kind, (leaves, uvs) in sets.items():
        if leaves:
            Pp = np.array(leaves).reshape(-1, 3)
            made.append(mesh_object("IvyLeaves" if kind == "ivy" else "CreeperLeaves", Pp, np.full(len(leaves), 4),
                                    np.arange(len(Pp)), np.array(uvs).reshape(-1, 2), parent, smooth=False))
    log(f"chapel vines: {len(sets['ivy'][0]):,} ivy leaves, {len(sets['creeper'][0]):,} creeper leaves")
    return [m for m in made if m]


# --------------------------------------------------------------------------- the whole, and quick views


def chapel():
    ch = job.get("chapel")
    if not ch:
        return [], []
    parent = group("Church", FEATURES)
    dress, wood, iron = Stones(0.9, True), Stones(1.2, True), Tubes(0.3)
    glass = []
    made = chapel_walls(ch, parent, dress, glass)
    made += tower(ch, parent, wood, iron, glass)
    roofs = chapel_roofs(ch, parent)
    made += roofs
    made += chapel_inside(ch, parent)
    made += belfry(ch, parent)
    boards = Stones(1.0, True)
    for c, sz, yaw_, tilt in dress_boards:
        boards.add(c, sz, yaw_, tilt, rough=0.0)
    for name, st in (("ChurchDressings", dress), ("StairTimber", wood), ("ChurchIron", iron), ("Boards", boards)):
        o = st.object(name, parent)
        if o:
            made.append(o)
    glass_panes(glass, parent)
    made += paintings(ch, parent)
    made += exterior(ch, parent)
    made += chapel_ivy(ch, parent)
    church_lights(ch, parent)
    log(f"chapel: {len(ch['walls'])} walls, {len(glass)} windows, {len(ch['seating'])} seats")
    snowy = [m for m in made if m.name in ("RoofSlates", "ChurchDressings", "ChurchDressings2", "BelfryStone", "Rubble", "Gravestones")]
    return made, snowy


CATEGORY = {"WallRender": (0.78, 0.6, 0.36), "WallBrick": (0.42, 0.22, 0.16), "WallLime": (0.82, 0.78, 0.7),
            "RoofSlates": (0.17, 0.17, 0.19), "RoofBoards": (0.35, 0.25, 0.17), "RoofTimber": (0.3, 0.2, 0.12),
            "FloorBrick": (0.5, 0.27, 0.2), "FloorStone": (0.55, 0.53, 0.5), "Chairs": (0.75, 0.58, 0.38),
            "Glass": (0.25, 0.4, 0.8), "Ivy": (0.15, 0.35, 0.1), "Terrain": (0.4, 0.5, 0.3), "Altar": (0.7, 0.68, 0.62)}


def quick_views(views: dict, out_dir: str, res=(960, 540)):
    """Workbench renders (seconds, not minutes) from these cameras: {name: (eye, target, lens mm)}."""
    sc = bpy.context.scene
    sc.render.engine = "BLENDER_WORKBENCH"
    sc.display.shading.light = "STUDIO"
    sc.display.shading.color_type = "OBJECT"
    sc.display.shading.show_cavity = True
    sc.display.shading.show_shadows = True
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.image_settings.file_format = "JPEG"
    for ob in bpy.data.objects:
        if ob.type != "MESH":
            continue
        key = next((k for k in CATEGORY if ob.name.startswith(k)), None)
        if ob.name.startswith("Glass_"):
            key = "Glass"
        elif ob.name.startswith("Ivy"):
            key = "Ivy"
        ob.color = (*CATEGORY.get(key, (0.6, 0.6, 0.6)), 1.0)
    cam = bpy.data.objects.new("QuickCam", bpy.data.cameras.new("QuickCam"))
    SCENE.collection.objects.link(cam)
    sc.camera = cam
    for name, (eye, target, lens) in views.items():
        cam.data.lens, cam.data.sensor_width = lens, 36.0
        cam.location = Vector(eye)
        d = Vector(target) - Vector(eye)
        cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
        sc.render.filepath = str(Path(out_dir) / f"{name}.jpg")
        bpy.ops.render.render(write_still=True)
    log(f"quick views: {len(views)} in {out_dir}")


# --------------------------------------------------------------------------- outside: what gives it character


def _arch_ring(st: Stones, W: Wall, o, r0, depth, off, proud, size_t=0.16, keystone=None):
    """Dressed stones round an arch's head, from radius r0 to r0 + depth, `proud` of the face at `off`."""
    s0, spring = o["s"], o["spring"]
    if o["arch"] == "circle":
        a0, a1 = 0.0, 2 * math.pi
    else:
        a0, a1 = 0.0, math.pi
    rm = r0 + depth / 2
    n = max(5, int((a1 - a0) * rm / 0.2))
    if o["arch"] != "circle" and n % 2 == 0:
        n += 1
    for j in range(n):
        a = a0 + (j + 0.5) * (a1 - a0) / n
        rad, tan = (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a))
        c = W.world(s0 + rm * rad[0], spring + rm * rad[1], off + proud / 2)
        big = keystone is not None and j == n // 2 and o["arch"] != "circle"
        st.add(c, (depth * (1.35 if big else 1.0) - 0.01, proud, (a1 - a0) / n * rm - 0.012), 0.0, rough=0.02,
               rot=W.rot(rad, tan) if hasattr(W, "rot") else _wall_rot(W, rad, tan))


def _wall_rot(W, radial_sz, tangent_sz):
    R = np.array([*(W.u * radial_sz[0]), radial_sz[1]])
    T = np.array([*(W.u * tangent_sz[0]), tangent_sz[1]])
    N = np.array([*W.n, 0.0])
    return np.stack([R, N, T], 1)


def exterior(ch, parent):
    G = ch["ground"]
    dress, plinth, iron, galv, wood = Stones(0.9), Stones(0.7), Tubes(0.3), Tubes(0.5), Stones(1.0, True)
    walls = {w["name"]: w for w in ch["walls"]}
    for name in ch["grounded"] + ch["upper"]:
        w = walls[name]
        W = Wall(ch, w)
        yaw = math.atan2(W.u[1], W.u[0])
        face = W.t / 2
        grounded = name in ch["grounded"]
        doors = [o for o in w["openings"] if o.get("door")]
        if False:
            # A plinth of rough stones along its foot, round its doors.
            s = 0.0
            while s < W.span:
                L = rng.uniform(0.35, 0.7)
                c = s + L / 2
                if not any(abs(c - o["s"]) < o["width"] / 2 + L / 2 for o in doors):
                    for z0, h in ((-0.2, 0.32), (0.12, 0.26)):
                        hh = h * rng.uniform(0.85, 1.1)
                        plinth.add(W.world(c, z0 + hh / 2, face + 0.04), (L - 0.02, 0.16, hh - 0.015), yaw + rng.normal(0, 0.02),
                                   rough=0.7)
                s += L
            # Quoins at both ends: long and short in turn, up to the top.
            for end in (0, 1):
                z, k = 0.38, 0
                while True:
                    s_end = 0.0 if end == 0 else W.span
                    top = float(W.top_at(s_end))
                    if z + 0.28 > top - 0.05:
                        break
                    L = 0.46 if k % 2 == 0 else 0.3
                    c = L / 2 if end == 0 else W.span - L / 2
                    dress.add(W.world(c, z + 0.14, face + 0.02), (L - 0.012, 0.05, 0.27), yaw, rough=0.02)
                    z += 0.29
                    k += 1
        # Surrounds round its windows and doors: jambs, arch heads (with a keystone) or a lintel, hood moulds.
        for o in w["openings"]:
            if not (o.get("glass") or o.get("door")):
                continue
            wd = o["width"]
            if o["arch"] == "circle":
                _arch_ring(dress, W, o, wd / 2, 0.17, face, 0.05)
                continue
            z = o["sill"]
            while z + 0.05 < o["spring"]:
                h = min(0.3, o["spring"] - z)
                for sgn in (-1, 1):
                    dress.add(W.world(o["s"] + sgn * (wd / 2 + 0.09), z + h / 2, face + 0.025), (0.17, 0.05, h - 0.012),
                              yaw, rough=0.02)
                z += 0.3
            if o["arch"] == "round":
                _arch_ring(dress, W, o, wd / 2, 0.18, face, 0.05, keystone=True)
                _arch_ring(dress, W, o, wd / 2 + 0.2, 0.06, face, 0.09)  # the hood mould over it
            else:
                dress.add(W.world(o["s"], o["spring"] + 0.11, face + 0.025), (wd + 0.36, 0.05, 0.22), yaw, rough=0.02)
                dress.add(W.world(o["s"], o["spring"] + 0.25, face + 0.045), (wd + 0.46, 0.09, 0.06), yaw, rough=0.01)
        # A cornice under its eaves.
        if w["top"][0] == "flat":
            top = w["top"][1]
            for proud, h, dz in ((0.07, 0.14, -0.2), (0.14, 0.08, -0.07)):
                dress.add(W.world(W.span / 2, top + dz, face + proud / 2), (W.span + 0.02, proud, h), yaw, rough=0.0)
    # Buttresses along the aisle, between its windows, stepped back as they rise.
    aisle = Wall(ch, walls["aisle_s"])
    yaw = math.atan2(aisle.u[1], aisle.u[0])
    wins = sorted(o["s"] for o in walls["aisle_s"]["openings"])
    for s in [(a + b) / 2 for a, b in zip(wins[:-1], wins[1:])] + [0.3, aisle.span - 0.3]:
        for depth, width, z0, z1 in ((0.75, 0.6, -0.2, 1.9), (0.5, 0.52, 1.9, 3.2), (0.3, 0.48, 3.2, 3.85)):
            dress.add(aisle.world(s, (z0 + z1) / 2, aisle.t / 2 + depth / 2), (width, depth, z1 - z0), yaw, rough=0.03)
            dress.add(aisle.world(s, z1 - 0.04, aisle.t / 2 + depth / 2 + 0.03), (width + 0.06, depth + 0.06, 0.08), yaw,
                      rough=0.01)  # its weathering course
    # The tower: a plinth, belt courses, stones round its round windows.
    tw = ch["tower"]
    c = np.asarray(tw["centre"], float)
    r = tw["r"]
    for z0, h, proud in ((-0.2, 0.62, 0.07), (3.0, 0.14, 0.05), (7.2, 0.14, 0.05), (tw["top"] - 0.3, 0.2, 0.1)):
        n = 40
        for k in range(n):
            a = 2 * math.pi * (k + 0.5) / n
            q = c + (r + proud / 2) * np.array([math.cos(a), math.sin(a)])
            st_ = plinth if z0 < 0 else dress
            st_.add(np.r_[q, G + z0 + h / 2], (proud + 0.04, 2 * math.pi * (r + proud / 2) / n - 0.01, h - 0.01),
                    a, rough=0.6 if z0 < 0 else 0.01)
    for o in tw["openings"]:
        if o["arch"] != "circle":
            continue
        d = np.asarray(o["dir"], float)
        tdir = np.array([-d[1], d[0]])
        rr = o["width"] / 2 + 0.09
        n = 10
        for k in range(n):
            a = 2 * math.pi * (k + 0.5) / n
            q = c + d * (r + 0.02) + tdir * rr * math.cos(a)
            R = np.stack([np.r_[tdir * math.cos(a), math.sin(a)], np.r_[d, 0.0], np.r_[-tdir * math.sin(a), math.cos(a)]], 1)
            dress.add(np.r_[q, G + o["spring"] + rr * math.sin(a)], (0.17, 0.05, 2 * math.pi * rr / n - 0.012), 0.0,
                      rough=0.02, rot=R)
    # Gutters along the eaves of the long roofs, downpipes at their ends.
    for spec in ch["roofs"]:
        if spec["kind"] != "plane" or not spec.get("gutter"):
            continue
        e0, e1, t0, _ = (np.r_[ch_world(ch, q[0], q[1]), G + q[2]] for q in spec["corners"])
        outw = e0[:2] - t0[:2]
        outw = outw / max(np.linalg.norm(outw), 1e-6)
        off = np.r_[outw * 0.08, -0.1]
        galv.add(np.array([e0 + off, e1 + off]), 0.06, 10, caps=True)
        for end in (e0, e1):
            q = end + off
            gz = ground_height(*q[:2])
            galv.add(np.array([q, q - [0, 0, 0.25] - np.r_[outw * 0.08, 0], np.r_[q[:2] - outw * 0.08, gz + 0.25],
                               np.r_[q[:2] - outw * 0.08 + outw * 0.2, gz + 0.05]]), 0.04, 8)
    # The west doors: two leaves of ledged boards, both open, folded back against the inside of the wall
    # either side of the doorway (the way through clear), with iron strap hinges.
    w = walls["nave_w"]
    W = Wall(ch, w)
    o = next(o_ for o_ in w["openings"] if o_.get("door") == "west")
    yaw = math.atan2(W.u[1], W.u[0])
    h = o["spring"] + 0.35
    leaf = o["width"] / 2 - 0.02
    for sgn in (-1, 1):
        c = W.world(o["s"] + sgn * (o["width"] / 2 + leaf / 2 + 0.02), ch["floor"] + (h - ch["floor"]) / 2,
                    -W.t / 2 - 0.05).ravel()
        wood.add(c, (leaf, 0.07, h - ch["floor"] - 0.05), yaw, rough=0.0)
        for zz in (0.5, 1.4, 2.3):
            a_ = W.world(o["s"] + sgn * (o["width"] / 2 + 0.02), ch["floor"] + zz, -W.t / 2 - 0.09).ravel()
            iron.add(np.array([a_, a_ + np.r_[W.u * sgn * 0.38, 0]]), 0.012, 4)
    # The churchyard: a low rubble wall, headstones and iron crosses in rows.
    yard = ch["yard"]
    x0, x1, y0, y1 = yard["box"]
    gate = yard["gate"]
    pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
        L = math.hypot(bx - ax, by - ay)
        n = int(L / 0.42)
        for k in range(n):
            f = (k + 0.5) / n
            x, y = ax + (bx - ax) * f, ay + (by - ay) * f
            if x0 - 0.01 < x < x0 + 0.01 and gate[0] < y < gate[1]:
                continue
            q = ch_world(ch, x, y)
            gz = ground_height(*q)
            for row in range(3):
                plinth.add(np.r_[q, gz + 0.12 + row * 0.25], (0.42, 0.45, 0.24), ch["yaw"] + math.atan2(by - ay, bx - ax) * ch["flip"]
                           + rng.normal(0, 0.05), rough=0.7)
    stones = Stones(0.6)
    for x, y, kind, lean in yard["graves"]:
        q = ch_world(ch, x, y)
        gz = ground_height(*q)
        if kind == "cross":
            c = np.r_[q, gz]
            iron.add(np.array([c - [0, 0, 0.2], c + [0, 0, 1.05]]), 0.018, 6)
            u_ = np.array([math.cos(ch["yaw"] + math.pi / 2), math.sin(ch["yaw"] + math.pi / 2)])
            iron.add(np.array([np.r_[q - u_ * 0.25, gz + 0.8], np.r_[q + u_ * 0.25, gz + 0.8]]), 0.016, 6)
        else:
            w_, h_ = rng.uniform(0.5, 0.7), rng.uniform(0.7, 1.0)
            stones.add(np.r_[q, gz + h_ / 2 - 0.1], (0.09, w_, h_), ch["yaw"], (lean, 0.0), rough=0.05)
            stones.add(np.r_[q, gz + h_ - 0.1], (0.091, w_ * 0.7, w_ * 0.3), ch["yaw"], (lean, 0.0), rough=0.08)
    # Flagstones from the end of the track to the porch.
    path = np.asarray(ch["path"], float)
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    sv = np.r_[0, np.cumsum(seg)]
    at = np.arange(0.3, sv[-1], 0.62)
    for s_ in at:
        x, y = np.interp(s_, sv, path[:, 0]), np.interp(s_, sv, path[:, 1])
        k = min(int(np.searchsorted(sv, s_)), len(path) - 1)
        d = path[k] - path[k - 1]
        side = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-6)
        for off in (-0.33, 0.33):
            lx, ly = np.array([x, y]) + side * (off + rng.normal(0, 0.04))
            q = ch_world(ch, lx, ly)
            stones.add(np.r_[q, ground_height(*q) + 0.015], (0.58, 0.6, 0.07), ch["yaw"] + rng.normal(0, 0.15), rough=0.2)
    out = [o_ for o_ in (dress.object("ChurchDressings2", parent), plinth.object("Rubble", parent),
                         iron.object("ExtIron", parent), galv.object("Gutters", parent), wood.object("Doors", parent),
                         stones.object("Gravestones", parent)) if o_]
    return out


# --------------------------------------------------------------------------- brickwork


class Bricks:
    """Many bricks in one mesh, each a box. Texture coordinates for Brick.mdl: u = the brick's number + across
    its face, v up its face."""

    def __init__(self):
        self.pts, self.idx, self.st, self.n, self.count = [], [], [], 0, 0

    def add(self, centre, size, R):
        sx, sy, sz = np.asarray(size, float) / 2
        c = np.array([[x, y, z] for z in (-sz, sz) for y in (-sy, sy) for x in (-sx, sx)])
        p = c @ R.T + np.asarray(centre, float)
        bid = float(self.count)
        self.count += 1
        for f in ((0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5), (4, 5, 7, 6), (0, 2, 3, 1)):
            o = len(self.pts)
            self.pts += list(p[list(f)])
            self.st += [(bid + 0.02, 0.02), (bid + 0.98, 0.02), (bid + 0.98, 0.98), (bid + 0.02, 0.98)]
            self.idx.append([o, o + 1, o + 2, o + 3])

    def object(self, name, parent):
        if not self.pts:
            return None
        return mesh_object(name, np.array(self.pts), [4] * len(self.idx), np.array(self.idx).ravel(), np.array(self.st),
                           parent, smooth=False)


S_LEN, H_LEN, B_H, JOINT = 0.215, 0.1025, 0.065, 0.01


def lay_bricks(B: Bricks, W: Wall, off, toward, s_range, z_range, holes, keep=None):
    """Bricks in Flemish bond (a stretcher, a header, in turn; each course a quarter brick on) on the face at
    `off` from the wall's middle line, standing out `toward` (+1 outward, -1 inward), over s_range and
    z_range, clear of `holes` (openings, by hole_half) and inside `keep(s, z)` if given."""
    yaw_R = np.stack([np.r_[W.u, 0.0], np.r_[W.n, 0.0] * toward, [0, 0, 1.0]], 1)
    z = z_range[0]
    course = 0
    while z + B_H <= z_range[1]:
        s = s_range[0] - (0.0 if course % 2 == 0 else (S_LEN + H_LEN) / 2 + JOINT)
        k = 0
        while s < s_range[1]:
            L = S_LEN if k % 2 == 0 else H_LEN
            a, b = max(s, s_range[0]), min(s + L, s_range[1])
            s += L + JOINT
            k += 1
            if b - a < 0.04:
                continue
            c, zc = (a + b) / 2, z + B_H / 2
            if float(W.top_at(c)) < z + B_H + 0.01:
                continue
            if any(max(hole_half(o, z - 0.005), hole_half(o, z + B_H + 0.005)) + 0.005 > min(abs(a - o["s"]), abs(b - o["s"]),
                                                                                        abs(c - o["s"])) for o in holes
                   if (o["s"] - o["width"] / 2 - 0.3) < b and a < (o["s"] + o["width"] / 2 + 0.3)):
                continue
            if keep is not None and not keep(c, zc):
                continue
            if rng.random() < 0.006:
                continue  # one gone
            proud = 0.022 + rng.normal(0, 0.003)
            depth = proud + 0.012
            centre = W.world(c + rng.normal(0, 0.002), zc + rng.normal(0, 0.002), off + toward * (proud - depth / 2)).ravel()
            B.add(centre, (b - a, depth, B_H - rng.uniform(0, 0.003)), yaw_R)
        z += B_H + JOINT
        course += 1


def _inside(poly, s, z):
    """Point in polygon (ray casting): poly [n, 2] of (s, z)."""
    x, y = poly[:, 0], poly[:, 1]
    j = np.roll(np.arange(len(poly)), 1)
    cross = ((y > z) != (y[j] > z)) & (s < (x[j] - x) * (z - y) / (y[j] - y + 1e-12) + x)
    return bool(np.sum(cross) % 2)


def spalls(W: Wall, count: int):
    """Patches where the render has fallen away: irregular blobs (s, z) clear of the openings."""
    out = []
    for _ in range(count * 6):
        if len(out) >= count:
            break
        r = rng.uniform(0.25, 0.75)
        s0 = rng.uniform(r + 0.4, W.span - r - 0.4)
        top = float(W.top_at(s0))
        if top < 2 * r + 1.0:
            continue
        z0 = rng.uniform(0.7 + r, top - r - 0.4)
        if any(abs(s0 - o["s"]) < o["width"] / 2 + r + 0.25 and (o["sill"] - r - 0.25) < z0 < (o["spring"] + o["width"] + r + 0.2)
               for o in W.w["openings"]):
            continue
        a = np.linspace(0, 2 * math.pi, 15)[:-1]
        rr = r * (0.7 + 0.5 * rng.random(len(a)))
        out.append(np.c_[s0 + rr * np.cos(a) * 1.3, z0 + rr * np.sin(a) * 0.8])
    return out


# --------------------------------------------------------------------------- stonework


class Rubble:
    """Many laid stones in one mesh, fast: each one of a bank of rough unit stones (made once, with Blender's
    noise), scaled, turned a little and set in its place. Texture coordinates: u = the stone's number +
    across, v up (for Stone.mdl's per-stone colour), as Bricks."""

    def __init__(self, variants: int = 40):
        self.bank = []
        for _ in range(variants):
            seed = rng.uniform(0, 1000, 3)
            out = TPL / np.linalg.norm(TPL, axis=1, keepdims=True)
            d = np.array([noise.noise(Vector(q * 2.2 + seed)) * 0.13 + noise.cell(Vector(q * 3.1 + seed)) * 0.1
                          + noise.noise(Vector(q * 10 + seed)) * 0.03 for q in TPL])
            self.bank.append(TPL + out * d[:, None])
        self.pts, self.idx, self.st, self.n, self.count = [], [], [], 0, 0

    def add(self, centre, size, R):
        p = self.bank[int(rng.integers(len(self.bank)))] * np.asarray(size, float)
        self.pts.append(p @ R.T + np.asarray(centre, float))
        self.idx.append(TPL_FACES + self.n)
        sid = float(self.count)
        for f, face in enumerate(TPL_FACES):
            a, b = UV_AXES[TPL_FACING[f]]
            uv = (np.c_[p[face, a], p[face, b]] / 0.9) % 1.0 * 0.96 + 0.02
            self.st.append(np.c_[sid + uv[:, 0], uv[:, 1]])
        self.n += len(TPL)
        self.count += 1

    def object(self, name, parent):
        if not self.pts:
            return None
        idx = np.vstack(self.idx)
        return mesh_object(name, np.vstack(self.pts), np.full(len(idx), 4), idx.ravel(), np.vstack(self.st), parent)


def lay_stones(S: Rubble, W: Wall, off, toward, s_range, z_range, holes, keep=None, big=1.0):
    """Squared rubble in rough courses on the face at `off`, standing out `toward`: stones of mixed lengths,
    their faces uneven, the courses varying in height (deeper low down), clear of the openings' dressings."""
    R0 = np.stack([np.r_[W.u, 0.0], np.r_[W.n, 0.0] * toward, [0, 0, 1.0]], 1)
    z = z_range[0]
    while z < z_range[1] - 0.04:
        hc = float(rng.choice([rng.uniform(0.11, 0.17), rng.uniform(0.17, 0.27)], p=[0.5, 0.5])) * big
        hc *= 1.25 if z < z_range[0] + 0.6 else 1.0
        s = s_range[0] - rng.uniform(0, 0.25)
        while s < s_range[1]:
            L = rng.uniform(0.22, 0.6) * big
            a, b = max(s, s_range[0]), min(s + L, s_range[1])
            s += L + rng.uniform(0.012, 0.03)
            if b - a < 0.08:
                continue
            c, zc = (a + b) / 2, z + hc / 2
            top = float(np.min(W.top_at(np.array([a, c, b]))))
            if zc + hc * 0.3 > top:
                continue
            h = min(hc, (top - z) - 0.01)
            if any(max(hole_half(o, z - 0.02), hole_half(o, z + h + 0.02), hole_half(o, zc)) + 0.2 > min(abs(a - o["s"]), abs(b - o["s"]),
                                                                                               abs(c - o["s"]))
                   and (o["s"] - o["width"] / 2 - 0.6) < b and a < (o["s"] + o["width"] / 2 + 0.6) for o in holes):
                continue
            if keep is not None and not keep(c, zc):
                continue
            proud = rng.uniform(0.025, 0.06)
            depth = 0.16
            tilt = rng.normal(0, 0.03)
            R = R0 @ np.array([[1, 0, 0], [0, math.cos(tilt), -math.sin(tilt)], [0, math.sin(tilt), math.cos(tilt)]])
            S.add(W.world(c, zc, off + toward * (proud - depth / 2)).ravel(), (b - a - 0.01, depth, h - 0.012), R)
        z += hc + rng.uniform(0.008, 0.02)


def near_opening(w, pad):
    """keep(s, z): within `pad` of any of the wall's openings (for brick round them)."""
    def keep(s, z):
        return any(abs(s - o["s"]) < max(hole_half(o, z), o["width"] / 2 if o["arch"] == "flat" and o["sill"] - 0.1 < z < o["spring"] + 0.1 else 0) + pad
                   and (o["sill"] - pad * 0.6) < z < (o["spring"] + o["width"] / 2 + pad) for o in w["openings"])
    return keep
