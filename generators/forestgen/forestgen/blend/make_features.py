"""forestgen's Blender step: the terrain, the ruin built stone by stone, and snow that builds up on things.

    ~/apps/blender-4.5.15-linux-x64/blender -b --factory-startup -P forestgen/blend/make_features.py -- JOB_DIR OUT.usdc

`JOB_DIR` holds `job.json` and `job.npz`, which `forestgen.blender` writes from a planned site:

- the terrain: heights on a grid (snow included, in winter), given fine relief here with Blender's noise;
- the ruin: its walls' lines, thickness and heights, and its chimney. Each wall is laid in courses of
  rough stones, one by one, on both faces, over a dark core of rubble and mortar that shows between them;
  the courses run out raggedly where the wall has fallen, and the fallen stones lie round about it;
- parts made elsewhere (logs, stumps, the footbridge's timbers, fence posts), brought in as they are;
- in winter, snow: on every part of these that faces up, points are scattered, and the union of a ball
  of snow at each (Geometry Nodes: points to a volume, the volume to a mesh) is smoothed, so it lies in
  soft mounds along wall tops, piles in corners and on ledges, rounds over edges and lips over them.

Writes OUT.usdc: Z up, metres, under /Forest, one material-free mesh per object named as `forestgen.blender`
expects; that binds the materials.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector, noise

argv = sys.argv[sys.argv.index("--") + 1:]
JOB, OUT = Path(argv[0]), Path(argv[1])
job = json.loads((JOB / "job.json").read_text())
arr = np.load(JOB / "job.npz")
rng = np.random.default_rng(job["seed"] + 900)
WINTER = job["season"] == "winter"


def log(msg: str) -> None:
    print(f"make_features: {msg}", flush=True)


# --------------------------------------------------------------------------- scene helpers

for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob)
SCENE = bpy.context.scene


def group(name: str, parent=None):
    ob = bpy.data.objects.new(name, None)
    SCENE.collection.objects.link(ob)
    ob.parent = parent
    return ob


def mesh_object(name: str, pts, counts, idx, st=None, parent=None, smooth=True):
    """An object from arrays: points [n, 3], face sizes, indices, and st per point or per face corner."""
    pts = np.asarray(pts, np.float32)
    counts = np.asarray(counts, np.int32)
    idx = np.asarray(idx, np.int32)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(pts))
    me.vertices.foreach_set("co", pts.ravel())
    me.loops.add(len(idx))
    me.loops.foreach_set("vertex_index", idx)
    me.polygons.add(len(counts))
    me.polygons.foreach_set("loop_start", np.r_[0, np.cumsum(counts)[:-1]].astype(np.int32))
    me.update(calc_edges=True)
    if st is not None:
        st = np.asarray(st, np.float32)
        if len(st) == len(pts):
            st = st[idx]
        uv = me.uv_layers.new(name="st")
        uv.data.foreach_set("uv", st.ravel())
    if smooth:
        me.shade_smooth()
    ob = bpy.data.objects.new(name, me)
    SCENE.collection.objects.link(ob)
    ob.parent = parent
    return ob


def bake(ob) -> None:
    """Apply an object's modifiers to its mesh."""
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    old = ob.data
    ob.modifiers.clear()
    ob.data = me
    bpy.data.meshes.remove(old)


def mesh_arrays(ob):
    """An object's mesh as arrays (world space): points, face sizes, indices."""
    me = ob.data
    pts = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", pts)
    pts = pts.reshape(-1, 3)
    m = np.array(ob.matrix_world)
    pts = pts @ m[:3, :3].T + m[:3, 3]
    counts = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_total", counts)
    idx = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", idx)
    return pts, counts, idx


# --------------------------------------------------------------------------- the terrain

ROOT = group("Ground")
FEATURES = group("Features")
DEADWOOD = group("Deadwood")


def terrain() -> None:
    xs, ys, z = arr["terrain_x"], arr["terrain_y"], arr["terrain_z"]
    ny, nx = z.shape
    gx, gy = np.meshgrid(xs, ys)
    pts = np.stack([gx, gy, z], -1).reshape(-1, 3)
    ix = np.arange(nx * ny).reshape(ny, nx)
    quads = np.stack([ix[:-1, :-1], ix[:-1, 1:], ix[1:, 1:], ix[1:, :-1]], -1).reshape(-1, 4)
    holes = (job.get("adit") or {}).get("holes", []) + (job.get("shed") or {}).get("holes", [])
    if holes:  # cut away where something stands in the ground's place (the adit's rock face, its shaft)
        cen = pts[quads].mean(1)[:, :2]
        drop = np.zeros(len(quads), bool)
        for poly in holes:
            q = np.asarray(poly, float)
            inside = np.ones(len(cen), bool)
            for k in range(len(q)):  # convex, anticlockwise: left of every edge
                a_, b_ = q[k], q[(k + 1) % len(q)]
                inside &= (b_[0] - a_[0]) * (cen[:, 1] - a_[1]) - (b_[1] - a_[1]) * (cen[:, 0] - a_[0]) >= 0
            drop |= inside
        quads = quads[~drop]
    ob = mesh_object("Terrain", pts, np.full(len(quads), 4), quads.ravel(), parent=ROOT)
    # Fine relief: in summer the lumps and hollows of turf and litter; in winter, snow's soft swells and
    # wind-cut ripples. Faded out at the edge of the ground, which meets the plain beyond.
    edge = ob.vertex_groups.new(name="inner")
    x0, x1, y0, y1 = xs[0], xs[-1], ys[0], ys[-1]
    d = np.minimum.reduce([gx - x0, x1 - gx, gy - y0, y1 - gy]).ravel()
    w = np.clip(d / 4.0, 0, 1)
    for k in np.flatnonzero(w > 0):
        edge.add([int(k)], float(w[k]), "REPLACE")
    layers = ((1.6, 0.05, "big"), (0.35, 0.012, "fine")) if WINTER else ((0.7, 0.035, "big"), (0.18, 0.012, "fine"))
    for size, strength, name in layers:
        tex = bpy.data.textures.new(f"relief_{name}", "CLOUDS")
        tex.noise_scale = size
        tex.noise_depth = 2
        mod = ob.modifiers.new(f"relief_{name}", "DISPLACE")
        mod.texture = tex
        mod.texture_coords = "GLOBAL"
        mod.direction = "Z"
        mod.strength = strength
        mod.vertex_group = "inner"
    bake(ob)
    log(f"terrain: {len(pts):,} points")
    return ob


# --------------------------------------------------------------------------- stones


def _template():
    """A rounded box of quads, unit size: points, and per face its corner indices and which way it faces."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=2, use_grid_fill=True)
    bm.verts.ensure_lookup_table()
    pts = np.array([v.co[:] for v in bm.verts])
    faces = [[v.index for v in f.verts] for f in bm.faces]
    facing = np.array([np.argmax(np.abs(f.normal[:])) for f in bm.faces])
    bm.free()
    sharp = pts.copy()
    # Edges worn round, faces left flat-ish: onto a superellipsoid (exponent 7) through the box's corners.
    r = (np.sum(np.abs(2 * pts) ** 7, 1)) ** (1 / 7)
    pts = pts / r[:, None]
    return pts, np.array(faces), facing, sharp


TPL, TPL_FACES, TPL_FACING, TPL_SHARP = _template()
UV_AXES = {0: (1, 2), 1: (0, 2), 2: (0, 1)}


class Stones:
    """Many rough stones in one mesh."""

    def __init__(self, tile: float = 0.7, sharp: bool = False):
        self.pts, self.idx, self.st = [], [], []
        self.n = 0
        self.tile = tile
        self.sharp = sharp  # sawn and laid things: plain boxes, not rounded stones

    def add(self, centre, size, yaw: float, tilt=(0.0, 0.0), rough: float = 1.0, rot=None) -> None:
        size = np.asarray(size, float)
        seed = rng.uniform(0, 1000, 3)
        if self.sharp:
            p = TPL_SHARP * size
            cy, sy = math.cos(yaw), math.sin(yaw)
            rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
            ax, ay = tilt
            rx = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)], [0, math.sin(ax), math.cos(ax)]])
            ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]])
            self.pts.append(p @ (rot if rot is not None else rz @ ry @ rx).T + np.asarray(centre, float))
            self.idx.append(TPL_FACES + self.n)
            off = rng.uniform(0, 1, 2)
            for f, face in enumerate(TPL_FACES):
                a, b = UV_AXES[TPL_FACING[f]]
                self.st.append(np.c_[p[face, a], p[face, b]] / self.tile + off)
            self.n += len(TPL)
            return
        p = TPL * size
        # Rough: a broad irregularity and finer pitting, along the surface's own direction outward.
        out = TPL / np.linalg.norm(TPL, axis=1, keepdims=True)
        k = min(size)
        # Split and weathered: a broad warp, flat facets where it was split (cell noise), fine pitting.
        disp = np.array([noise.noise(Vector(q * 2.0 + seed)) * 0.14 * k
                         + noise.cell(Vector(q * 3.0 + seed)) * 0.12 * k
                         + noise.noise(Vector(q * 11 + seed)) * 0.03 * k for q in TPL])
        p += out * disp[:, None] * rough
        cy, sy = math.cos(yaw), math.sin(yaw)
        rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        ax, ay = tilt
        rx = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)], [0, math.sin(ax), math.cos(ax)]])
        ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]])
        world = p @ (rot if rot is not None else rz @ ry @ rx).T + np.asarray(centre, float)
        self.pts.append(world)
        self.idx.append(TPL_FACES + self.n)
        # Each face projected on its own two axes, each stone from its own part of the texture.
        off = rng.uniform(0, 1, 2)
        for f, face in enumerate(TPL_FACES):
            a, b = UV_AXES[TPL_FACING[f]]
            self.st.append(np.c_[p[face, a], p[face, b]] / self.tile + off)
        self.n += len(TPL)

    def object(self, name: str, parent):
        if not self.pts:
            return None
        pts = np.vstack(self.pts)
        idx = np.vstack(self.idx)
        return mesh_object(name, pts, np.full(len(idx), 4), idx.ravel(), np.vstack(self.st), parent)


def profile(heights, column: float, step: float = 0.05):
    """A wall's height along it (m), every `step`: its columns' heights, softened (fallen courses slope)."""
    h = np.asarray(heights, float)
    span = len(h) * column
    s = np.arange(0, span + 1e-6, step)
    fine = np.interp(s, (np.arange(len(h)) + 0.5) * column, h)
    fine[h[np.clip((s / column).astype(int), 0, len(h) - 1)] <= 0] = 0.0  # gaps stay sharp: doorways
    k = 4
    w = np.exp(-0.5 * (np.arange(-2 * k, 2 * k + 1) / k) ** 2)
    smooth = np.convolve(np.pad(fine, 2 * k, mode="edge"), w / w.sum(), mode="valid")
    return s, np.where(fine <= 0, 0.0, smooth)


def wall(stones: Stones, core: list, a, b, heights, column, floor, thick, big=1.0) -> float:
    """Lay one wall from a to b (its middle line) in courses on both faces, its core between. Returns how
    much of it has fallen (m^2 of face), for the rubble."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    u = (b - a) / np.linalg.norm(b - a)
    perp = np.array([-u[1], u[0]])
    yaw = math.atan2(u[1], u[0])
    s, top = profile(heights, column)
    span = s[-1]

    def top_at(x):
        return float(np.interp(x, s, top))

    tallest = float(top.max())
    for side in (-1, 1):
        z = floor - 0.12
        while z < floor + tallest + 0.1:
            hc = rng.choice([rng.uniform(0.07, 0.12), rng.uniform(0.12, 0.2)], p=[0.45, 0.55]) * big \
                * (1.2 if z < floor + 0.4 else 1.0)
            x = -rng.uniform(0, 0.3)
            while x < span:
                L = rng.uniform(0.22, 0.6) * big
                c = x + L / 2
                if 0 <= c <= span and z + 0.55 * hc < floor + top_at(c) + rng.normal(0, 0.035):
                    d = rng.uniform(0.15, 0.26)
                    prot = rng.uniform(-0.01, 0.025)
                    centre = np.r_[a + u * c + perp * side * (thick / 2 - d / 2 + prot), z + hc / 2]
                    stones.add(centre, (L - 0.025, d, hc - 0.02), yaw + rng.normal(0, 0.04),
                               (rng.normal(0, 0.03), rng.normal(0, 0.04)))
                x += L + rng.uniform(0.004, 0.02)
            z += hc
    # Through-stones and loose stones along the broken top.
    x = rng.uniform(0, 0.2)
    while x < span:
        t = top_at(x)
        if t > 0.2 and rng.random() < 0.55:
            stones.add(np.r_[a + u * x + perp * rng.normal(0, 0.05), floor + t - 0.04],
                       (rng.uniform(0.22, 0.4), thick * rng.uniform(0.7, 0.95), rng.uniform(0.08, 0.13)),
                       yaw + rng.normal(0, 0.25), (rng.normal(0, 0.06), rng.normal(0, 0.06)))
        x += rng.uniform(0.25, 0.45)
    # The core: dark rubble and mortar between the faces, a little below their tops.
    run = []
    for x, t in zip(s[::2], top[::2]):
        if t > 0.1:
            run.append((x, t))
        elif run:
            core.append((a, u, perp, run, floor, thick))
            run = []
    if run:
        core.append((a, u, perp, run, floor, thick))
    return float(np.sum(np.clip(tallest - top, 0, None)) * (s[1] - s[0]))


def core_mesh(cores):
    pts, idx = [], []
    for a, u, perp, run, floor, thick in cores:
        o = len(pts)
        w = thick / 2 - 0.09
        for x, t in run:
            c = a + u * x
            for q in ((c - perp * w, floor - 0.12), (c - perp * w, floor + t - 0.07),
                      (c + perp * w, floor + t - 0.07), (c + perp * w, floor - 0.12)):
                pts.append((*q[0], q[1]))
        n = len(run)
        for k in range(n - 1):
            p, q = o + 4 * k, o + 4 * (k + 1)
            idx += [(p, q, q + 1, p + 1), (p + 1, q + 1, q + 2, p + 2), (p + 2, q + 2, q + 3, p + 3)]
        idx += [(o, o + 1, o + 2, o + 3), (o + 4 * (n - 1) + 3, o + 4 * (n - 1) + 2, o + 4 * (n - 1) + 1, o + 4 * (n - 1))]
    pts = np.array(pts)
    st = pts[:, [0, 2]] / 0.8 + pts[:, [1]] / 0.8
    return pts, idx, st


def ground_height(x, y):
    xs, ys, z = arr["ground_x"], arr["ground_y"], arr["ground_z"]
    gx = np.clip((x - xs[0]) / (xs[1] - xs[0]), 0, len(xs) - 1.001)
    gy = np.clip((y - ys[0]) / (ys[1] - ys[0]), 0, len(ys) - 1.001)
    i, j = int(gx), int(gy)
    fx, fy = gx - i, gy - j
    return float(z[j, i] * (1 - fx) * (1 - fy) + z[j, i + 1] * fx * (1 - fy) + z[j + 1, i] * (1 - fx) * fy
                 + z[j + 1, i + 1] * fx * fy)


def ruin():
    r = job["ruin"]
    if not r:
        return []
    parent = group("Ruin", FEATURES)
    stones, cores, fallen = Stones(), [], []
    for w in r["walls"]:
        lost = wall(stones, cores, w["a"], w["b"], w["heights"], r["column"], r["floor"], r["thick"])
        fallen.append((w, lost))
    ch = r["chimney"]
    if ch:
        # The chimney: four walls round its flue, bigger stones, standing to its height, its top crumbled.
        c, yaw = np.asarray(ch["centre"]), ch["yaw"]
        u, v = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
        t = 0.32
        ha, hb = ch["along"] / 2 - t / 2, ch["across"] / 2 - t / 2
        corners = [c - u * ha - v * hb, c + u * ha - v * hb, c + u * ha + v * hb, c - u * ha + v * hb]
        for k in range(4):
            p, q = corners[k], corners[(k + 1) % 4]
            n = max(2, int((np.linalg.norm(q - p) + t) / r["column"]))
            hts = ch["height"] - np.abs(rng.normal(0, 0.12, n))
            ext = (q - p) / np.linalg.norm(q - p) * t / 2
            wall(stones, cores, p - ext, q + ext, hts, (np.linalg.norm(q - p) + t) / n, r["floor"], t, big=1.1)
    made = [stones.object("RuinStones", parent)]
    pts, idx, st = core_mesh(cores)
    made.append(mesh_object("RuinCore", pts, np.full(len(idx), 4), np.array(idx).ravel(), st, parent))
    # Fallen stones: round about each wall, most beside where it has fallen most, and a heap inside.
    rubble = Stones()
    centre = np.asarray(r["centre"])
    for w, lost in fallen:
        a, b = np.asarray(w["a"]), np.asarray(w["b"])
        u = (b - a) / np.linalg.norm(b - a)
        perp = np.array([-u[1], u[0]])
        for _ in range(min(260, int(lost * 22))):
            x = rng.uniform(0, np.linalg.norm(b - a))
            side = rng.choice([-1, 1])
            q = a + u * x + perp * side * (r["thick"] / 2 + abs(rng.normal(0.25, 0.55)))
            size = np.array([rng.uniform(0.18, 0.42), rng.uniform(0.14, 0.3), rng.uniform(0.1, 0.2)])
            z = ground_height(*q) + size[2] * rng.uniform(0.1, 0.4)
            rubble.add(np.r_[q, z], size, rng.uniform(0, 2 * math.pi), (rng.normal(0, 0.35), rng.normal(0, 0.35)))
    for _ in range(90):  # the heap inside, from the roof and the inner faces
        q = centre + rng.normal(0, 1.0, 2) * np.array([r["length"] * 0.18, r["width"] * 0.18])
        size = np.array([rng.uniform(0.18, 0.4), rng.uniform(0.14, 0.3), rng.uniform(0.1, 0.2)])
        rubble.add(np.r_[q, r["floor"] + size[2] * rng.uniform(0.1, 0.5)], size, rng.uniform(0, 2 * math.pi),
                   (rng.normal(0, 0.35), rng.normal(0, 0.35)))
    made.append(rubble.object("RuinRubble", parent))
    log(f"ruin: {stones.n // len(TPL):,} stones laid, {rubble.n // len(TPL):,} fallen")
    return [m for m in made if m is not None]


# --------------------------------------------------------------------------- parts made elsewhere


def parts():
    out = {}
    for p in job["parts"]:
        n = p["name"]
        g = p["group"]
        parent = DEADWOOD if g == "Deadwood" else bpy.data.objects.get(g) or group(g, FEATURES)
        out[n] = mesh_object(n, arr[f"{n}_pts"], arr[f"{n}_counts"], arr[f"{n}_idx"],
                             arr[f"{n}_st"] if f"{n}_st" in arr else None, parent, smooth=p.get("smooth", True))
    return out


# --------------------------------------------------------------------------- snow


def snow_tree(radius: float, density: float, voxel: float):
    """Geometry nodes: snow on what faces up, as the smoothed union of balls of snow on it."""
    nt = bpy.data.node_groups.new(f"Snow_{radius:.2f}", "GeometryNodeTree")
    nt.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    nt.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N = nt.nodes
    L = nt.links
    gin, gout = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    normal = N.new("GeometryNodeInputNormal")
    sep = N.new("ShaderNodeSeparateXYZ")
    L.new(normal.outputs["Normal"], sep.inputs["Vector"])
    up = N.new("FunctionNodeCompare")
    up.data_type, up.operation = "FLOAT", "GREATER_THAN"
    up.inputs["B"].default_value = 0.55
    L.new(sep.outputs["Z"], up.inputs["A"])
    dist = N.new("GeometryNodeDistributePointsOnFaces")
    dist.distribute_method = "RANDOM"
    dist.inputs["Density"].default_value = density
    L.new(gin.outputs["Geometry"], dist.inputs["Mesh"])
    L.new(up.outputs["Result"], dist.inputs["Selection"])
    # The ball's radius: full where the surface faces straight up, less on slopes, and lumpy.
    sep2 = N.new("ShaderNodeSeparateXYZ")
    L.new(dist.outputs["Normal"], sep2.inputs["Vector"])
    face = N.new("ShaderNodeMapRange")
    face.inputs["From Min"].default_value = 0.55
    face.inputs["From Max"].default_value = 0.95
    face.inputs["To Min"].default_value = 0.15
    face.inputs["To Max"].default_value = 1.0
    L.new(sep2.outputs["Z"], face.inputs["Value"])
    pos = N.new("GeometryNodeInputPosition")
    tex = N.new("ShaderNodeTexNoise")
    tex.inputs["Scale"].default_value = 0.8
    L.new(pos.outputs["Position"], tex.inputs["Vector"])
    lump = N.new("ShaderNodeMapRange")
    lump.inputs["From Min"].default_value = 0.3
    lump.inputs["From Max"].default_value = 0.7
    lump.inputs["To Min"].default_value = 0.85
    lump.inputs["To Max"].default_value = 1.15
    L.new(tex.outputs["Fac"], lump.inputs["Value"])
    r1 = N.new("ShaderNodeMath")
    r1.operation = "MULTIPLY"
    L.new(face.outputs["Result"], r1.inputs[0])
    L.new(lump.outputs["Result"], r1.inputs[1])
    r = N.new("ShaderNodeMath")
    r.operation = "MULTIPLY"
    r.inputs[1].default_value = radius
    L.new(r1.outputs["Value"], r.inputs[0])
    # Each ball sits a little above the surface it lies on.
    lift = N.new("ShaderNodeMath")
    lift.operation = "MULTIPLY"
    lift.inputs[1].default_value = 0.35
    L.new(r.outputs["Value"], lift.inputs[0])
    offset = N.new("ShaderNodeCombineXYZ")
    L.new(lift.outputs["Value"], offset.inputs["Z"])
    # Only where the sky is open above: snow does not reach a stone's top under the stone laid on it.
    pos2 = N.new("GeometryNodeInputPosition")
    above = N.new("ShaderNodeVectorMath")
    above.operation = "ADD"
    above.inputs[1].default_value = (0.0, 0.0, 0.015)
    L.new(pos2.outputs["Position"], above.inputs[0])
    ray = N.new("GeometryNodeRaycast")
    L.new(gin.outputs["Geometry"], ray.inputs["Target Geometry"])
    L.new(above.outputs["Vector"], ray.inputs["Source Position"])
    ray.inputs["Ray Direction"].default_value = (0.0, 0.0, 1.0)
    ray.inputs["Ray Length"].default_value = 6.0
    drop = N.new("GeometryNodeDeleteGeometry")
    drop.domain = "POINT"
    L.new(dist.outputs["Points"], drop.inputs["Geometry"])
    L.new(ray.outputs["Is Hit"], drop.inputs["Selection"])
    setp = N.new("GeometryNodeSetPosition")
    L.new(drop.outputs["Geometry"], setp.inputs["Geometry"])
    L.new(offset.outputs["Vector"], setp.inputs["Offset"])
    vol = N.new("GeometryNodePointsToVolume")
    vol.resolution_mode = "VOXEL_SIZE"
    vol.inputs["Voxel Size"].default_value = voxel
    vol.inputs["Density"].default_value = 1.0
    L.new(setp.outputs["Geometry"], vol.inputs["Points"])
    L.new(r.outputs["Value"], vol.inputs["Radius"])
    mesh = N.new("GeometryNodeVolumeToMesh")
    mesh.resolution_mode = "GRID"
    mesh.inputs["Threshold"].default_value = 0.2
    L.new(vol.outputs["Volume"], mesh.inputs["Volume"])
    L.new(mesh.outputs["Mesh"], gout.inputs["Geometry"])
    return nt


def snow_on(name: str, sources, radius: float, density: float, voxel: float, parent):
    """A snow object over these objects."""
    meshes = [mesh_arrays(o) for o in sources if o is not None]
    if not meshes:
        return None
    pts, counts, idx, off = [], [], [], 0
    for p, c, i in meshes:
        pts.append(p)
        counts.append(c)
        idx.append(i + off)
        off += len(p)
    ob = mesh_object(name, np.vstack(pts), np.concatenate(counts), np.concatenate(idx), parent=parent)
    mod = ob.modifiers.new("snow", "NODES")
    mod.node_group = snow_tree(radius, density, voxel)
    sm = ob.modifiers.new("soften", "SMOOTH")
    sm.factor, sm.iterations = 1.0, 14
    dec = ob.modifiers.new("lighten", "DECIMATE")
    dec.ratio = 0.25
    bake(ob)
    ob.data.shade_smooth()
    me = ob.data
    pts = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", pts)
    uv = me.uv_layers.new(name="st")
    loops = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", loops)
    p = pts.reshape(-1, 3)[loops]
    uv.data.foreach_set("uv", (p[:, :2] / 2.6).astype(np.float32).ravel())
    log(f"snow {name}: {len(me.polygons):,} faces")
    return ob



# --------------------------------------------------------------------------- built things


class Tubes:
    """Round bars and poles along polylines, in one mesh."""

    def __init__(self, tile: float = 1.0):
        self.pts, self.idx, self.st, self.n, self.tile = [], [], [], 0, tile

    def add(self, path, radius, sides: int = 10, caps: bool = True) -> None:
        path = np.asarray(path, float)
        r = np.broadcast_to(np.asarray(radius, float), (len(path),))
        tang = np.gradient(path, axis=0)
        tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
        ref = np.array([0, 0, 1.0]) if abs(tang[0, 2]) < 0.9 else np.array([1.0, 0, 0])
        side = np.cross(tang, ref)
        side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-9)
        up = np.cross(side, tang)
        a = np.linspace(0, 2 * math.pi, sides + 1)
        ring = np.cos(a)[None, :, None] * side[:, None] + np.sin(a)[None, :, None] * up[:, None]
        pts = path[:, None] + r[:, None, None] * ring
        along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        n, m = len(path), sides + 1
        ix = np.arange(n * m).reshape(n, m) + self.n
        quads = np.stack([ix[:-1, :-1], ix[1:, :-1], ix[1:, 1:], ix[:-1, 1:]], -1).reshape(-1, 4)
        st = np.stack(np.meshgrid(a / (2 * math.pi) * 2 * math.pi * r.mean(), along), -1).reshape(-1, 2) / self.tile
        self.pts.append(pts.reshape(-1, 3))
        self.st.append(st)
        faces = [list(q) for q in quads]
        self.n += n * m
        if caps:
            for end in (0, n - 1):
                c = path[end]
                self.pts.append(c[None])
                self.st.append(np.zeros((1, 2)))
                ci = self.n
                self.n += 1
                rim = ix[end, :-1]
                for k in range(sides):
                    tri = [ci, int(rim[k]), int(rim[(k + 1) % sides])]
                    faces.append(tri if end else tri[::-1])
        self.idx.append(faces)

    def object(self, name, parent, smooth=True):
        if not self.pts:
            return None
        faces = [f for group_ in self.idx for f in group_]
        pts = np.vstack(self.pts)
        st = np.vstack(self.st)
        return mesh_object(name, pts, [len(f) for f in faces], np.concatenate(faces), st, parent, smooth)


def frame(axis) -> np.ndarray:
    """A rotation whose x axis is `axis` (its z as near up as can be)."""
    x = np.asarray(axis, float)
    x /= np.linalg.norm(x)
    ref = np.array([0, 0, 1.0]) if abs(x[2]) < 0.95 else np.array([0, 1.0, 0])
    y = np.cross(ref, x)
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    return np.stack([x, y, z], 1)


def beam(pieces: Stones, a, b, w: float, d: float, rough: float = 0.06) -> None:
    """A sawn timber from a to b, w by d, its edges worn."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    pieces.add((a + b) / 2, (np.linalg.norm(b - a), w, d), 0.0, rough=rough, rot=frame(b - a))


BVH = {}


def surface_z(x: float, y: float, default: float) -> float:
    """The terrain's surface (as made, snow and relief included) under a point."""
    from mathutils.bvhtree import BVHTree
    if "t" not in BVH:
        ob = bpy.data.objects["Terrain"]
        BVH["t"] = BVHTree.FromObject(ob, bpy.context.evaluated_depsgraph_get())
    hit = BVH["t"].ray_cast(Vector((x, y, 500.0)), Vector((0, 0, -1)))
    return float(hit[0].z) if hit[0] is not None else default


MEASURED = {}


def trig_station():
    t = job.get("trig")
    if not t:
        return []
    parent = group("Trig", FEATURES)
    mark = np.asarray(t["mark"])
    timber, concrete, white, black, brass, metal = Stones(1.2), Stones(0.8), Stones(1.0), Stones(1.0), Stones(0.3), Tubes(0.5)
    c, s_ = math.cos(t["turn"]), math.sin(t["turn"])
    apex = mark + np.array([0, 0, t["apex"]])
    feet = []
    for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
        off = np.array([sx * c - sy * s_, sx * s_ + sy * c]) * t["legs"]
        foot = np.r_[mark[:2] + off, ground_height(*(mark[:2] + off)) - 0.25]
        feet.append(foot)
        beam(timber, foot, apex + np.r_[off * 0.07, 0.0], 0.1, 0.1)
        concrete.add(np.r_[foot[:2], foot[2] + 0.22], (0.3, 0.3, 0.16), t["turn"], rough=0.15)
    for hgt in (0.85, 2.0):  # two rings of braces, a little in from each leg
        f = hgt / t["apex"]
        ring = [foot + (apex - foot) * ((hgt + 0.25) / (t["apex"] + 0.25)) for foot in feet]
        for k in range(4):
            beam(timber, ring[k], ring[(k + 1) % 4], 0.075, 0.035)
    top = np.asarray(t["mast_top"])
    metal.add(np.array([mark + np.array([0, 0, 0.3]), top]), 0.055, 12)  # the mast, painted white below the vanes
    # Two vanes crossed on the mast's top, each quartered black and white.
    for k, yaw in enumerate((t["turn"], t["turn"] + math.pi / 2)):
        u = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        for qu, (du, dz) in enumerate(((-1, 1), (1, 1), (1, -1), (-1, -1))):
            centre = top + u * du * 0.22 + np.array([0, 0, dz * 0.15 + 0.25])
            (black if (qu + k) % 2 else white).add(centre, (0.44, 0.022, 0.3), yaw, rough=0.02)
    # The mark: a concrete block flush with the ground, a bronze disc set in its top.
    concrete.add(mark + np.array([0, 0, -0.14]), (0.34, 0.34, 0.3), t["turn"], rough=0.12)
    brass.add(mark + np.array([0, 0, 0.012]), (0.09, 0.09, 0.012), 0.0, rough=0.0)
    # Reference marks: galvanised pipe, aluminium cap, and a white marker post 0.4 m off with a plate.
    caps = Stones(0.3)
    posts = Stones(1.0)
    for q in t["refs"]:
        q = np.asarray(q)
        metal.add(np.array([q - [0, 0, 0.6], q + [0, 0, 0.04]]), 0.025, 10)
        caps.add(q + [0, 0, 0.05], (0.065, 0.065, 0.02), 0.0, rough=0.0)
        away = (q[:2] - mark[:2]) / max(np.linalg.norm(q[:2] - mark[:2]), 1e-6)
        pp = q[:2] + away * 0.45
        gz = ground_height(*pp)
        yaw = math.atan2(away[1], away[0])
        posts.add(np.r_[pp, gz + 0.35], (0.09, 0.09, 1.1), yaw, rough=0.04)
        caps.add(np.r_[pp - away * 0.05, gz + 0.72], (0.006, 0.12, 0.16), yaw, rough=0.0)
    MEASURED["trig_station"] = [float(v) for v in mark + [0, 0, 0.018]]
    return [o for o in (timber.object("TrigTimber", parent), concrete.object("TrigConcrete", parent),
                        white.object("TrigVaneWhite", parent), black.object("TrigVaneBlack", parent),
                        brass.object("TrigDisc", parent), metal.object("TrigMetal", parent),
                        caps.object("TrigCaps", parent), posts.object("TrigMarkerPosts", parent)) if o]


def targets():
    pts = job.get("targets") or []
    if not pts:
        return []
    parent = group("Control", FEATURES)
    white, black = Stones(1.0), Stones(1.0)
    MEASURED["targets"] = []
    for k, (x, y) in enumerate(pts):
        z = surface_z(x, y, ground_height(x, y))
        yaw = rng.uniform(0, math.pi / 2)
        u = np.array([math.cos(yaw), math.sin(yaw)])
        v = np.array([-u[1], u[0]])
        for qu, (a, b) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
            c = np.array([x, y]) + (u * a + v * b) * 0.15
            (black if qu % 2 else white).add(np.r_[c, z + 0.006], (0.3, 0.3, 0.012), yaw, rough=0.0)
        MEASURED["targets"].append([float(x), float(y), float(z + 0.012)])
    return [white.object("TargetWhite", parent), black.object("TargetBlack", parent)]


def benchmark():
    r = job.get("ruin")
    if not r or not r.get("chimney"):
        return []
    from mathutils.bvhtree import BVHTree
    stones = bpy.data.objects.get("RuinStones")
    if stones is None:
        return []
    ch = r["chimney"]
    yaw = ch["yaw"]
    out = np.array([-math.sin(yaw), math.cos(yaw)])  # off the chimney's broad face
    c = np.asarray(ch["centre"])
    z = r["floor"] + 0.4
    tree = BVHTree.FromObject(stones, bpy.context.evaluated_depsgraph_get())
    for sgn in (1, -1):
        start = c + out * sgn * 2.0
        hit = tree.ray_cast(Vector((*start, z)), Vector((*(-out * sgn), 0.0)))
        if hit[0] is not None:
            p, n = np.array(hit[0][:]), np.array(hit[1][:])
            bolt = Tubes(0.2)
            bolt.add(np.array([p - n * 0.05, p + n * 0.012]), 0.016, 10)
            MEASURED["benchmark"] = [float(v) for v in p + n * 0.012]
            return [bolt.object("BenchmarkBolt", group("Benchmark", FEATURES))]
    return []


def culvert():
    c = job.get("culvert")
    if not c:
        return []
    parent = group("Culvert", FEATURES)
    along = np.r_[np.asarray(c["along"]), 0.0]
    centre = np.r_[np.asarray(c["centre"]), c["invert"] + 0.3]
    half = c["length"] / 2
    pipe = Tubes(0.8)
    a, b = centre - along * half, centre + along * half
    pipe.add(np.array([a, b]), 0.36, 20, caps=False)
    inner = Tubes(0.8)
    inner.add(np.array([b + along * 0.01, a - along * 0.01]), 0.3, 20, caps=False)
    walls = Stones(0.8)
    yaw = math.atan2(along[1], along[0]) + math.pi / 2
    for end, sgn in ((a, -1), (b, 1)):
        top = c["road"] - 0.15
        for side in (-1, 1):  # a headwall either side of the pipe's end, and its sill
            u = np.array([math.cos(yaw), math.sin(yaw), 0.0])
            walls.add(np.r_[(end + u * side * 0.95)[:2], (c["invert"] - 0.25 + top) / 2],
                      (1.25, 0.25, top - c["invert"] + 0.25), yaw, rough=0.03)
        walls.add(np.r_[end[:2], top - 0.12], (0.75, 0.25, 0.3), yaw, rough=0.03)
        walls.add(np.r_[(end + along * sgn * 0.35)[:2], c["invert"] - 0.12], (2.6, 0.7, 0.18), yaw, rough=0.05)
    # Rip-rap: rocks in the bed below the outlet, and round the inlet.
    rip = Stones(0.7)
    for end, sgn, n in ((b, 1, 30), (a, -1, 14)):
        for _ in range(n):
            q = end[:2] + along[:2] * sgn * rng.uniform(0.6, 3.0) + np.array([-along[1], along[0]]) * rng.normal(0, 0.7)
            size = np.array([rng.uniform(0.2, 0.45), rng.uniform(0.18, 0.35), rng.uniform(0.12, 0.25)])
            rip.add(np.r_[q, c["invert"] - 0.05 + size[2] * 0.2], size, rng.uniform(0, 6.3),
                    (rng.normal(0, 0.3), rng.normal(0, 0.3)))
    return [o for o in (pipe.object("CulvertPipe", parent), inner.object("CulvertBore", parent),
                        walls.object("CulvertHeadwalls", parent), rip.object("CulvertRipRap", parent)) if o]


def gate():
    g = job.get("gate")
    if not g:
        return []
    parent = group("Gate", FEATURES)
    hinge, latch = np.asarray(g["hinge"]), np.asarray(g["latch"])
    u = (latch - hinge)
    u[2] = 0
    u /= np.linalg.norm(u)
    posts, steel = Tubes(0.9), Tubes(0.5)
    for p, sgn in ((hinge, -1), (latch, 1)):  # strainers, with a stay back along the fence
        posts.add(np.array([p - [0, 0, 0.6], p + [0, 0, 1.45]]), 0.1, 12)
        posts.add(np.array([p + [0, 0, 0.95], p + u * sgn * 1.7 - [0, 0, 0.15]]), 0.055, 10)
    # The gate: a galvanised pipe frame, five rails, a diagonal brace, hung a little in from the hinge post.
    w = g["width_m"]
    o0 = hinge + u * 0.13 + np.array([0, 0, 0.12])
    h = 1.08
    frame_ = [o0, o0 + u * w, o0 + u * w + [0, 0, h], o0 + [0, 0, h], o0]
    for a_, b_ in zip(frame_[:-1], frame_[1:]):
        steel.add(np.array([a_, b_]), 0.021, 10)
    for k in range(1, 5):
        steel.add(np.array([o0 + [0, 0, h * k / 5], o0 + u * w + [0, 0, h * k / 5]]), 0.012, 8)
    steel.add(np.array([o0, o0 + u * w * 0.5 + [0, 0, h]]), 0.014, 8)
    for z in (0.25, 0.9):  # hinges
        steel.add(np.array([hinge + [0, 0, z + 0.12] + u * 0.1, hinge + [0, 0, z + 0.12] + u * 0.16]), 0.03, 8)
    return [posts.object("GatePosts", parent), steel.object("GateSteel", parent)]


def stockpile():
    sp = job.get("stockpile")
    if not sp:
        return []
    parent = group("Stockpile", FEATURES)
    h = arr["stockpile_h"]
    ny, nx = h.shape
    xs = sp["origin"][0] + np.arange(nx) * sp["cell"]
    ys = sp["origin"][1] + np.arange(ny) * sp["cell"]
    gx, gy = np.meshgrid(xs, ys)
    ground = np.vectorize(ground_height)(gx, gy)
    z = ground + h - np.where(h <= 0.005, 0.06, 0.0)
    pts = np.stack([gx, gy, z], -1).reshape(-1, 3)
    ix = np.arange(nx * ny).reshape(ny, nx)
    quads = np.stack([ix[:-1, :-1], ix[:-1, 1:], ix[1:, 1:], ix[1:, :-1]], -1).reshape(-1, 4)
    keep = (h[:-1, :-1] + h[:-1, 1:] + h[1:, 1:] + h[1:, :-1]).ravel() > 0.004
    quads = quads[keep]
    ob = mesh_object("StockpileHeap", pts, np.full(len(quads), 4), quads.ravel(), pts[:, :2] / 1.4, parent)
    # Cobbles that rolled down its faces to the toe, and a few on it.
    cob = Stones(0.5)
    zz = z
    on = np.argwhere(h > 0.02)
    for _ in range(420):
        j, i = on[rng.integers(len(on))]
        if h[j, i] > 0.6 and rng.random() < 0.6:  # most lie low on the faces and at the toe
            continue
        size = np.array([rng.uniform(0.05, 0.2), rng.uniform(0.04, 0.16), rng.uniform(0.03, 0.12)])
        cob.add((gx[j, i], gy[j, i], zz[j, i] + size[2] * 0.2), size, rng.uniform(0, 6.3),
                (rng.normal(0, 0.4), rng.normal(0, 0.4)))
    return [ob, cob.object("StockpileCobbles", parent)]


def _wander(v):
    """How the ruts wander from their line (m): the same as TrackSurface.mdl's."""
    return 0.06 * np.sin(v / 7.3) + 0.04 * np.sin(v / 2.9 + 1.3)


def track_surface():
    """The farm track's own surface, finer than the terrain: two wheel ruts worn 10-15 cm deep and
    wandering, berms of pushed-up gravel beside them, a crowned grass strip between, potholes along
    the ruts (the deeper ones holding water), corrugations, the gravel's own relief from its scan, and
    loose stones. Its edges come down onto the terrain, which is lowered under it."""
    t = job.get("track")
    if not t or WINTER:
        return []
    parent = group("Track", FEATURES)
    c, lv, H = np.asarray(t["centre"]), np.asarray(t["level"]), t["half"]
    seg = np.linalg.norm(np.diff(c, axis=0), axis=1)
    s0 = np.r_[0, np.cumsum(seg)]
    sv = np.arange(0, s0[-1], 0.045)
    cx, cy, lev = np.interp(sv, s0, c[:, 0]), np.interp(sv, s0, c[:, 1]), np.interp(sv, s0, lv)
    cen = np.c_[cx, cy]
    tang = np.gradient(cen, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    left = np.c_[-tang[:, 1], tang[:, 0]]
    offs = np.linspace(-(H + 0.15), H + 0.15, 79)
    S, O = np.meshgrid(sv, offs, indexing="ij")
    X = cx[:, None] + left[:, None, 0] * O
    Y = cy[:, None] + left[:, None, 1] * O
    w = _wander(S)
    rl = np.exp(-((O - (0.85 + w)) / 0.2) ** 2)
    rr = np.exp(-((O + (0.85 - w)) / 0.2) ** 2)
    deep = 0.11 + 0.035 * np.sin(S / 9.1) * np.sin(S / 3.7 + 1.0)
    berm = sum(0.035 * np.exp(-((O - m) / 0.12) ** 2) for m in (0.85 + w + 0.33, 0.85 + w - 0.33,
                                                                 -(0.85 - w) + 0.33, -(0.85 - w) - 0.33))
    hump = 0.045 * np.exp(-(O / 0.3) ** 2)
    Z = lev[:, None] - 0.03 * np.abs(O) - deep * (rl + rr) + berm + hump
    Z += 0.007 * np.sin(S * 2 * math.pi / 0.7) * (np.abs(O) < H)
    # Potholes along the ruts, and water in the deeper ones.
    holes = []
    for _ in range(int(sv[-1] / 9)):
        hs, side = rng.uniform(2, sv[-1] - 2), rng.choice([-1, 1])
        ho = side * 0.85 + rng.normal(0, 0.12)
        a_, b_, d_ = rng.uniform(0.35, 0.8), rng.uniform(0.25, 0.45), rng.uniform(0.05, 0.12)
        Z -= d_ * np.exp(-(((S - hs) / a_) ** 2 + ((O - ho) / b_) ** 2))
        holes.append((hs, ho, a_, b_, d_))
    # Down onto the terrain at its edges and at both ends.
    edge = np.clip((np.abs(O) - (H - 0.05)) / 0.2, 0, 1)
    ends = np.clip(1 - np.minimum(S, sv[-1] - S) / 2.0, 0, 1)
    blend = np.maximum(edge, ends)
    need = blend > 0
    ground = np.zeros_like(Z)
    for i, j in zip(*np.nonzero(need)):
        ground[i, j] = surface_z(float(X[i, j]), float(Y[i, j]), float(Z[i, j])) - 0.02
    Z = np.where(need, Z * (1 - blend) + ground * blend, Z)
    ni, nj = Z.shape
    pts = np.stack([X, Y, Z], -1).reshape(-1, 3)
    ix = np.arange(ni * nj).reshape(ni, nj)
    quads = np.stack([ix[:-1, :-1], ix[1:, :-1], ix[1:, 1:], ix[:-1, 1:]], -1).reshape(-1, 4)
    st = np.stack([O, S], -1).reshape(-1, 2)
    ob = mesh_object("TrackSurface", pts, np.full(len(quads), 4), quads.ravel(), st, parent)
    # The gravel's relief from its scan, less in the muddy ruts and none at the edges.
    disp_uv = ob.data.uv_layers.new(name="relief")
    loops = np.empty(len(ob.data.loops), np.int32)
    ob.data.loops.foreach_get("vertex_index", loops)
    disp_uv.data.foreach_set("uv", (st[loops] / 1.0).astype(np.float32).ravel())
    vg = ob.vertex_groups.new(name="gravel")
    weight = ((1 - 0.7 * np.clip(rl + rr, 0, 1)) * (1 - blend)).ravel()
    for k in np.flatnonzero(weight > 0.02):
        vg.add([int(k)], float(weight[k]), "REPLACE")
    img = bpy.data.images.load(job["gravel_disp"], check_existing=True)
    img.colorspace_settings.name = "Non-Color"
    tex = bpy.data.textures.new("gravel_relief", "IMAGE")
    tex.image = img
    mod = ob.modifiers.new("relief", "DISPLACE")
    mod.texture, mod.texture_coords, mod.uv_layer = tex, "UV", "relief"
    mod.direction, mod.strength, mod.mid_level, mod.vertex_group = "Z", 0.03, 0.5, "gravel"
    bake(ob)
    ob.data.shade_smooth()
    ob.data.uv_layers.remove(ob.data.uv_layers["relief"])
    made = [ob]
    # Puddles.
    pool = []
    for hs, ho, a_, b_, d_ in holes:
        if d_ < 0.075:
            continue
        i = int(np.clip(hs / 0.045, 0, ni - 1))
        cpt = np.array([cx[i], cy[i]]) + left[i] * ho
        zb = float(lev[i] - 0.03 * abs(ho) - deep[i, 0] - d_ + 0.0)
        ang = np.linspace(0, 2 * math.pi, 17)[:-1]
        ring = cpt + np.outer(np.cos(ang) * a_ * 0.75, tang[i]) + np.outer(np.sin(ang) * b_ * 0.75, left[i])
        pool.append((np.c_[ring, np.full(len(ring), zb + d_ * 0.6)], np.r_[cpt, zb + d_ * 0.6]))
    if pool:
        pts_, idx_, cnt_, n = [], [], [], 0
        for ring, centre in pool:
            pts_.append(np.vstack([centre[None], ring]))
            m = len(ring)
            for k in range(m):
                idx_ += [n, n + 1 + k, n + 1 + (k + 1) % m]
                cnt_.append(3)
            n += m + 1
        P = np.vstack(pts_)
        made.append(mesh_object("TrackPuddles", P, cnt_, idx_, P[:, :2] / 2.0, parent))
    # Loose stones: kicked out of the ruts onto the berms and the strip, and along the edges.
    loose = Stones(0.5)
    for _ in range(int(sv[-1] * 18)):
        i = int(rng.integers(0, ni))
        o = float(rng.choice([rng.normal(0, 0.25), rng.normal(1.2, 0.25), rng.normal(-1.2, 0.25), rng.uniform(-H, H)]))
        o = float(np.clip(o, -H, H))
        j = int(np.argmin(np.abs(offs - o)))
        q = np.r_[cx[i] + left[i, 0] * o, cy[i] + left[i, 1] * o, Z[i, j]]
        size = np.array([rng.uniform(0.02, 0.11), rng.uniform(0.02, 0.08), rng.uniform(0.012, 0.05)])
        loose.add(q + [0, 0, size[2] * 0.15], size, rng.uniform(0, 6.3), (rng.normal(0, 0.3), rng.normal(0, 0.3)))
    made.append(loose.object("TrackStones", parent))
    log(f"track: {len(pts):,} points, {len(holes)} potholes, {len(pool)} with water")
    return made


def power_line():
    pl = job.get("power")
    if not pl:
        return []
    parent = group("PowerLine", FEATURES)
    poles, arms, porcelain, wire, tags = Tubes(1.2), Stones(1.0), Tubes(0.3), Tubes(1.0), Stones(0.2)
    heading = pl["heading"]
    v = np.array([-math.sin(heading), math.cos(heading), 0.0])
    for k, (base, top) in enumerate(zip(pl["bases"], pl["tops"])):
        base, top = np.asarray(base), np.asarray(top)
        n = 8
        path = np.array([base - [0, 0, 1.2] + (top - base) * 0.0] + [base + (top - base) * t for t in np.linspace(0, 1, n)])
        poles.add(path, np.r_[0.16, np.linspace(0.16, 0.115, n)], 14)
        arm_c = top - [0, 0, 0.45]
        arms.add(arm_c, (0.11, 2.5, 0.1), heading, rough=0.04)
        for side in (-1, 1):  # pin insulators
            pin = arm_c + v * side * 1.05 + [0, 0, 0.05]
            porcelain.add(np.array([pin, pin + [0, 0, 0.13]]), np.array([0.045, 0.03]), 12)
            for z in (0.04, 0.09):
                porcelain.add(np.array([pin + [0, 0, z], pin + [0, 0, z + 0.012]]), 0.06, 12)
        tags.add(base + v * -0.17 + [0, 0, 2.4], (0.11, 0.004, 0.16), heading + math.pi / 2, rough=0.0)
    for span in pl["conductors"]:
        wire.add(np.asarray(span), 0.009, 6, caps=False)
    for g in pl["guys"]:
        wire.add(np.asarray(g), 0.007, 6, caps=False)
        porcelain.add(np.array([g[-1] - np.array([0, 0, 0.2]), g[-1] + np.array([0, 0, 0.05])]), 0.06, 10)
    return [o for o in (poles.object("PowerPoles", parent), arms.object("PowerCrossarms", parent),
                        porcelain.object("PowerInsulators", parent), wire.object("PowerWires", parent, smooth=True),
                        tags.object("PowerPoleTags", parent)) if o]


def sample_plot():
    pt = job.get("plot")
    if not pt:
        return []
    parent = group("SamplePlot", FEATURES)
    pegs, tape, tags, paint = Stones(0.5), Stones(0.3), Stones(0.1), Tubes(0.3)
    c = np.asarray(pt["centre"])
    for k in range(9):
        if k == 0:
            q = c
        else:
            a = 2 * math.pi * (k - 1) / 8
            q = c + pt["radius"] * np.array([math.sin(a), math.cos(a)])
        z = ground_height(*q)
        pegs.add(np.r_[q, z + 0.15], (0.05, 0.05, 0.6), rng.uniform(0, 3), rough=0.03)
        tape.add(np.r_[q + [0.03, 0], z + 0.32], (0.004, 0.025, 0.3), rng.uniform(0, 3), rough=0.0)
    for tr in pt["trees"]:
        x, y, z, dbh = tr["x"], tr["y"], tr["z"], tr["dbh"]
        to = c - np.array([x, y])
        to /= max(np.linalg.norm(to), 1e-6)
        r = dbh / 2
        yaw = math.atan2(to[1], to[0])
        tags.add(np.r_[np.array([x, y]) + to * (r + 0.006), z + 1.55], (0.004, 0.05, 0.035), yaw, rough=0.0)
        a = np.linspace(0, 2 * math.pi, 25)
        ring = np.stack([x + (r + 0.006) * np.cos(a), y + (r + 0.006) * np.sin(a), np.full_like(a, z + 1.4)], -1)
        paint.add(ring, 0.012, 6, caps=False)
    return [o for o in (pegs.object("PlotPegs", parent), tape.object("PlotTape", parent),
                        tags.object("PlotTags", parent), paint.object("PlotPaint", parent)) if o]


# --------------------------------------------------------------------------- the church

B_ = 0.24  # brick dressing's depth round an opening


def _hole_half(o, z):
    """Half the opening's width at height z (above the ground), 0 where it is not open."""
    w, sill, spring, arch = o["width"], o["sill"], o["spring"], o["arch"]
    if arch == "rose":
        r = w / 2
        dz = z - spring
        return math.sqrt(max(r * r - dz * dz, 0.0)) if abs(dz) < r else 0.0
    if z < sill:
        return 0.0
    if z <= spring:
        return w / 2
    dz = z - spring
    if arch == "pointed":
        v = math.sqrt(max(w * w - dz * dz, 0.0)) - w / 2
        return max(v, 0.0)
    return math.sqrt(max((w / 2) ** 2 - dz * dz, 0.0))


def _surround_half(o, z):
    """Half the width of the opening with its brick dressing round it (and its sill), at height z."""
    w, sill, spring, arch = o["width"], o["sill"], o["spring"], o["arch"]
    if arch == "rose":
        r = w / 2 + B_
        dz = z - spring
        return math.sqrt(max(r * r - dz * dz, 0.0)) if abs(dz) < r else 0.0
    if not o.get("door") and sill - 0.12 <= z < sill:
        return w / 2 + 0.18  # the sill stone
    if z < sill:
        return 0.0
    if z <= spring:
        return w / 2 + B_
    dz = z - spring
    if arch == "pointed":
        v = math.sqrt(max((w + B_) ** 2 - dz * dz, 0.0)) - w / 2
        return max(v, 0.0)
    return math.sqrt(max((w / 2 + B_) ** 2 - dz * dz, 0.0))


def _outline(o, f, n=48):
    """An opening's outline in (s, z) relative to its centre line, by its half-width function f."""
    lo = o["spring"] - o["width"] / 2 - B_ - 0.02 if o["arch"] == "rose" else o["sill"] - (0.12 if f is _surround_half and not o.get("door") else 0.0)
    hi = o["spring"] + o["width"] + B_ + 0.02
    zs = np.linspace(lo, hi, n * 3)
    hw = np.array([f(o, z) for z in zs])
    keep = hw > 1e-4
    zs, hw = zs[keep], hw[keep]
    return np.r_[zs, zs[::-1]], np.r_[hw, -hw[::-1]]


class ChurchWall:
    def __init__(self, ch, w):
        self.ch, self.w = ch, w
        self.a, self.b = np.asarray(w["a"]), np.asarray(w["b"])
        self.u = (self.b - self.a) / np.linalg.norm(self.b - self.a)
        self.n = np.array([self.u[1], -self.u[0]])  # outward
        self.span = w["span"]
        self.G = ch["ground"]

    def top(self, s):
        ch = self.ch
        if not self.w["gable"]:
            return np.full_like(np.asarray(s, float), ch["eave"])
        off = np.abs(np.asarray(s, float) - self.span / 2)
        return ch["ridge"] - (ch["ridge"] - ch["eave"]) / (ch["width"] / 2) * off - 0.03

    def world(self, s, z, off=0.0):
        s, z, off = np.broadcast_arrays(np.asarray(s, float), np.asarray(z, float), np.asarray(off, float))
        xy = self.a[None] + np.outer(s.ravel(), self.u) + np.outer(off.ravel(), self.n)
        return np.c_[xy, self.G + z.ravel()].reshape(*s.shape, 3)

    def rot(self, radial_sz, tangent_sz):
        """Rotation with local x along a direction in the wall's plane (s, z), y the wall's normal."""
        R = np.array([*(self.u * radial_sz[0]), radial_sz[1]])
        T = np.array([*(self.u * tangent_sz[0]), tangent_sz[1]])
        N = np.array([*self.n, 0.0])
        return np.stack([R, N, T], 1)

    def blocked(self, z0, z1):
        out = []
        for o in self.w["openings"]:
            hw = max(_surround_half(o, z) for z in np.linspace(z0, z1, 5))
            if hw > 0:
                out.append((o["s"] - hw - 0.01, o["s"] + hw + 0.01))
        return out


def church_walls(ch, stones: Stones, bricks: Stones, dress: Stones, iron: Tubes, glass_out: list):
    t = ch["thick"]
    for w in ch["walls"]:
        W = ChurchWall(ch, w)
        Q = 0.34
        z = -0.12
        tallest = float(W.top(W.span / 2))
        # Stone courses on the outer face, round the dressings, quoins and the eaves' brick band.
        while z < tallest:
            hc = rng.choice([rng.uniform(0.09, 0.13), rng.uniform(0.13, 0.2)], p=[0.4, 0.6]) * (1.15 if z < 0.4 else 1.0)
            z1 = z + hc
            free = [(Q, W.span - Q)]
            cuts = W.blocked(z, z1)
            if not w["gable"] and z1 > ch["eave"] - 0.27:
                cuts.append((-1, W.span + 1))
            for lo, hi in sorted(cuts):
                nf = []
                for a_, b_ in free:
                    if hi <= a_ or lo >= b_:
                        nf.append((a_, b_))
                    else:
                        if lo > a_:
                            nf.append((a_, lo))
                        if hi < b_:
                            nf.append((hi, b_))
                free = nf
            for a_, b_ in free:
                x = a_
                while x < b_ - 0.06:
                    L = min(rng.uniform(0.22, 0.55), b_ - x)
                    if b_ - (x + L) < 0.1:
                        L = b_ - x
                    c = x + L / 2
                    top = float(np.min(W.top(np.linspace(x, x + L, 4))))
                    if z1 - 0.02 <= top:
                        d = rng.uniform(0.15, 0.24)
                        prot = rng.uniform(-0.008, 0.02)
                        centre = W.world(c, z + hc / 2, t / 2 - d / 2 + prot)
                        stones.add(centre, (L - 0.018, d, hc - 0.016), math.atan2(W.u[1], W.u[0]) + rng.normal(0, 0.02),
                                   (rng.normal(0, 0.02), rng.normal(0, 0.03)), rough=0.8)
                    x += L + rng.uniform(0.004, 0.012)
            z = z1
        yaw = math.atan2(W.u[1], W.u[0])
        # Brick quoins at both ends, up to the top, long and short in turn; the eaves' band of brick.
        zb, k = -0.12, 0
        while zb < tallest:
            for end in (0, 1):
                L = Q if k % 2 == 0 else Q * 0.62
                s = L / 2 if end == 0 else W.span - L / 2
                top = float(W.top(s))
                if zb + 0.076 < top:
                    bricks.add(W.world(s, zb + 0.038, 0.015), (L - 0.01, t - 0.03, 0.074), yaw, rough=0.02)
                if k % 2 == 1 and zb + 0.076 < top:  # the short course's other half
                    s2 = Q * 0.62 + (Q * 0.38) / 2 if end == 0 else W.span - Q * 0.62 - (Q * 0.38) / 2
                    bricks.add(W.world(s2, zb + 0.038, t / 2 - 0.06), (Q * 0.38 - 0.01, 0.12, 0.074), yaw, rough=0.02)
            if not w["gable"] and zb + 0.076 > ch["eave"] - 0.27 and zb < ch["eave"]:
                x = Q
                while x < W.span - Q - 0.05:
                    L = min(0.23 if (k + int(x / 0.23)) % 2 else 0.115, W.span - Q - x)
                    bricks.add(W.world(x + L / 2, zb + 0.038, t / 2 - 0.06), (L - 0.01, 0.12, 0.074), yaw, rough=0.02)
                    x += L
            zb += 0.086
            k += 1
        for o in w["openings"]:
            _dress_opening(W, o, bricks, dress, iron, glass_out)
    return


def _dress_opening(W, o, bricks, dress, iron, glass_out):
    t = W.ch["thick"]
    yaw = math.atan2(W.u[1], W.u[0])
    s0, wid, sill, spring, arch = o["s"], o["width"], o["sill"], o["spring"], o["arch"]
    # Jambs: courses of brick either side, through the wall.
    if arch != "rose":
        zb, k = sill, 0
        while zb + 0.07 < spring:
            for side in (-1, 1):
                if k % 2 == 0:
                    bricks.add(W.world(s0 + side * (wid / 2 + B_ / 2), zb + 0.038, 0.015), (B_ - 0.012, t - 0.03, 0.074), yaw, rough=0.02)
                else:
                    for j in (0, 1):
                        sj = s0 + side * (wid / 2 + B_ / 4 + j * B_ / 2)
                        bricks.add(W.world(sj, zb + 0.038, 0.015), (B_ / 2 - 0.012, t - 0.03, 0.074), yaw, rough=0.02)
            zb += 0.086
            k += 1
    # The arch: voussoirs, through the wall.
    if arch == "pointed":
        arcs = [((s0 - wid / 2, spring), wid, 0.0, math.pi / 3, 1), ((s0 + wid / 2, spring), wid, math.pi - math.pi / 3, math.pi, -1)]
    elif arch == "round":
        arcs = [((s0, spring), wid / 2, 0.0, math.pi, 1)]
    else:
        arcs = [((s0, spring), wid / 2, 0.0, 2 * math.pi, 1)]
    for (cs, cz), r0, a0, a1, _ in arcs:
        rm = r0 + B_ / 2
        n = max(4, int((a1 - a0) * rm / 0.085))
        for j in range(n):
            a = a0 + (j + 0.5) * (a1 - a0) / n
            rad = (math.cos(a), math.sin(a))
            tan = (-math.sin(a), math.cos(a))
            c = W.world(cs + rm * rad[0], cz + rm * rad[1], 0.015)
            size = (B_ - 0.012, t - 0.03, (a1 - a0) / n * rm - 0.012)
            (dress if (arch == "pointed" and j == n - 1) else bricks).add(c, size, 0.0, rough=0.02, rot=W.rot(rad, tan))
    if arch != "rose" and not o.get("door"):
        dress.add(W.world(s0, sill - 0.05, 0.04), (wid + 0.34, t + 0.08, 0.1), yaw, rough=0.03)
    if o.get("door"):
        dress.add(W.world(s0, sill - 0.04, 0.0), (wid + 0.1, t, 0.08), yaw, rough=0.02)
        return
    # The glass, a third of the way in from the outer face, and its saddle bars.
    zs, ss = _outline(o, _hole_half, 40)
    if arch == "rose":
        r = wid / 2
        a = np.linspace(0, 2 * math.pi, 65)[:-1]
        ss, zs = r * 1.03 * np.cos(a), spring + r * 1.03 * np.sin(a)
        uv = np.c_[(ss + r) / (2 * r), (zs - (spring - r)) / (2 * r)]
    else:
        ss = ss * 1.04
        apex = spring + wid * 0.866 if arch == "pointed" else spring + wid / 2
        uv = np.c_[(ss + wid / 2) / wid, (zs - sill) / (apex - sill)]
    pts = W.world(s0 + ss, zs, t / 2 - 0.13)
    centre = pts.mean(0)
    P = np.vstack([centre[None], pts])
    UV = np.vstack([uv.mean(0)[None], uv])
    m = len(pts)
    faces = [[0, 1 + k, 1 + (k + 1) % m] for k in range(m)]
    glass_out.append((f"Glass_{W.w['name']}_{o['glass']}", P, faces, UV))
    if arch != "rose":
        zb = sill + 0.45
        while zb < spring:
            iron.add(np.array([W.world(s0 - wid / 2 - 0.02, zb, t / 2 - 0.1), W.world(s0 + wid / 2 + 0.02, zb, t / 2 - 0.1)]),
                     0.009, 6)
            zb += 0.48


def wall_slab(ch, w, off_lo, off_hi, name, parent, uv_tile=1.0):
    """A wall's core or plaster: its outline (gabled or not) as a prism between two offsets from its middle
    line, with each opening and its dressing cut out of it."""
    W = ChurchWall(ch, w)
    s = np.linspace(0, W.span, 3 if not w["gable"] else 33)
    top = W.top(s)
    poly = [(0.0, -0.12), (W.span, -0.12)] + [(float(a), float(b)) for a, b in zip(s[::-1], top[::-1])]
    bm = bmesh.new()
    vs_lo = [bm.verts.new(W.world(a, b, off_lo).ravel()) for a, b in poly]
    face = bm.faces.new(vs_lo)
    ext = bmesh.ops.extrude_face_region(bm, geom=[face])
    nv = np.array([*W.n, 0.0]) * (off_hi - off_lo)
    bmesh.ops.translate(bm, verts=[v for v in ext["geom"] if isinstance(v, bmesh.types.BMVert)], vec=Vector(nv))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    SCENE.collection.objects.link(ob)
    ob.parent = parent
    cutters = []
    for o in w["openings"]:
        zs, ss = _outline(o, _surround_half if name.endswith("Core") or name.endswith("Plaster") else _hole_half, 40)
        if o["arch"] == "rose":
            r = o["width"] / 2 + B_
            a = np.linspace(0, 2 * math.pi, 49)[:-1]
            ss, zs = r * np.cos(a), o["spring"] + r * np.sin(a)
        cb = bmesh.new()
        vv = [cb.verts.new(W.world(o["s"] + a, b, -ch["thick"]).ravel()) for a, b in zip(ss, zs)]
        f = cb.faces.new(vv)
        e = bmesh.ops.extrude_face_region(cb, geom=[f])
        bmesh.ops.translate(cb, verts=[v for v in e["geom"] if isinstance(v, bmesh.types.BMVert)],
                            vec=Vector(np.array([*W.n, 0.0]) * ch["thick"] * 2))
        bmesh.ops.recalc_face_normals(cb, faces=cb.faces[:])
        cm = bpy.data.meshes.new(f"{name}_cut")
        cb.to_mesh(cm)
        cb.free()
        co = bpy.data.objects.new(f"{name}_cut", cm)
        SCENE.collection.objects.link(co)
        cutters.append(co)
    for co in cutters:
        mod = ob.modifiers.new("cut", "BOOLEAN")
        mod.operation, mod.solver, mod.object = "DIFFERENCE", "EXACT", co
    bake(ob)
    for co in cutters:
        bpy.data.objects.remove(co)
    # Texture coordinates: along the wall and up it.
    me = ob.data
    loops = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", loops)
    co_ = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co_)
    p = co_.reshape(-1, 3)[loops]
    sc = (p[:, :2] - W.a) @ W.u
    uv = me.uv_layers.new(name="st")
    uv.data.foreach_set("uv", (np.c_[sc, p[:, 2]] / uv_tile).astype(np.float32).ravel())
    return ob


def church():
    ch = job.get("church")
    if not ch:
        return [], []
    parent = group("Church", FEATURES)
    G = ch["ground"]
    t = ch["thick"]
    c = np.asarray(ch["centre"])
    u = np.array([math.cos(ch["yaw"]), math.sin(ch["yaw"])])
    v = np.array([-u[1], u[0]])
    yaw = ch["yaw"]

    def P(x, d, z):
        return np.r_[c + u * x + v * d, G + z]

    stones, bricks, dress, iron, timber, wood, bronze = Stones(0.7), Stones(6.0), Stones(0.9), Tubes(0.3), Stones(1.2), Stones(1.2), Tubes(0.3)
    glass = []
    church_walls(ch, stones, bricks, dress, iron, glass)
    made = []
    for w in ch["walls"]:
        made.append(wall_slab(ch, w, -t / 2 + 0.025, t / 2 - 0.07, f"ChurchCore_{w['name']}Core", parent, 0.8))
        made.append(wall_slab(ch, w, -t / 2, -t / 2 + 0.026, f"ChurchPlaster_{w['name']}Plaster", parent, 1.6))
    L, Wd = ch["length"], ch["width"]
    slope = (ch["ridge"] - ch["eave"]) / (Wd / 2)

    def roof_z(d):
        return ch["ridge"] + 0.14 - slope * d

    # Floor: boards along the nave on joists, a few gone; the sanctuary raised at the east end.
    x0, x1 = -L / 2 + t, L / 2 - t
    d0, d1 = -Wd / 2 + t, Wd / 2 - t
    for x in np.arange(x0 + 0.2, x1, 0.45):
        timber.add(P(x, 0, ch["floor"] - 0.1), (0.07, d1 - d0, 0.15), yaw, rough=0.03)
    gone = set(rng.choice(int((d1 - d0) / 0.145), 3, replace=False))
    for k, d in enumerate(np.arange(d0 + 0.0725, d1, 0.145)):
        cut = rng.uniform(x0 + 1, x1 - 4)
        pieces = [(x0, cut), (cut, x1)] if k not in gone else [(x0, cut - rng.uniform(0.8, 2.2)), (cut, x1)]
        for a_, b_ in pieces:
            if b_ - a_ > 0.2:
                wood.add(P((a_ + b_) / 2, d, ch["floor"] - 0.012), (b_ - a_ - 0.004, 0.141, 0.024), yaw + rng.normal(0, 0.002), rough=0.02)
    wood.add(P(x1 - 1.2, 0, ch["floor"] + 0.09), (2.4, d1 - d0, 0.2), yaw, rough=0.02)
    wood.add(P(x1 - 2.45, 0, ch["floor"] + 0.045), (0.3, (d1 - d0) * 0.6, 0.09), yaw, rough=0.02)
    # Outside the door: two stone steps up to the floor.
    west = ChurchWall(ch, ch["walls"][3])
    dm = west.world(west.span / 2, 0.0, 0.0)[:2]
    out = np.asarray(west.n)
    for h_, o_ in ((0.17, 0.62), (0.34, 0.37)):
        dress.add(np.r_[dm + out * (t / 2 + o_ / 2), G + h_ / 2], (o_, 2.3, h_), yaw, rough=0.04)
    # The door: one leaf of ledged boards, left open into the nave.
    hinge = dm + west.u * -0.75 - out * (t / 2 - 0.04)
    ang = math.atan2(-west.u[1], -west.u[0]) + math.radians(-80)
    dirv = np.array([math.cos(ang), math.sin(ang)])
    timber.add(np.r_[hinge + dirv * 0.73, G + ch["floor"] + 1.15], (1.45, 0.045, 2.25), ang, rough=0.03)
    for zz in (0.35, 1.15, 1.95):
        timber.add(np.r_[hinge + dirv * 0.73 - np.array([-dirv[1], dirv[0]]) * 0.04, G + ch["floor"] + zz], (1.35, 0.035, 0.15), ang, rough=0.02)
    # Roof frame: wall plates, trusses (rafters, collar, tie beam, king post), purlins, barge boards.
    for sgn in (-1, 1):
        dp = sgn * (Wd / 2 - t / 2)
        timber.add(P(0, dp, ch["eave"] + 0.05), (L - 0.1, 0.18, 0.1), yaw, rough=0.03)
    for x in np.linspace(x0 + 0.3, x1 - 0.3, 6):
        for sgn in (-1, 1):
            beam(timber, P(x, sgn * (Wd / 2 - t / 2), ch["eave"] + 0.08), P(x, 0, ch["ridge"] - 0.02), 0.2, 0.07)
        cz = ch["eave"] + 1.9
        cd = (ch["ridge"] - cz) / slope
        beam(timber, P(x, -cd, cz), P(x, cd, cz), 0.16, 0.06)
        beam(timber, P(x, -(Wd / 2 - t / 2), ch["eave"] + 0.15), P(x, Wd / 2 - t / 2, ch["eave"] + 0.15), 0.2, 0.09)
        beam(timber, P(x, 0, ch["eave"] + 0.2), P(x, 0, ch["ridge"] - 0.05), 0.12, 0.12)
    for sgn in (-1, 1):
        for d in (0.25, 1.15, 2.05, 2.95, 3.75):
            beam(timber, P(-L / 2 - 0.3, sgn * d, roof_z(d) - 0.07), P(L / 2 + 0.3, sgn * d, roof_z(d) - 0.07), 0.07, 0.1)
        for xe in (-L / 2 - 0.27, L / 2 + 0.27):
            beam(timber, P(xe, sgn * (Wd / 2 + 0.35), roof_z(Wd / 2 + 0.35) - 0.08), P(xe, 0, roof_z(0) - 0.03), 0.22, 0.04)
    # Corrugated iron, sheet by sheet, some lifted, some gone (light comes in where they are).
    pts, faces, uvs, n = [], [], [], 0
    nx, nd = 64, 12
    step = 0.7
    count = int((L + 0.6) / step) + 1
    lost = set(map(tuple, ch.get("lost_sheets", [])))
    for sgn in (-1, 1):
        for i in range(count):
            half_gone = (sgn, i) in lost
            xa = -L / 2 - 0.3 + i * step
            xs_ = np.linspace(xa, xa + 0.76, nx)
            dmax = Wd / 2 + 0.35
            ds = np.linspace(0.06 if not half_gone else dmax * 0.55, dmax, nd)
            if half_gone and rng.random() < 0.5:
                continue
            X, D = np.meshgrid(xs_, ds)
            corr = 0.009 * np.sin(2 * math.pi * (X - xa) / 0.076)
            lift = 0.004 * (i % 2) + (0.12 * ((D - dmax * 0.7) / (dmax * 0.3)).clip(0) ** 2 * ((X - xa) / 0.76) if rng.random() < 0.08 else 0)
            Zz = roof_z(D) + corr + lift
            Q = np.stack([c[0] + u[0] * X + v[0] * sgn * D, c[1] + u[1] * X + v[1] * sgn * D, G + Zz], -1).reshape(-1, 3)
            ix = np.arange(nx * nd).reshape(nd, nx) + n
            qd = np.stack([ix[:-1, :-1], ix[:-1, 1:], ix[1:, 1:], ix[1:, :-1]], -1).reshape(-1, 4)
            if sgn < 0:
                qd = qd[:, ::-1]
            pts.append(Q)
            faces.append(qd)
            uvs.append(np.c_[X.ravel() / 1.5, D.ravel() / 1.5] + rng.uniform(0, 1, 2))
            n += nx * nd
    roof = mesh_object("ChurchRoof", np.vstack(pts), np.full(sum(len(f) for f in faces), 4), np.vstack(faces).ravel(),
                       np.vstack(uvs), parent)
    xs_ = np.linspace(-L / 2 - 0.3, L / 2 + 0.3, 80)
    ds = np.linspace(-0.22, 0.22, 9)
    X, D = np.meshgrid(xs_, ds)
    Zz = roof_z(np.abs(D)) + 0.03 + 0.03 * np.cos(math.pi * D / 0.44)
    Q = np.stack([c[0] + u[0] * X + v[0] * D, c[1] + u[1] * X + v[1] * D, G + Zz], -1).reshape(-1, 3)
    ix = np.arange(80 * 9).reshape(9, 80)
    qd = np.stack([ix[:-1, :-1], ix[:-1, 1:], ix[1:, 1:], ix[1:, :-1]], -1).reshape(-1, 4)
    ridge = mesh_object("ChurchRidge", Q, np.full(len(qd), 4), qd.ravel(), np.c_[X.ravel(), D.ravel()] / 1.5, parent)
    # The bellcote on the west gable: two piers, an arch slab, a pitched cap, a cross, a bell.
    top = ch["ridge"]
    gm = west.world(west.span / 2, 0.0, 0.0)[:2]
    for sgn in (-1, 1):
        dress.add(np.r_[gm + west.u * sgn * 0.42, G + top + 0.45], (0.24, t * 0.9, 1.5), yaw + math.pi / 2, rough=0.03)
    dress.add(np.r_[gm, G + top + 1.27], (1.12, t * 0.95, 0.16), yaw + math.pi / 2, rough=0.03)
    for sgn in (-1, 1):
        R = np.array([[math.cos(yaw + math.pi / 2), -math.sin(yaw + math.pi / 2), 0], [math.sin(yaw + math.pi / 2), math.cos(yaw + math.pi / 2), 0], [0, 0, 1]])
        a = math.radians(32) * sgn
        tilt = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
        dress.add(np.r_[gm + west.u * sgn * 0.27, G + top + 1.5], (0.66, t, 0.09), 0.0, rough=0.03, rot=R @ tilt)
    iron.add(np.array([np.r_[gm, G + top + 1.6], np.r_[gm, G + top + 2.15]]), 0.018, 6)
    iron.add(np.array([np.r_[gm - west.u * 0.16, G + top + 1.98], np.r_[gm + west.u * 0.16, G + top + 1.98]]), 0.016, 6)
    bz = G + top + 1.15
    bronze.add(np.array([[*gm, bz], [*gm, bz - 0.05], [*gm, bz - 0.2], [*gm, bz - 0.34], [*gm, bz - 0.4]]),
               np.array([0.04, 0.11, 0.13, 0.17, 0.21]), 16)
    # The churchyard: headstones south of the nave, leaning, sunk.
    heads = Stones(0.6)
    MEASURED["headstones"] = []
    for row in range(2):
        for k in range(4):
            x = -L / 2 + 2.0 + k * 2.6 + rng.normal(0, 0.3)
            d = -(Wd / 2 + 3.2 + row * 2.4) + rng.normal(0, 0.2)
            q = c + u * x + v * d
            z = ground_height(*q)
            wdt, hgt = rng.uniform(0.5, 0.75), rng.uniform(0.75, 1.15)
            lean = (rng.normal(0, 0.09), rng.normal(0, 0.05))
            heads.add(np.r_[q, z + hgt / 2 - 0.12], (wdt, 0.085, hgt), yaw + math.pi / 2 + rng.normal(0, 0.08), lean, rough=0.06)
            heads.add(np.r_[q, z + hgt - 0.12], (wdt * 0.7, 0.087, wdt * 0.35), yaw + math.pi / 2, lean, rough=0.08)
            MEASURED["headstones"].append([round(float(q[0]), 3), round(float(q[1]), 3), round(float(z), 3)])
    for name, ob in (("ChurchStones", stones), ("ChurchBricks", bricks), ("ChurchDressings", dress),
                     ("ChurchIron", iron), ("ChurchTimber", timber), ("ChurchFloor", wood), ("ChurchBell", bronze),
                     ("Headstones", heads)):
        o_ = ob.object(name, parent)
        if o_:
            made.append(o_)
    gl = group("Windows", parent)
    for name, Pp, fc, UV in glass:
        made_g = mesh_object(name, Pp, [3] * len(fc), np.array(fc).ravel(), UV, gl, smooth=False)
    made += [roof, ridge]
    log(f"church: {stones.n // len(TPL):,} stones, {bricks.n // len(TPL):,} bricks, {len(glass)} windows")
    return made, [roof, ridge] + [m for m in made if m.name in ("ChurchDressings", "Headstones")]


def church_lights(ch, parent):
    """Candles (guttered, in clusters, on the old altar step and the window ledges) and hurricane lanterns,
    each with its flame; `forestgen.build` puts a light in each flame."""
    wax, metal, chimney, flames = Tubes(0.2), Tubes(0.3), Tubes(0.3), Tubes(1.0)
    for x, y, z, h, r in ch.get("candles", []):
        top = z + h
        n = 6
        path = np.array([[x, y, z + h * k / n] for k in range(n + 1)])
        radius = r * (1 + 0.25 * np.exp(-np.arange(n + 1) / 1.2)) * (1 + 0.06 * rng.normal(0, 1, n + 1))
        wax.add(path, radius, 12)
        wax.add(np.array([[x, y, z], [x, y, z + 0.006]]), r * rng.uniform(1.8, 2.6), 14)  # wax pooled at its foot
        fl = np.array([[x, y, top + 0.004], [x, y, top + 0.012], [x, y, top + 0.024], [x, y, top + 0.036], [x, y, top + 0.045]])
        flames.add(fl, np.array([0.002, 0.0055, 0.0065, 0.004, 0.0005]), 10)
    for x, y, z, hanging in ch.get("lanterns", []):
        b = np.array([x, y, z])
        metal.add(np.array([b, b + [0, 0, 0.05]]), 0.075, 16)  # the fount
        for k in range(4):
            a = 2 * math.pi * k / 4 + 0.4
            q = b + [0.07 * math.cos(a), 0.07 * math.sin(a), 0]
            metal.add(np.array([q + [0, 0, 0.05], q + [0, 0, 0.3]]), 0.005, 6)
        prof = np.array([0.045, 0.07, 0.078, 0.07, 0.045, 0.035])
        chimney.add(np.array([b + [0, 0, 0.05 + 0.24 * k / 5] for k in range(6)]), prof, 20, caps=False)
        metal.add(np.array([b + [0, 0, 0.3], b + [0, 0, 0.34]]), np.array([0.06, 0.035]), 14)
        handle = np.array([b + [0.08 * math.cos(a), 0, 0.3 + 0.12 * math.sin(a)] for a in np.linspace(0, math.pi, 9)])
        metal.add(handle, 0.004, 6, caps=False)
        if hanging:
            metal.add(np.array([b + [0, 0, 0.42], np.r_[b[:2], hanging]]), 0.003, 5, caps=False)
        fl = np.array([b + [0, 0, 0.09 + 0.012 * k] for k in range(6)])
        flames.add(fl, np.array([0.003, 0.009, 0.011, 0.009, 0.005, 0.0008]), 10)
    out = [wax.object("Candles", parent), metal.object("LanternMetal", parent),
           chimney.object("LanternGlass", parent, smooth=True), flames.object("Flames", parent)]
    # Flames: texture v up the flame, for its colour.
    fo = out[3]
    if fo is not None:
        me = fo.data
        loops = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", loops)
        co_ = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co_)
        p = co_.reshape(-1, 3)[loops]
        uv = me.uv_layers["st"]
        frac = np.clip((p[:, 2] % 0.05) / 0.05, 0, 1)
        uv.data.foreach_set("uv", np.c_[np.zeros_like(frac), frac].astype(np.float32).ravel())
    return [o for o in out if o]


def ivy(ch, parent):
    """Ivy climbing the church: vines up from the ground, wandering and branching, steering round the
    windows, thickest low down and on the north and west; leaves in mats along them, facing out and up."""
    t = ch["thick"]
    stems, leaves, uvs, nleaf = Tubes(0.4), [], [], 0
    # Colonies on each face: (how many, how high they reach as a share of the wall), outside and in.
    cover = {("north", 1): (11, 0.8), ("west", 1): (8, 0.75), ("east", 1): (8, 0.65), ("south", 1): (9, 0.55),
             ("north", -1): (4, 0.5), ("west", -1): (3, 0.45), ("east", -1): (4, 0.6), ("south", -1): (4, 0.45)}
    winter = WINTER
    for w, face in [(w, f) for w in ch["walls"] for f in (1, -1)]:
        W = ChurchWall(ch, w)
        seeds, reach = cover[(w["name"], face)]
        door = [o for o in w["openings"] if o.get("door")]
        base = 0.0 if face > 0 else ch["floor"]
        inner = 0.3 if face < 0 else 0.05  # inside, clear of the corners (the walls' ends are in the others)
        for _ in range(seeds):
            for _try in range(20):
                s0 = rng.uniform(t + inner, W.span - t - inner) if face < 0 else rng.uniform(0.2, W.span - 0.2)
                if not any(abs(s0 - o["s"]) < o["width"] / 2 + 0.35 for o in door):
                    break
            ztop = base + (float(W.top(s0)) - base) * rng.uniform(0.35, 1.0) * reach + 0.4
            tips = [(np.array([s0, base - 0.05]), math.pi / 2 + rng.normal(0, 0.2), 0, 0.016, ztop)]
            nodes = 0
            while tips and nodes < 1400:
                p, ang, age, rad, zcap = tips.pop()
                path = [p.copy()]
                for _ in range(rng.integers(25, 70)):
                    ang += rng.normal(0, 0.28)
                    ang = 0.8 * ang + 0.2 * (math.pi / 2)
                    q = p + 0.05 * np.array([math.cos(ang), math.sin(ang)])
                    blocked = any(_hole_half(o, q[1]) > abs(q[0] - o["s"]) - 0.06 for o in w["openings"])
                    if blocked:  # round the window: along its edge
                        o = min(w["openings"], key=lambda o_: abs(o_["s"] - q[0]))
                        ang = math.pi if q[0] < o["s"] else 0.0
                        ang = 0.6 * ang + 0.4 * (math.pi / 2)
                        continue
                    lo_s, hi_s = (t + 0.06, W.span - t - 0.06) if face < 0 else (0.05, W.span - 0.05)
                    if q[1] > min(float(W.top(q[0])) - 0.08, zcap) or q[0] < lo_s or q[0] > hi_s:
                        break
                    p = q
                    path.append(p.copy())
                    nodes += 1
                    if rng.random() < 0.07 and len(tips) < 30:
                        # Each branch runs out at its own height: ragged tops, a few climbing on.
                        cap = zcap * rng.uniform(0.75, 1.05) if rng.random() < 0.85 else zcap * rng.uniform(1.1, 1.4)
                        tips.append((p.copy(), ang + rng.choice([-1, 1]) * rng.uniform(0.6, 1.2), age + 1, rad * 0.7, cap))
                if len(path) < 2:
                    continue
                path = np.array(path)
                off = face * (t / 2 + 0.03 + 0.01 * np.sin(np.arange(len(path)) * 0.7))
                wp = W.world(path[:, 0], path[:, 1], off).reshape(-1, 3)
                stems.add(wp, np.linspace(rad, max(rad * 0.4, 0.003), len(wp)), 5, caps=False)
                # Leaves: along it, two or three at each node, on short stalks out from the wall.
                for j in range(0, len(path), 1):
                    thin = 1.0 - 0.7 * np.clip((path[j, 1] - 0.6 * zcap) / max(0.4 * zcap, 0.1), 0, 1)
                    for _ in range(int(rng.integers(1, 3) * thin + rng.random())):
                        size = rng.uniform(0.05, 0.1) * (1.2 - 0.4 * path[j, 1] / max(ztop, 1))
                        q = path[j] + rng.normal(0, 0.035, 2)
                        out = rng.uniform(0.03, 0.09)
                        centre = W.world(q[0], q[1], face * (t / 2 + out)).ravel()
                        # The leaf faces out from the wall and a little up; its tip down and to a side.
                        nrm = np.array([*W.n, 0.0]) * face * 0.8 + np.array([0, 0, 0.45]) + rng.normal(0, 0.25, 3)
                        nrm /= np.linalg.norm(nrm)
                        tip = np.array([*(W.u * rng.normal(0, 0.6)), -rng.uniform(0.3, 1.0)])
                        tip -= nrm * (tip @ nrm)
                        tip /= max(np.linalg.norm(tip), 1e-6)
                        side = np.cross(nrm, tip)
                        cnr = [centre + (-side - tip) * size / 2, centre + (side - tip) * size / 2,
                               centre + (side + tip) * size / 2, centre + (-side + tip) * size / 2]
                        leaves.append(cnr)
                        k = int(rng.choice(4, p=[0.35, 0.35, 0.22, 0.08] if not winter else [0.4, 0.3, 0.05, 0.25]))
                        u0, v0 = (k % 2) * 0.5, (1 - k // 2) * 0.5
                        uvs.append([(u0, v0 + 0.5), (u0 + 0.5, v0 + 0.5), (u0 + 0.5, v0), (u0, v0)])
                        nleaf += 1
    made = [stems.object("IvyStems", parent)]
    if leaves:
        Pp = np.array(leaves).reshape(-1, 3)
        made.append(mesh_object("IvyLeaves", Pp, np.full(len(leaves), 4), np.arange(len(Pp)), np.array(uvs).reshape(-1, 2),
                                parent, smooth=False))
    log(f"ivy: {nleaf:,} leaves")
    return [m for m in made if m]


# --------------------------------------------------------------------------- the whole

exec(compile((Path(__file__).resolve().parent / "chapel.py").read_text(), "chapel.py", "exec"))
exec(compile((Path(__file__).resolve().parent / "adit.py").read_text(), "adit.py", "exec"))
exec(compile((Path(__file__).resolve().parent / "shed.py").read_text(), "shed.py", "exec"))
exec(compile((Path(__file__).resolve().parent / "hut.py").read_text(), "hut.py", "exec"))
ONLY = job.get("only")
terrain()
if ONLY in ("adit", "shed", "hut"):  # forestgen.dev: the ground and one feature alone, quick views of it
    {"adit": adit, "shed": shed, "hut": hut}[ONLY]()
    quick_views(job["quick"]["views"], job["quick"]["dir"])
    (JOB / "measured.json").write_text(json.dumps(MEASURED))
    raise SystemExit(0)
if ONLY == "chapel":
    made_ruin, made, built = [], {}, []
else:
    made_ruin = ruin()
    made = parts()
    built = trig_station() + gate() + power_line() + sample_plot()
    track_surface()
church_made, church_snowy = chapel()
if ONLY == "chapel":
    if job.get("quick"):
        quick_views(job["quick"]["views"], job["quick"]["dir"])
    raise SystemExit(0)
heaps = stockpile()
targets()
culverts = culvert()
benchmark()
adit_made = adit()  # last, and with random numbers of their own: what else is made stays as it was
shed_made = shed()
hut_made = hut()
if WINTER and hut_made:  # snow on the hut's roof, its woodpile, block and sawhorse (made last: the rest's stays)
    snow_on("SnowHut", [o for o in hut_made if o.name.split(".")[0] in ("HutRoof", "HutLogs", "HutSawn", "HutTrim")],
            0.1, 1600, 0.025, group("Snow", FEATURES) if "Snow" not in bpy.data.objects else bpy.data.objects["Snow"])
if WINTER:
    snow = group("Snow", FEATURES)
    snow_on("SnowRuin", made_ruin, 0.13, 2200, 0.02, snow)
    wood = [made[n] for n in made if made[n].parent == DEADWOOD]
    snow_on("SnowDeadwood", wood, 0.1, 1800, 0.02, snow)
    rest = [made[n] for n in made if made[n].parent != DEADWOOD and n != "FenceWire"]
    keep_clear = {"PowerWires", "TrigDisc", "PlotTags", "PlotPaint", "PlotTape", "PowerPoleTags", "CulvertBore"}
    rest += [o for o in built + culverts if o.name not in keep_clear]
    snow_on("SnowTimber", rest, 0.06, 1800, 0.015, snow)
    snow_on("SnowStockpile", heaps, 0.13, 1600, 0.025, snow)
    if church_snowy:
        snow_on("SnowChurch", church_snowy, 0.11, 900, 0.035, snow)
(JOB / "measured.json").write_text(json.dumps(MEASURED))
bpy.ops.wm.usd_export(filepath=str(OUT), selected_objects_only=False, export_materials=False, export_uvmaps=True,
                      rename_uvmaps=True, export_normals=True, root_prim_path="/Forest", merge_parent_xform=True,
                      export_lights=False, export_cameras=False, evaluation_mode="RENDER",
                      # Triangulated by Blender: a wall's face round a window is one concave polygon, which a
                      # renderer splitting faces into fans of triangles would draw over the opening.
                      triangulate_meshes=True, quad_method="BEAUTY", ngon_method="BEAUTY")
log(f"wrote {OUT}")
