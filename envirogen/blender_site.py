"""Run by Blender (envirogen.site_build via BlenderJob): model a planned site's ground and parts.

    blender -b --factory-startup --python-use-system-env -P blender_site.py -- <job dir> <geometry.usdc>

From the job (envirogen.tools.blender_side.Job):

- ground: the planned heights; each surface's relief as a Displace modifier with a Blender texture
  (clouds, Voronoi, musgrave) weighted by a vertex group painted from the surface's layer; then a
  Decimate (collapse) to the face budget, which keeps triangles where the ground is lumpy.
- sweeps: kerbs, edgings, wires: a curve through the path with the profile as its bevel object.
- dashes: road markings: one piece arrayed along the path (array + curve modifiers).
- pieces: prototypes for USD to instance: boulders and cobbles (icosphere, displaced by Voronoi and
  clouds, voxel remeshed, decimated), with moss grown on their tops by geometry nodes; posts
  (bevelled boxes). Exported to their own file (meta["pieces_out"]) under /Pieces.

Everything else goes to the geometry file under /World. No materials: the build binds its own.
"""

from __future__ import annotations

import bpy
import numpy as np

from envirogen.tools import blender_side as bs

job = bs.Job.from_argv()
meta, A = job.meta, job.arrays
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


def log(msg: str) -> None:
    bs.log(msg, "blender_site")


def texture(name: str, kind: str, size: float):
    """A Blender procedural texture: CLOUDS, VORONOI, MUSGRAVE (or DISTORTED_NOISE where Musgrave is gone)."""
    try:
        tex = bpy.data.textures.new(name, type=kind)
    except TypeError:
        tex = bpy.data.textures.new(name, type="DISTORTED_NOISE")
    if hasattr(tex, "noise_scale"):
        tex.noise_scale = size
    return tex


def displace(ob, name, kind, size, strength, *, group=None, coords_from=None, direction="NORMAL"):
    mod = ob.modifiers.new(name, "DISPLACE")
    mod.texture = texture(name, kind, size)
    mod.strength = strength
    mod.mid_level = 0.5
    mod.direction = direction
    if coords_from is not None:
        mod.texture_coords = "OBJECT"
        mod.texture_coords_object = coords_from
    else:
        mod.texture_coords = "GLOBAL"
    if group:
        mod.vertex_group = group
    return mod


def faces_of(ob) -> int:
    dg = bpy.context.evaluated_depsgraph_get()
    return len(ob.evaluated_get(dg).data.polygons)


# --------------------------------------------------------------------------- the ground


def ground():
    g = meta["ground"]
    Z = A["ground_z"]
    ny, nx = Z.shape
    lo, cell = g["lo"], g["cell"]
    X, Y = np.meshgrid(lo[0] + cell * np.arange(nx), lo[1] + cell * np.arange(ny))
    pts = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
    idx = np.arange(nx * ny).reshape(ny, nx)
    quads = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], -1).reshape(-1, 4)
    ob = bs.mesh_object("Ground", (pts, np.full(len(quads), 4), quads.ravel(), pts[:, :2]), smooth=True)
    ob.data.name = "Ground"
    for r in meta.get("relief", []):
        w = A[f"relief_{r['surface']}"].ravel()
        vg = ob.vertex_groups.new(name=r["surface"])
        levels = np.round(w * 16) / 16  # vertex_groups.add takes one weight per call: a few levels
        for v in np.unique(levels):
            if v > 0:
                vg.add(np.flatnonzero(levels == v).tolist(), float(v), "REPLACE")
        size = max(r["size"], 3 * cell)  # finer than the mesh can show is left to the normal maps
        displace(ob, f"relief_{r['surface']}", r["kind"], size, r["strength"], group=vg.name, direction="Z")
    before = len(ob.data.polygons) * 2
    if g["budget"] and before > g["budget"]:  # none: as fine as the grid
        dec = ob.modifiers.new("budget", "DECIMATE")
        dec.decimate_type = "COLLAPSE"
        dec.ratio = g["budget"] / before
        dec.use_collapse_triangulate = True
    bs.apply_modifiers(ob)
    job.measured["ground_faces"] = len(ob.data.polygons)
    log(
        f"ground: {nx} x {ny} grid, {len(meta.get('relief', []))} reliefs, {before:,} -> {len(ob.data.polygons):,} faces"
    )
    return ob


# --------------------------------------------------------------------------- swept and arrayed parts


def path_curve(name: str, pts: np.ndarray, closed: bool = False):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.twist_mode = "Z_UP"  # profiles stay upright along the path
    sp = cu.splines.new("POLY")
    sp.points.add(len(pts) - 1)
    sp.points.foreach_set("co", np.c_[pts, np.ones(len(pts))].astype(np.float32).ravel())
    sp.use_cyclic_u = closed
    ob = bpy.data.objects.new(name, cu)
    scene.collection.objects.link(ob)
    return ob


def to_mesh(ob, name: str):
    """A curve (or anything with modifiers) made a plain mesh object; the original removed."""
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    me.name = name
    new = bpy.data.objects.new(name, me)
    scene.collection.objects.link(new)
    return new


def sweeps():
    made = []
    for sw in meta["sweeps"]:
        pts = A[sw["key"]]
        prof = np.asarray(sw["profile"], float)
        pcu = bpy.data.curves.new(sw["name"] + "_profile", "CURVE")
        sp = pcu.splines.new("POLY")
        sp.points.add(len(prof) - 1)
        sp.points.foreach_set("co", np.c_[prof, np.zeros(len(prof)), np.ones(len(prof))].astype(np.float32).ravel())
        sp.use_cyclic_u = True
        profile = bpy.data.objects.new(sw["name"] + "_profile", pcu)
        scene.collection.objects.link(profile)
        closed = bool(np.allclose(pts[0], pts[-1]))
        path = path_curve(sw["name"] + "_path", pts[:-1] if closed else pts, closed)
        path.data.bevel_mode = "OBJECT"
        path.data.bevel_object = profile
        path.data.use_fill_caps = True
        made.append(to_mesh(path, sw["name"]))
        for o in (path, profile):
            bpy.data.objects.remove(o)
    log(f"sweeps: {len(made)}")
    return made


def dashes():
    made = []
    for d in meta["dashes"]:
        pts = A[d["key"]]
        L, W, H = d["size"]
        me = bpy.data.meshes.new(d["name"])
        v = np.array([[x, y, z] for z in (0, H) for y in (-W / 2, W / 2) for x in (0, L)], float)
        f = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
        me.from_pydata(v.tolist(), [], f)
        piece = bpy.data.objects.new(d["name"] + "_piece", me)
        scene.collection.objects.link(piece)
        path = path_curve(d["name"] + "_path", pts)
        arr = piece.modifiers.new("along", "ARRAY")
        arr.fit_type = "FIT_CURVE"
        arr.curve = path
        arr.use_relative_offset = False
        arr.use_constant_offset = True
        arr.constant_offset_displace = (L + d["gap"], 0, 0)
        cur = piece.modifiers.new("follow", "CURVE")
        cur.object = path
        cur.deform_axis = "POS_X"
        made.append(to_mesh(piece, d["name"]))
        for o in (piece, path):
            bpy.data.objects.remove(o)
    log(f"dashes: {len(made)}")
    return made


# --------------------------------------------------------------------------- pieces


def moss_nodes(density: float):
    """A geometry-nodes group: moss clumps (small flattened icospheres) scattered on the faces of its
    input that face up, realised, the input itself left out (the moss is its own object)."""
    ng = bpy.data.node_groups.new("Moss", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N = ng.nodes
    L = ng.links
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    normal = N.new("GeometryNodeInputNormal")
    sep = N.new("ShaderNodeSeparateXYZ")
    up = N.new("ShaderNodeMath")
    up.operation = "GREATER_THAN"
    up.inputs[1].default_value = 0.35
    dist = N.new("GeometryNodeDistributePointsOnFaces")
    dist.distribute_method = "RANDOM"
    dist.inputs["Density"].default_value = density
    clump = N.new("GeometryNodeMeshIcoSphere")
    clump.inputs["Radius"].default_value = 0.018
    clump.inputs["Subdivisions"].default_value = 1
    flat = N.new("GeometryNodeTransform")
    flat.inputs["Scale"].default_value = (1.4, 1.4, 0.55)
    rnd = N.new("FunctionNodeRandomValue")
    rnd.data_type = "FLOAT_VECTOR"
    rnd.inputs["Min"].default_value = (0.6, 0.6, 0.6)
    rnd.inputs["Max"].default_value = (1.6, 1.6, 1.3)
    inst = N.new("GeometryNodeInstanceOnPoints")
    real = N.new("GeometryNodeRealizeInstances")
    L.new(normal.outputs["Normal"], sep.inputs[0])
    L.new(sep.outputs["Z"], up.inputs[0])
    L.new(gi.outputs[0], dist.inputs["Mesh"])
    L.new(up.outputs[0], dist.inputs["Selection"])
    L.new(clump.outputs["Mesh"], flat.inputs["Geometry"])
    L.new(dist.outputs["Points"], inst.inputs["Points"])
    L.new(flat.outputs["Geometry"], inst.inputs["Instance"])
    L.new(dist.outputs["Rotation"], inst.inputs["Rotation"])
    L.new(rnd.outputs["Value"], inst.inputs["Scale"])
    L.new(inst.outputs["Instances"], real.inputs["Geometry"])
    L.new(real.outputs["Geometry"], go.inputs[0])
    return ng


def rock(name: str, seed: int, *, subdiv: int, voxel: float, faces: int, chunky: float = 0.18, smooth: int = 2):
    rng = np.random.default_rng(seed)
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=subdiv, radius=0.5)
    ob = bpy.context.active_object
    ob.name = name
    ob.data.name = name
    ob.scale = (1.0, rng.uniform(0.7, 0.95), rng.uniform(0.5, 0.75))
    bpy.ops.object.transform_apply(scale=True)
    coords = bpy.data.objects.new(name + "_coords", None)  # where this rock reads its noise from
    coords.location = tuple(rng.uniform(-50, 50, 3))
    scene.collection.objects.link(coords)
    displace(ob, "chunks", "VORONOI", 0.35, chunky, coords_from=coords)
    displace(ob, "lumps", "CLOUDS", 0.12, 0.04, coords_from=coords)
    rem = ob.modifiers.new("remesh", "REMESH")
    rem.mode = "VOXEL"
    rem.voxel_size = voxel
    sm = ob.modifiers.new("smooth", "SMOOTH")
    sm.iterations = smooth
    bs.apply_modifiers(ob)
    if len(ob.data.polygons) > faces:
        dec = ob.modifiers.new("budget", "DECIMATE")
        dec.ratio = faces / len(ob.data.polygons)
        bs.apply_modifiers(ob)
    bpy.data.objects.remove(coords)
    for p in ob.data.polygons:
        p.use_smooth = True
    uv = ob.data.uv_layers.new(name="st")  # box projected, for the rock scan
    co = np.zeros(len(ob.data.vertices) * 3)
    ob.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    loops = np.zeros(len(ob.data.loops), int)
    ob.data.loops.foreach_get("vertex_index", loops)
    nrm = np.zeros(len(ob.data.vertices) * 3)
    ob.data.vertices.foreach_get("normal", nrm)
    nrm = np.abs(nrm.reshape(-1, 3))[loops]
    p = co[loops]
    axis = nrm.argmax(1)
    u = np.where(axis == 0, p[:, 1], p[:, 0])
    v = np.where(axis == 2, p[:, 1], p[:, 2])
    uv.data.foreach_set("uv", np.c_[u, v].astype(np.float32).ravel())
    return ob


def post(name: str, height: float):
    bpy.ops.mesh.primitive_cube_add(size=1.0)
    ob = bpy.context.active_object
    ob.name = name
    ob.data.name = name
    ob.scale = (0.1, 0.1, height + 0.6)
    ob.location = (0, 0, (height + 0.6) / 2 - 0.6)  # 0.6 m in the ground
    bpy.ops.object.transform_apply(location=True, scale=True)
    bev = ob.modifiers.new("bevel", "BEVEL")
    bev.width = 0.008
    bev.segments = 2
    bs.apply_modifiers(ob)
    return ob


def pieces():
    made = []
    for pc in meta["pieces"]:
        if pc["kind"] == "post":
            ob = post(pc["name"], pc["size"])
        elif pc["name"].startswith("Cobble"):
            ob = rock(pc["name"], pc["seed"], subdiv=3, voxel=0.045, faces=600, chunky=0.3, smooth=1)  # angular
        else:
            ob = rock(pc["name"], pc["seed"], subdiv=3, voxel=0.03, faces=2500)
        made.append(ob)
        if pc.get("moss", 0) > 0 and pc["kind"] == "rock":
            moss = bpy.data.objects.new(pc["name"] + "Moss", ob.data.copy())
            moss.data.name = pc["name"] + "Moss"
            scene.collection.objects.link(moss)
            moss.parent = ob
            gn = moss.modifiers.new("moss", "NODES")
            gn.node_group = moss_nodes(1500 * pc["moss"])
            bs.apply_modifiers(moss)
            made.append(moss)
    log(f"pieces: {', '.join(o.name for o in made)}")
    return made


# --------------------------------------------------------------------------- export


def export(objs, file: str, root: str) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    opts = dict(filepath=file, selected_objects_only=True, export_materials=False, export_uvmaps=True,
                export_normals=True, root_prim_path=root, evaluation_mode="RENDER")  # fmt: skip
    props = bpy.ops.wm.usd_export.get_rna_type().properties.keys()
    for k, v in (
        ("rename_uvmaps", True),
        ("merge_parent_xform", True),
        ("export_lights", False),
        ("export_cameras", False),
    ):
        if k in props:  # newer Blenders: name the UV set st, no Xform above each mesh
            opts[k] = v
    bpy.ops.wm.usd_export(**opts)


ground_ob = ground()
built = [ground_ob, *sweeps(), *dashes()]
made = pieces()
if made:
    export(made, meta["pieces_out"], "/Pieces")
export(built, str(job.out), "/World")
(job.folder / "measured.json").write_text(__import__("json").dumps(job.measured))
log(f"wrote {job.out}")
