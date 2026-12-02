"""Generate a realistic excavated pipe trench as a USD asset, in headless Blender.

    ~/apps/blender/blender -b --factory-startup -P make_trench.py -- --out out/Trench/Trench.usd \\
        [--length 8] [--width 0.7] [--depth 1.5] [--spoil auto|left|right|none] [--seed 1]

    # or from a drawing: black strokes are trenches, blue/red strokes are pipes (see plan.py)
    ~/apps/blender/blender -b --factory-startup -P make_trench.py -- --out out/Site/Site.usd \\
        --image site.png [--scale 0.05] [--blue pvc_blue] [--red pvc_red]

Built like an excavator leaves it, not a box: a wavering outline, walls that lean and slump at the
top, bucket-shaped ends, an uneven floor, a lumpy spoil heap (sized from the dug volume plus
bulking) set back along one side, trampled mud around the lip, soil clods and stones on the
spoil, the floor, the walls and the ground. The walls show soil layers: dark topsoil, brown
subsoil and a gravel band.

Look: seven CC0 Poly Haven ground textures are blended over the shape (by depth, distance to the
trench, slope and noise) and baked into one texture set, like a photo scan.

Lidar annotation: every face belongs to one layer, and each layer is its own material (Grass,
Mud, Topsoil, Subsoil, Gravel, Spoil, Rock) with `omni:simready:nonvisual:*` tags; all of them
share the baked textures. Retag a layer by editing its material.

Asset: Z-up, metres, origin on ground level (z=0) at the middle of the trench centre line, or at the
centre of the drawing. `trench:outlinePoints/outlineCounts` on the root hold the outline at ground
level: one polygon per trench run (they overlap at junctions; take their union).
"""
from __future__ import annotations

import json
import math
import random
import re
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector, noise
from mathutils.bvhtree import BVHTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from envirogen import config  # noqa: E402
from envirogen import usd as eu  # noqa: E402
from envirogen.assets import grass as egrass  # noqa: E402
from envirogen.assets import stones as estones  # noqa: E402
from envirogen.cache import cache_key as _cache_key  # noqa: E402
from envirogen.looks import Looks, mdl_material, textures  # noqa: E402
import layout  # noqa: E402
import options  # noqa: E402
import plan  # noqa: E402
import props  # noqa: E402
from layout import fbm_np, perlin, smin, smoothstep, undulation  # noqa: E402

TEX = textures.store()                                       # the scans: envirogen's shared store
NV = "omni:simready:nonvisual"

# layer: material name, lidar base, texture set, texture tile size (m)
LAYERS = {
    "grass": ("Grass", "leaf_grass", "leafy_grass", 1.3),
    "sparse": ("SparseGrass", "leaf_grass", "sparse_grass", 1.3),
    "trample": ("Mud", "mud", "brown_mud_03", 1.3),
    "topsoil": ("Topsoil", "dirt", "forest_ground_05", 0.9),
    "subsoil": ("Subsoil", "dirt", "forest_ground_05", 1.1),
    "gravel": ("Gravel", "gravel", "gravel_ground_01", 0.8),
    "spoil": ("Spoil", "dirt", "forest_ground_05", 1.2),
    "rock": ("Rock", "stone", "dry_riverbed_rock", 0.6),
    "bedding": ("Bedding", "gravel", "gravelly_sand", 1.0),
}
ORDER = list(LAYERS)
# roughness per layer material (soils barely vary within a layer, so no roughness bake is needed)
ROUGH = {"grass": 0.95, "sparse": 0.92, "trample": 0.8, "topsoil": 0.88, "subsoil": 0.86, "gravel": 0.82,
         "spoil": 0.9, "rock": 0.7, "bedding": 0.9}
# how far each layer's own height map lifts the surface (m): subtle, or it reads as dimples
DISP_AMP = {"grass": 0.004, "sparse": 0.005, "trample": 0.004, "topsoil": 0.012, "subsoil": 0.012,
            "gravel": 0.01, "spoil": 0.012, "bedding": 0.006}
# soil layers share one brown scan, toned apart (value, saturation): subtle layers, not stripes
SOIL_TONE = {"bedding": (0.72, 0.95), "trample": (0.68, 1.3), "topsoil": (0.55, 1.15), "subsoil": (0.85, 1.15),
             "spoil": (0.7, 1.1), "gravel": (0.75, 0.9)}
_HEIGHTS = {}


def height_map(path):
    """A displacement texture as a float array in 0..1 (cached)."""
    if path not in _HEIGHTS:
        im = bpy.data.images.load(str(path), check_existing=True)
        px = np.zeros(im.size[0] * im.size[1] * im.channels, np.float32)
        im.pixels.foreach_get(px)
        _HEIGHTS[path] = px.reshape(im.size[1], im.size[0], im.channels)[::-1, :, 0].copy()   # top row first
    return _HEIGHTS[path]


PRESETS, PIPES = options.PRESETS, options.PIPES


def lump(bm, centre, r, rng, squash=0.7, detail=2, jag=0.35, tilt=0.0):
    geom = bmesh.ops.create_icosphere(bm, subdivisions=detail, radius=1.0)
    sx, sy, sz = r * rng.uniform(0.8, 1.3), r * rng.uniform(0.7, 1.1), r * squash * rng.uniform(0.7, 1.1)
    rot = rng.uniform(0, 2 * math.pi)
    sd = rng.uniform(0, 100)
    ax = rng.uniform(0, 2 * math.pi)
    from mathutils import Matrix
    T = Matrix.Rotation(tilt, 3, Vector((math.cos(ax), math.sin(ax), 0.0)))
    for v in geom["verts"]:
        d = 1 + jag * noise.noise(v.co * 1.7 + Vector((sd, sd, sd)))
        x, y, z = v.co.x * sx * d, v.co.y * sy * d, v.co.z * sz * d
        q = T @ Vector((x * math.cos(rot) - y * math.sin(rot), x * math.sin(rot) + y * math.cos(rot), z))
        v.co = q + Vector(centre)


PROP_TEX_DIR = [None]                                       # the asset's textures folder, set per build


def tube(points, r, segs=28, wall=0.08):
    """A hollow pipe along points (N,3): outer and inner skins joined at the ends, smooth shaded,
    UVs "st" around (u) and along (v, 1 per metre) for the pipe texture."""
    bm = bmesh.new()
    uvl = bm.loops.layers.uv.new("st")
    pts = np.asarray(points, float)
    tan = np.gradient(pts, axis=0)
    tan /= np.linalg.norm(tan, axis=1, keepdims=True)
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    rings = {}
    for skin, rr in (("o", r), ("i", r * (1 - wall))):
        rings[skin] = []
        for p, t in zip(pts, tan):
            up = np.array([0.0, 0.0, 1.0]) if abs(t[2]) < 0.95 else np.array([1.0, 0.0, 0.0])
            side = np.cross(t, up); side /= np.linalg.norm(side)
            nrm = np.cross(side, t)
            rings[skin].append([bm.verts.new(tuple(p + rr * (math.cos(2 * math.pi * k / segs) * side +
                                                              math.sin(2 * math.pi * k / segs) * nrm)))
                                for k in range(segs)])

    def face(q, us, vs, smooth):
        f = bm.faces.new(q)
        f.smooth = smooth
        for loop, u, v in zip(f.loops, us, vs):
            loop[uvl].uv = (u, v)
        return f

    for skin, flip in (("o", False), ("i", True)):
        R = rings[skin]
        for j, (a_, b_) in enumerate(zip(R[:-1], R[1:])):
            for k in range(segs):
                q = (a_[k], a_[(k + 1) % segs], b_[(k + 1) % segs], b_[k])
                us = (k / segs, (k + 1) / segs, (k + 1) / segs, k / segs)
                vs = (along[j], along[j], along[j + 1], along[j + 1])
                if flip:
                    q, us, vs = q[::-1], us[::-1], vs[::-1]
                face(q, us, vs, True)
    for end, flip in ((0, True), (-1, False)):
        o, i = rings["o"][end], rings["i"][end]
        for k in range(segs):
            q = (o[k], o[(k + 1) % segs], i[(k + 1) % segs], i[k])
            us = (k / segs, (k + 1) / segs, (k + 1) / segs, k / segs)
            vs = (along[end],) * 2 + (along[end] + 0.01,) * 2
            if flip:
                q, us, vs = q[::-1], us[::-1], vs[::-1]
            face(q, us, vs, False)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


FILE_CACHE = config.path("cache") / "files"


def cache_key(*parts, code=(), files=()):
    """envirogen's cache key, the noise helpers always included in the code it hashes."""
    return _cache_key(*parts, code=(*code, layout.perlin, layout.fbm_np, layout.smoothstep), files=files)


def cached_images(key, files, make):
    """Images that never change for the same key (textures for pipes, tape, props): make() writes
    files {k: (path, image name, non-colour)} and returns {k: image}. Kept in FILE_CACHE after the
    first time and copied from there, so a build only makes what it has never made before."""
    import shutil
    d = FILE_CACHE / key
    kept = {k: d / f"{k}{Path(path).suffix}" for k, (path, _, _) in files.items()}
    if not all(f.exists() for f in kept.values()):
        out = make()
        tmp = d.with_name(d.name + ".tmp")
        tmp.mkdir(parents=True, exist_ok=True)
        for k, (path, _, _) in files.items():
            shutil.copyfile(path, tmp / kept[k].name)
        shutil.rmtree(d, ignore_errors=True)
        tmp.rename(d)
        return out
    out = {}
    for k, (path, name, non_colour) in files.items():
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(kept[k], path)
        im = bpy.data.images.load(str(path))
        im.name = name
        if non_colour:
            im.colorspace_settings.name = "Non-Color"
        out[k] = im
    return out


def pipe_texture(name, kind, dirt, sand_bed=False, buried=False):
    """A pipe's colour texture (u around, v along 1 m): mottled, faint extrusion lines, the printed
    spec line along the top, soil on it (dirt 0..1; sand_bed: laid in bedding sand; buried: dug up).
    Saved beside the asset."""
    _, _, colour, _, _ = PIPES[kind]
    U, V = 256, 1024
    import zlib
    gen = np.random.default_rng(zlib.crc32(name.encode()))
    u = (np.arange(U) + 0.5) / U
    v = (np.arange(V) + 0.5) / V
    uu, vv = np.meshgrid(u, v)                                   # rows: along, columns: around
    P = np.c_[np.cos(2 * math.pi * uu.ravel()) * 0.4, np.sin(2 * math.pi * uu.ravel()) * 0.4, vv.ravel() * 6.0]
    mott = 1 + 0.05 * fbm_np(P * 3.0, 3, 5.0).reshape(V, U)
    lines = 1 + 0.015 * np.sin(2 * math.pi * u * 37 + gen.uniform(0, 6))[None, :]
    rgb = np.ones((V, U, 3)) * np.array(colour)[None, None, :] * (mott * lines)[..., None]
    # the print line along the top (u = 0.25)
    strip = HERE / "assets" / "pipe_print.png"
    if strip.exists():
        im = bpy.data.images.load(str(strip), check_existing=True)
        px = np.zeros(im.size[0] * im.size[1] * 4, np.float32); im.pixels.foreach_get(px)
        txt = px.reshape(im.size[1], im.size[0], 4)[::-1, :, 0]           # top row first
        band = 8
        rows = np.linspace(0, txt.shape[0] - 1, band).astype(int)
        cols = np.linspace(0, txt.shape[1] - 1, V).astype(int)
        glyph = txt[rows][:, cols].T[::-1, ::-1]                           # along x around; reads right way round outside
        c0 = int(0.25 * U) - band // 2
        ink = np.array((0.9, 0.9, 0.85)) if sum(colour) < 0.3 else np.array((0.02, 0.02, 0.025))
        a = glyph[..., None] * 0.85
        rgb[:, c0:c0 + band] = rgb[:, c0:c0 + band] * (1 - a) + ink * a
    # dirt as it goes on: what it lay in caked up from the underside (u = 0.75) to a ragged line, a
    # film dragged along its length on the sides, dust settled on top
    if dirt > 0:
        down = np.abs(uu - 0.75)                                 # 0 underneath .. 0.5 on top
        big = fbm_np(P * 2.0, 3, 9.0).reshape(V, U)
        drag = fbm_np(P * np.array((6.0, 6.0, 0.5)), 3, 17.0).reshape(V, U)
        crumb = fbm_np(P * 12.0, 2, 3.0).reshape(V, U)
        line = 0.06 + 0.16 * dirt + 0.05 * big + 0.012 * crumb
        cake = smoothstep(line + 0.012, line - 0.004, down)[..., None]
        soil = np.array((0.11, 0.08, 0.055)) * (0.85 + 0.15 * (big[..., None] + 1))
        if sand_bed:                                             # bedding sand pressed in, soil showing through
            mix = np.clip(0.5 + 0.8 * crumb, 0, 1)[..., None]
            cake_col = np.array((0.33, 0.27, 0.18)) * mix + soil * (1 - mix)
        else:
            cake_col = soil
        film = np.clip(dirt * (0.2 + 0.5 * np.clip(1.5 * drag + 0.4, 0, 1)), 0, 0.85) * (0.55 + 0.45 * smoothstep(0.5, 0.15, down))
        if buried:                                               # years in the ground: a skin of clay, knocked off in places
            film = np.maximum(film, 0.9 * smoothstep(-0.45, -0.15, big + 0.5 * drag))
        film = film[..., None]
        dust = (smoothstep(0.25, 0.5, down) * dirt * (0.25 + 0.075 * (big + 1)))[..., None]
        rgb = rgb * (1 - film) + soil * film
        rgb = rgb * (1 - dust) + np.array((0.30, 0.25, 0.19)) * dust
        rgb = rgb * (1 - cake) + cake_col * cake
    srgb = np.concatenate([np.clip(rgb, 0, 1) ** (1 / 2.2), np.ones((V, U, 1))], 2)
    img = bpy.data.images.new(f"{name}_tex", U, V)
    img.pixels.foreach_set(srgb.astype(np.float32).ravel())
    out = (PROP_TEX_DIR[0] or HERE / "out") / f"pipe_{name}.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    img.filepath_raw = str(out); img.file_format = "JPEG"
    img.save()
    return img


def pipe_material(name, kind):
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    _, _, colour, rough, metal = PIPES[kind]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*colour, 1.0)
    tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
    # stock on bearers: barely; laid: in its bedding; existing services: years in the ground
    dirt = next(v for k, v in (("Laid", 0.75), ("Crossing", 1.0), ("Fitting", 0.4), ("", 0.25)) if name.startswith(k))
    sand_bed, buried = name.startswith("Laid"), name.startswith("Crossing")
    path = (PROP_TEX_DIR[0] or HERE / "out") / f"pipe_{name}.jpg"
    key = cache_key("pipe", name, kind, dirt, sand_bed, buried, PIPES[kind], code=(pipe_texture,),
                    files=(HERE / "assets" / "pipe_print.png",))
    tex.image = cached_images(key, {"diff": (path, f"{name}_tex", False)},
                              lambda: {"diff": pipe_texture(name, kind, dirt, sand_bed, buried)})["diff"]
    mat.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = min(0.95, rough + 0.35 * dirt)
    bsdf.inputs["Metallic"].default_value = metal
    return mat


def tape_material(name):
    """Caution tape (BarrierTape0..2: how long it has been up): yellow with the black print of
    assets/caution_tape.png (u along 0.3 m, v across), sun-faded, the ink greying, dust and mud
    smudged on the older ones. Saved beside the asset."""
    colour, rough, metal, _, _ = props.PROP_MATS[name]
    ink_mask = HERE / "assets" / "caution_tape.png"
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*colour, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    if not ink_mask.exists():
        return mat
    out = (PROP_TEX_DIR[0] or HERE / "out") / f"tape_{name}.jpg"
    key = cache_key("tape", name, colour, code=(tape_texture,), files=(ink_mask,))
    img = cached_images(key, {"diff": (out, f"{name}_tex", False)}, lambda: {"diff": tape_texture(name, colour, out)})["diff"]
    tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
    tex.image = img
    mat.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def tape_texture(name, colour, out):
    """tape_material's colour texture, written to out."""
    d = int(name[-1])
    im = bpy.data.images.load(str(HERE / "assets" / "caution_tape.png"), check_existing=True)
    W, H = im.size
    px = np.zeros(W * H * 4, np.float32); im.pixels.foreach_get(px)
    ink = px.reshape(H, W, 4)[..., 0]                                  # rows bottom-up, as Blender keeps them
    u = (np.arange(W) + 0.5) / W
    v = (np.arange(H) + 0.5) / H
    uu, vv = np.meshgrid(u, v)
    # noise that tiles along u (the print repeats), so seams do not show
    P = np.c_[np.cos(2 * math.pi * uu.ravel()) * 0.6, np.sin(2 * math.pi * uu.ravel()) * 0.6, vv.ravel() * 0.25]
    blotch = fbm_np(P * 3.0, 3, 11.0 + d).reshape(H, W)
    grain = fbm_np(P * 25.0, 2, 5.0 + d).reshape(H, W)
    rgb = np.ones((H, W, 3)) * np.array(colour)[None, None, :] * (1 + 0.04 * grain + 0.05 * d * blotch)[..., None]
    ink_col = np.array((0.012, 0.012, 0.012)) + 0.06 * d                # black print greys as it weathers
    a = (ink * (1 - 0.12 * d * np.clip(0.5 + grain, 0, 1)))[..., None]   # and wears off in specks
    rgb = rgb * (1 - a) + ink_col * a
    if d:                                                              # dust, and mud splashed up one edge
        dust = np.clip(0.12 * d * (0.6 + blotch), 0, 0.4)[..., None]
        mud = (smoothstep(0.25 + 0.1 * blotch, 0.0, vv) * 0.35 * d * np.clip(0.4 + blotch + 0.5 * grain, 0, 1))[..., None]
        rgb = rgb * (1 - dust) + np.array((0.35, 0.30, 0.22)) * dust
        rgb = rgb * (1 - mud) + np.array((0.16, 0.12, 0.08)) * mud
    srgb = np.concatenate([np.clip(rgb, 0, 1) ** (1 / 2.2), np.ones((H, W, 1))], 2)
    img = bpy.data.images.new(f"{name}_tex", W, H)
    img.pixels.foreach_set(srgb.astype(np.float32).ravel())
    out.parent.mkdir(parents=True, exist_ok=True)
    img.filepath_raw = str(out); img.file_format = "JPEG"
    img.save()
    return img


# caution tape is a thin plastic film: share of the light on it that passes through, and the tint of
# that light (through the plastic it comes out a deeper yellow than the lit side)
TAPE_TRANSLUCENCY, TAPE_GLOW_TINT = 0.5, (1.0, 0.7, 0.05)


def translucent_tape(st, mat, out):
    """Caution tape that glows with the light behind it: assets/CautionTape.mdl (a thin-walled film,
    its print from the tape's own texture) for the material's MDL surface; the preview surface stays
    for other renderers."""
    import shutil
    from pxr import Gf, Sdf, UsdShade
    shutil.copyfile(HERE / "assets" / "CautionTape.mdl", out.parent / "CautionTape.mdl")
    tex = next((c for c in mat.GetChildren() if UsdShade.Shader(c).GetIdAttr().Get() == "UsdUVTexture"), None)
    if tex is None:
        return
    sh = UsdShade.Shader.Define(st, mat.GetPath().AppendChild("Film"))
    sh.SetSourceAsset(Sdf.AssetPath("./CautionTape.mdl"), "mdl")
    sh.SetSourceAssetSubIdentifier("CautionTape", "mdl")
    made = sh.CreateInput("print_texture", Sdf.ValueTypeNames.Asset)
    made.Set(Sdf.AssetPath("./" + tex.GetAttribute("inputs:file").Get().path.lstrip("./")))
    made.GetAttr().SetColorSpace("sRGB")
    sh.CreateInput("translucency", Sdf.ValueTypeNames.Float).Set(TAPE_TRANSLUCENCY)
    sh.CreateInput("glow_tint", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*TAPE_GLOW_TINT))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(props.PROP_MATS[mat.GetName()][1])
    UsdShade.Material(mat).CreateSurfaceOutput("mdl").ConnectToSource(sh.CreateOutput("out", Sdf.ValueTypeNames.Token))


def pipe_material_named(name):
    """A pipe material from its name (PipePvcBlue, CrossingHdpeBlack, ...)."""
    for kind in PIPES:
        camel = "".join(w.capitalize() for w in kind.split("_"))
        if name.endswith(camel):
            return pipe_material(name, kind)
    raise KeyError(name)




def spray_paint(px, colour, blobs, marks, seed=0):
    """Aerosol paint on a texture (rows bottom-up, sRGB 0..1): soft blobs with overspray and runs
    dripping down, and quick stroke marks (lines, an X, an arrow)."""
    gen = np.random.default_rng(seed)
    H, W = px.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    col = np.array(colour) ** (1 / 2.2)
    paint = np.zeros((H, W))
    for _ in range(blobs):
        cx, cy = gen.uniform(0, W), gen.uniform(0.15 * H, H)
        rx, ry = gen.uniform(0.04, 0.12) * W, gen.uniform(0.03, 0.09) * H
        d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
        paint = np.maximum(paint, smoothstep(1.15, 0.7, d) * gen.uniform(0.8, 1.0))
        paint = np.maximum(paint, (gen.random((H, W)) < 0.18 * np.exp(-(d - 1.0) ** 2 * 3)) * 0.85)   # overspray
        for _ in range(gen.integers(1, 4)):                          # runs
            x0 = cx + gen.uniform(-0.7, 0.7) * rx
            L = gen.uniform(0.05, 0.2) * H
            w = gen.uniform(1.5, 3.0)
            run = smoothstep(w, w * 0.4, np.abs(xx - x0)) * (yy < cy - 0.5 * ry) * (yy > cy - 0.5 * ry - L)
            paint = np.maximum(paint, run * smoothstep(cy - 0.5 * ry - L, cy - 0.5 * ry - 0.6 * L, yy))
    for _ in range(marks):
        p0 = np.array([gen.uniform(0.1, 0.9) * W, gen.uniform(0.1, 0.9) * H])
        ang = gen.uniform(0, math.pi)
        L = gen.uniform(0.25, 0.5) * W
        segs = [(p0, p0 + L * np.array([math.cos(ang), math.sin(ang)]))]
        tip = segs[0][1]
        for da in (2.6, -2.6):                                      # an arrow head
            segs.append((tip, tip + 0.18 * L * np.array([math.cos(ang + da), math.sin(ang + da)])))
        for a0, a1 in segs:
            dv = a1 - a0
            t = np.clip(((xx - a0[0]) * dv[0] + (yy - a0[1]) * dv[1]) / max(dv @ dv, 1e-9), 0, 1)
            d = np.hypot(xx - a0[0] - t * dv[0], yy - a0[1] - t * dv[1])
            w = 0.012 * W
            paint = np.maximum(paint, smoothstep(w * 1.6, w * 0.6, d) * (0.75 + 0.25 * gen.random((H, W))))
    a = np.clip(paint, 0, 1)[..., None] * 0.95
    out = px.copy()
    out[..., :3] = px[..., :3] * (1 - a) + col * a
    return out


def prop_material(name):
    """A prop's material: plain colour, or (props.PROP_TEX) a scan texture copied next to the asset,
    its brightness baked into the copy so the exported preview surface reads it directly."""
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    if name.startswith("BarrierTape"):
        return tape_material(name)
    if name in props.SURFACES:
        return surface_material(name)
    base = name
    colour, rough, metal, _, _ = props.PROP_MATS[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*colour, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    if base in props.PROP_TEX and PROP_TEX_DIR[0] is not None:
        tex_id, _, bright = props.PROP_TEX[base]
        out_dir = PROP_TEX_DIR[0]
        for kind in ("diff", "nor_gl", "rough"):
            src = TEX / tex_id / f"{tex_id}_{kind}.jpg"
            if not src.exists():
                continue
            spray = props.PROP_SPRAY.get(base)
            dst = out_dir / (f"prop_{name}_{kind}.jpg" if kind == "diff" else f"prop_{tex_id}_{kind}.jpg")
            if kind == "diff":                                 # brightness and spray paint baked into the copy
                key = cache_key("prop diff", name, bright, spray, code=(prop_diff, spray_paint), files=(src,))
                im = cached_images(key, {"diff": (dst, f"{name}_diff", False)},
                                   lambda: {"diff": prop_diff(name, src, dst, bright, spray, len(base))})["diff"]
            else:
                import shutil
                shutil.copyfile(src, dst)
                im = bpy.data.images.load(str(dst), check_existing=True)
            link_texture(nt, bsdf, kind, im)
    return mat


def prop_diff(name, src, dst, bright, spray, seed):
    """A prop scan's colour, brightened by bright and spray-painted (props.PROP_SPRAY), written to dst."""
    im = bpy.data.images.load(str(src), check_existing=True)
    W, H = im.size
    px = np.zeros(W * H * 4, np.float32); im.pixels.foreach_get(px)
    px = px.reshape(H, W, 4); px[..., :3] *= bright
    if spray:
        px = spray_paint(px, *spray, seed=seed)
    im = bpy.data.images.new(f"{name}_diff", W, H)
    im.pixels.foreach_set(px.ravel())
    im.filepath_raw = str(dst); im.file_format = "JPEG"
    im.save()
    return im


def link_texture(nt, bsdf, kind, im):
    """Wire an image into a Principled BSDF as its colour ("diff"), roughness or GL normal map."""
    node = nt.nodes.new("ShaderNodeTexImage"); node.image = im
    if kind == "diff":
        nt.links.new(node.outputs["Color"], bsdf.inputs["Base Color"])
    elif kind == "rough":
        im.colorspace_settings.name = "Non-Color"
        nt.links.new(node.outputs["Color"], bsdf.inputs["Roughness"])
    else:
        im.colorspace_settings.name = "Non-Color"
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(node.outputs["Color"], nm.inputs["Color"]); nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])


SURF_PX = 400                # texels per metre on the worn deck and plate textures (2.5 mm)
GRIT_PER_M2 = 250            # gravel crumbs walked and driven onto a deck or plate, at the muddy ends
MUD_DRY, MUD_WET = 1.05, 0.5                                  # the mud scan's brightness dried on, and fresh
DECK_PAINT = (1.0, 0.35, 0.0)                                 # the arrow sprayed across the walkway


def worn_surface(name, spec):
    """Textures laid once over a walkway deck or road plate (props.SURFACES): the scan at its real
    scale, then what boots and tracks bring on from the ground - mud thick at the ends and thinning
    inwards, boot prints fading as the mud wears off the soles, grit, on a plate a dusty edge and
    the excavator's track bands; on a deck a sprayed arrow under it all. Writes and returns the
    images {"diff", "nor_gl", "rough"}."""
    kind, (sx, sy) = spec["kind"], spec["size"]
    gen = np.random.default_rng(spec["seed"])
    tex_id, tile, bright = props.PROP_TEX[spec["base"]]
    W, H = max(16, round(sx * SURF_PX)), max(16, round(sy * SURF_PX))
    px_m = 1.0 / SURF_PX
    X, Y = np.meshgrid((np.arange(W) + 0.5) * px_m, (np.arange(H) + 0.5) * px_m)   # rows bottom-up, as v
    off = gen.uniform(0, 1, 2)

    def scan(tex, size, k):
        px = scan_px(tex, size, k)
        if px is None:
            return None
        hh, ww = px.shape[:2]
        xi = ((X[0] / size + off[0]) * ww).astype(int) % ww
        yi = ((Y[:, 0] / size + off[1]) * hh).astype(int) % hh
        return px[yi][:, xi]

    def tilt(nor):
        return (nor[..., 0] * 2 - 1, nor[..., 1] * 2 - 1) if nor is not None else (np.zeros((H, W)),) * 2

    col = scan(tex_id, tile, "diff")[..., :3] * bright
    tx, ty = tilt(scan(tex_id, tile, "nor_gl"))
    rgh = scan(tex_id, tile, "rough")
    rough = rgh[..., 0] if rgh is not None else np.full((H, W), props.PROP_MATS[spec["base"]][1])
    _, _, mud_id, mud_tile = LAYERS["trample"]                # the mud is the trampled ground's own scan
    mud_col = scan(mud_id, mud_tile, "diff")[..., :3]
    mx, my = tilt(scan(mud_id, mud_tile, "nor_gl"))
    P = np.c_[X.ravel(), Y.ravel(), np.full(X.size, 0.37 * (spec["seed"] % 101))]
    noise = lambda f, octaves, s: fbm_np(P * np.array((f, f, 1.0)), octaves, s).reshape(H, W)
    big, fine, crumb = noise(3.0, 3, 1.0), noise(18.0, 2, 5.0), noise(70.0, 2, 8.0)
    ends = np.minimum(Y, sy - Y)                              # stepped (or driven) onto from the ground here
    srgb = lambda c: np.array(c) ** (1 / 2.2)

    def segment(a0, a1):
        dv = a1 - a0
        t = np.clip(((X - a0[0]) * dv[0] + (Y - a0[1]) * dv[1]) / max(dv @ dv, 1e-9), 0, 1)
        return np.hypot(X - a0[0] - t * dv[0], Y - a0[1] - t * dv[1])

    band = np.zeros((H, W))
    if kind == "deck":
        dirn = gen.choice((-1, 1))
        x0 = sx / 2 + gen.uniform(-0.05, 0.05)
        tail, tip = np.array([x0, sy / 2 - dirn * 0.22 * sy]), np.array([x0 + gen.uniform(-0.04, 0.04), sy / 2 + dirn * 0.22 * sy])
        d = segment(tail, tip)
        back = (tail - tip) / np.linalg.norm(tail - tip)
        for s in (-1, 1):
            c, sn = math.cos(0.5 * s), math.sin(0.5 * s)
            d = np.minimum(d, segment(tip, tip + 0.16 * np.array([c * back[0] - sn * back[1], sn * back[0] + c * back[1]])))
        half = 0.03 * (1 + 0.15 * fine)
        paint = np.maximum(smoothstep(half * 1.5, half * 0.7, d) * (0.8 + 0.2 * gen.random((H, W))),
                           (gen.random((H, W)) < 0.2 * np.exp(-((d - half) / 0.02) ** 2)) * 0.8)   # overspray
        col = col * (1 - 0.92 * paint[..., None]) + srgb(DECK_PAINT) * 0.92 * paint[..., None]
        cover = 0.9 * np.exp(-ends / 0.4) + 0.3 * np.exp(-((X - sx / 2 - 0.06 * big) / 0.22) ** 2)
        walkers, spread = gen.integers(5, 10), 0.08
    else:
        edge = np.minimum(np.minimum(X, sx - X), ends)
        w = min(0.5, 0.3 * sx)
        for c in sx / 2 + np.array((-1, 1)) * gen.uniform(0.25, 0.32) * sx:   # the tracks driven across
            band = np.maximum(band, np.exp(-((X - c + 0.04 * big) / (w / 2)) ** 8))
        grousers = smoothstep(0.75, 0.95, np.sin(Y * 2 * math.pi / 0.21 + 0.4 * big))   # a bar of mud per grouser
        cover = 0.75 * np.exp(-ends / 0.5) + 0.35 * np.exp(-edge / 0.04) + band * (0.3 + 0.3 * grousers)
        walkers, spread = gen.integers(2, 5), 0.25 * sx
    mud = smoothstep(0.55, 0.65, cover + 0.3 * big + 0.15 * fine + 0.1 * crumb)   # crumbly-edged cake
    film = np.clip(0.6 * cover + 0.25 * big, 0, 0.7) * (0.7 + 0.3 * crumb)        # smears and dust between

    prints, wet = np.zeros((H, W)), np.zeros((H, W))
    for _ in range(walkers):
        dirn, foot = gen.choice((-1, 1)), gen.choice((-1, 1))
        x0, stride, load, is_wet = sx / 2 + gen.normal(0, spread), gen.uniform(0.66, 0.82), gen.uniform(0.6, 1.0), gen.random() < 0.3
        for s in np.arange(gen.uniform(0, stride / 2), sy, stride / 2):
            amount = load * math.exp(-s / 1.2)                 # the soles wear clean walking on
            xy = np.array([x0 + foot * gen.uniform(0.07, 0.11) + gen.normal(0, 0.015), s if dirn > 0 else sy - s])
            yaw = dirn * math.pi / 2 + gen.normal(0, 0.15) - foot * dirn * 0.1
            foot = -foot
            i0, i1 = max(int((xy[0] - 0.2) / px_m), 0), min(int((xy[0] + 0.2) / px_m) + 1, W)
            j0, j1 = max(int((xy[1] - 0.2) / px_m), 0), min(int((xy[1] + 0.2) / px_m) + 1, H)
            if amount < 0.08 or i1 <= i0 or j1 <= j0:
                continue
            dx, dy = X[j0:j1, i0:i1] - xy[0], Y[j0:j1, i0:i1] - xy[1]
            ca, sa = math.cos(yaw), math.sin(yaw)
            al = props.boot_print(dx * ca + dy * sa, -dx * sa + dy * ca, foot, px_m) * amount
            tgt = wet if is_wet else prints
            tgt[j0:j1, i0:i1] = np.maximum(tgt[j0:j1, i0:i1], al)

    grit = np.zeros((H, W)); grit_col = np.zeros((H, W, 3))
    carry = np.exp(-ends / 0.5)
    for _ in range(int(GRIT_PER_M2 * sx * sy)):
        p = np.array([gen.uniform(0, sx), gen.uniform(0, sy)])
        if gen.random() > 0.15 + 0.85 * carry[min(int(p[1] / px_m), H - 1), min(int(p[0] / px_m), W - 1)]:
            continue
        r = gen.uniform(0.0015, 0.005)
        i0, i1 = max(int((p[0] - r) / px_m) - 1, 0), min(int((p[0] + r) / px_m) + 2, W)
        j0, j1 = max(int((p[1] - r) / px_m) - 1, 0), min(int((p[1] + r) / px_m) + 2, H)
        dome = np.clip(1 - np.hypot(X[j0:j1, i0:i1] - p[0], Y[j0:j1, i0:i1] - p[1]) / r, 0, 1)
        grit[j0:j1, i0:i1] = np.maximum(grit[j0:j1, i0:i1], dome)
        grit_col[j0:j1, i0:i1] = np.where(dome[..., None] > 0, gen.uniform(0.12, 0.32) * np.array((1.0, 0.93, 0.82)), grit_col[j0:j1, i0:i1])

    mix = lambda base, c, a: base * (1 - a[..., None]) + c * a[..., None]
    dry = mud_col * (MUD_DRY + 0.1 * crumb[..., None])         # dried mud: the scan, paled a little
    col = mix(col, dry, 0.35 * film)
    col = mix(col, dry, mud)
    col = mix(col, dry * 0.9, np.clip(prints, 0, 1))
    col = mix(col, mud_col * MUD_WET, np.clip(wet, 0, 1))
    col = mix(col, srgb(grit_col) if grit.any() else col, (grit > 0.05) * 1.0)
    caked = np.clip(np.maximum.reduce([mud, prints, wet]), 0, 1)
    h = 0.0015 * mud * (0.7 + 0.3 * fine) + 0.001 * (prints + wet) + 0.004 * grit   # m
    gy, gx = np.gradient(h, px_m)
    nrm = np.stack([tx * (1 - caked) + mx * caked - gx, ty * (1 - caked) + my * caked - gy, np.ones((H, W))], -1)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    rough = rough * (1 - 0.3 * band * (1 - caked))           # steel polished where the tracks run
    rough = rough + (0.95 - rough) * np.maximum(mud, prints) + (0.5 - rough) * np.clip(wet, 0, 1) * (1 - mud)

    out = {}
    for k, img, fmt in (("diff", col, "JPEG"), ("nor_gl", nrm * 0.5 + 0.5, "PNG"), ("rough", np.repeat(rough[..., None], 3, -1), "JPEG")):
        im = bpy.data.images.new(f"{name}_{k}", W, H)
        if k != "diff":
            im.colorspace_settings.name = "Non-Color"
        im.pixels.foreach_set(np.concatenate([np.clip(img, 0, 1), np.ones((H, W, 1))], -1).astype(np.float32).ravel())
        im.filepath_raw = str(PROP_TEX_DIR[0] / f"prop_{name}_{k}.{'png' if fmt == 'PNG' else 'jpg'}")
        im.file_format = fmt
        im.save()
        out[k] = im
    return out


def surface_material(name):
    """A walkway deck's or road plate's material, on its own worn_surface textures."""
    spec = props.SURFACES[name]
    colour, rough, metal, _, _ = props.PROP_MATS[spec["base"]]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Metallic"].default_value = metal
    for kind, im in worn_surface_cached(name, spec).items():
        link_texture(nt, bsdf, kind, im)
    return mat


_SCANS = {}


def scan_px(tex, size, k):
    """A scan's pixels (rows bottom-up, RGBA), averaged down to about SURF_PX texels per metre at its
    tile size; None if the scan has no such map. Kept for the build: every plate and deck reads them."""
    key = (tex, size, k)
    if key not in _SCANS:
        src = TEX / tex / f"{tex}_{k}.jpg"
        px = None
        if src.exists():
            im = bpy.data.images.load(str(src), check_existing=True)
            w, h = im.size
            px = np.zeros(w * h * 4, np.float32); im.pixels.foreach_get(px); px = px.reshape(h, w, 4)
            f = max(1, w // round(size * SURF_PX))            # down to about the output's texel size
            px = px[:h // f * f, :w // f * f].reshape(h // f, f, w // f, f, 4).mean((1, 3))
        _SCANS[key] = px
    return _SCANS[key]


SURF_FILES = (("diff", "jpg"), ("nor_gl", "png"), ("rough", "jpg"))


def worn_surface_cached(name, spec):
    """worn_surface's images, made once for each size, seed and look (about a second each)."""
    tex_id, mud_id = props.PROP_TEX[spec["base"]][0], LAYERS["trample"][2]
    key = cache_key("worn", spec, SURF_PX, GRIT_PER_M2, MUD_DRY, MUD_WET, DECK_PAINT, props.BOOT_LUG, LAYERS["trample"],
                    props.PROP_TEX[spec["base"]], props.PROP_MATS[spec["base"]],
                    code=(worn_surface, scan_px, props.boot_print),
                    files=sorted(q for t in (tex_id, mud_id) for q in (TEX / t).glob("*.jpg")))
    files = {k: (PROP_TEX_DIR[0] / f"prop_{name}_{k}.{ext}", f"{name}_{k}", k != "diff") for k, ext in SURF_FILES}
    return cached_images(key, files, lambda: worn_surface(name, spec))


# yard pile surface: lump amplitude (m), noise frequency round the pile and down it (1/m): rills
# down the sand, gravel lumpy all over, topsoil in big clods
PILE_ROUGH = {"bedding": (0.035, (4.0, 0.5)), "gravel": (0.04, (3.0, 3.0)), "topsoil": (0.07, (1.8, 1.8))}
# bake texels per metre, relative: walls and piles are seen close and steep, far lawn is under grass
UV_DENSITY = {"wall": 2.0, "pile": 1.5, "far": 0.7}
UV_FAR = 6.0                 # m past the lip where the ground counts as far
UV_MARGIN = 0.001            # island gap, a fraction of the atlas (4 px at 4096)


def weight_uv_islands(me, density):
    """Scale each UV island of layer "st" about its centre by its faces' mean (area-weighted)
    density, so a pack after gives those islands that many times the texels per metre."""
    uv = me.uv_layers["st"]
    L, F = len(me.loops), len(me.polygons)
    co = np.zeros(L * 2); uv.data.foreach_get("uv", co); co = co.reshape(-1, 2)
    cnt = np.zeros(F, np.int32); me.polygons.foreach_get("loop_total", cnt)
    start = np.zeros(F, np.int32); me.polygons.foreach_get("loop_start", start)
    area = np.zeros(F); me.polygons.foreach_get("area", area)
    edge = np.zeros(L, np.int32); me.loops.foreach_get("edge_index", edge)
    face = np.repeat(np.arange(F), cnt)
    nxt = np.arange(L) + 1
    nxt[start + cnt - 1] = start
    order = np.argsort(edge, kind="stable")
    same = np.nonzero(edge[order[1:]] == edge[order[:-1]])[0]
    i, j = order[same], order[same + 1]                     # the two loops along one edge
    tol = 1e-7
    joined = (np.abs(co[i] - co[nxt[j]]).max(1) < tol) & (np.abs(co[nxt[i]] - co[j]).max(1) < tol)
    fi, fj = face[i[joined]], face[j[joined]]
    lab = np.arange(F)
    while True:                                             # connected faces: hook roots, then jump to them
        a_, b_ = lab[fi], lab[fj]
        if np.array_equal(a_, b_):
            break
        np.minimum.at(lab, np.maximum(a_, b_), np.minimum(a_, b_))
        while True:
            nxt_lab = lab[lab]
            if np.array_equal(nxt_lab, lab):
                break
            lab = nxt_lab
    _, isl = np.unique(lab, return_inverse=True)
    n = isl.max() + 1
    w = np.bincount(isl, area * density, n) / np.maximum(np.bincount(isl, area, n), 1e-12)
    li = isl[face]
    ctr = np.c_[np.bincount(li, co[:, 0], n), np.bincount(li, co[:, 1], n)] / np.bincount(li, None, n)[:, None]
    co = ctr[li] + (co - ctr[li]) * w[li, None]
    uv.data.foreach_set("uv", co.ravel())


def runs(mask):
    """Index arrays of the contiguous True stretches of a boolean array."""
    idx = np.nonzero(mask)[0]
    return np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1) if len(idx) else []


PIPE_GAP = 0.05              # m kept between pipes that pass over or under each other
TEE_END = 0.8                # a pipe ending this close (m) to where it meets one of its own kind tees into it
HUMP = 0.9                   # m either side over which a laid pipe rises to pass over another


def pipe_contact(P, Q, need):
    """Plan (x, y) distances from each point of path P to path Q, and the nearest Q index of each;
    None when no point is within `need` m."""
    if ((P[:, :2].min(0) > Q[:, :2].max(0) + need) | (Q[:, :2].min(0) > P[:, :2].max(0) + need)).any():
        return None
    D = np.linalg.norm(P[:, None, :2] - Q[None, :, :2], axis=2)
    j = D.argmin(1)
    d = D[np.arange(len(P)), j]
    return (d, j) if d.min() < need else None


def arclen(P):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))]


def bump(s, s0, half):
    """1 at s0 easing to 0 at s0 +- half."""
    w = np.clip(1 - np.abs(s - s0) / half, 0, 1)
    return w * w * (3 - 2 * w)


def meet(J, O):
    """Two pipes whose paths meet (laid, or branches of one existing service). Of one kind: a tee where one ends at the other (it is cut to
    meet the other's centre line), else a cross; both at one height there, with fitting collars.
    Of two kinds: J rises over O on a gentle hump."""
    rJ, rO = J["r"], O["r"]
    hit = pipe_contact(J["path"], O["path"], rJ + rO + 0.02)
    if hit is None:
        return
    d, js = hit
    i = int(d.argmin())
    j = int(js[i])
    if J["kind"] != O["kind"]:
        for X, k, Y, l in ((J, i, O, j), (O, j, J, i)):          # one ends here: it stops short, clear
            sX = arclen(X["path"])
            clear = Y["r"] + X["r"] + PIPE_GAP + 0.1
            if sX[k] < TEE_END:
                X["path"] = X["path"][np.searchsorted(sX, sX[k] + clear):]
            elif sX[-1] - sX[k] < TEE_END:
                X["path"] = X["path"][:np.searchsorted(sX, sX[k] - clear)]
            else:
                continue
            X["joins"].append(("short", Y["path"][l].copy()))
            return
        sJ = arclen(J["path"])
        need = O["path"][j, 2] + rO + rJ + PIPE_GAP - J["path"][i, 2]
        if need > 0:
            J["path"][:, 2] += need * bump(sJ, sJ[i], HUMP)
            J["joins"].append(("over", J["path"][i].copy()))
        return
    for br, mn, bi, mj in ((J, O, i, j), (O, J, j, i)):          # which one, if either, ends here
        s = arclen(br["path"])
        start, end = s[bi] < TEE_END, s[-1] - s[bi] < TEE_END
        if not (start or end):
            continue
        if start and end:                                         # short both ways: it goes on from the
            start = s[-1] - s[bi] >= s[bi]                        # junction the longer way, not to nothing
        hub = mn["path"][mj].copy()
        P = br["path"][bi:] if start else br["path"][:bi + 1][::-1]   # from the junction outwards
        P = np.vstack([hub, P[1:]])
        sP = arclen(P)
        P[:, 2] = P[:, 2] + (hub[2] - P[:, 2]) * bump(sP, 0.0, 0.6)  # down to the main's height
        br["path"] = P if start else P[::-1]
        out = P[min(3, len(P) - 1)] - P[0]
        out /= np.linalg.norm(out) + 1e-9
        tm = mn["path"][min(mj + 1, len(mn["path"]) - 1)] - mn["path"][max(mj - 1, 0)]
        tm /= np.linalg.norm(tm) + 1e-9
        mn["fittings"].append((hub, tm, mn["r"] * 1.16, 3.0 * mn["r"]))                       # the tee's body
        br["fittings"].append((hub + out * (mn["r"] + 0.7 * br["r"]), out, br["r"] * 1.16, 1.6 * br["r"]))  # its branch
        mn["joins"].append(("tee", hub))
        return
    sJ = arclen(J["path"])                                          # a cross: J brought to O's height
    J["path"][:, 2] += (O["path"][j, 2] - J["path"][i, 2]) * bump(sJ, sJ[i], 0.8)
    for P, k, r in ((J["path"], i, rJ), (O["path"], j, rO)):
        t = P[min(k + 1, len(P) - 1)] - P[max(k - 1, 0)]
        t /= np.linalg.norm(t) + 1e-9
        (J if P is J["path"] else O)["fittings"].append((P[k].copy(), t, r * 1.16, 3.0 * max(rJ, rO)))
    J["joins"].append(("cross", J["path"][i].copy()))


def crossing_depth(path, r, floors_lowest, placed, rng):
    """A depth for an existing service: clear above every trench floor it crosses, and above or below
    (by PIPE_GAP) every pipe already placed that its path passes over or under."""
    hi = max(0.5, floors_lowest)
    blocked = []
    for o in placed:
        hit = pipe_contact(path, o["path"], r + o["r"] + PIPE_GAP)
        if hit is None:
            continue
        d, js = hit
        for z in o["path"][js[d < r + o["r"] + PIPE_GAP], 2]:
            blocked.append((-z - o["r"] - r - PIPE_GAP, -z + o["r"] + r + PIPE_GAP))
    free = lambda D: np.all([(D <= lo) | (D >= h) for lo, h in blocked], axis=0) if blocked else np.ones(len(D), bool)
    for lo_d in (0.45, 0.3, 0.2):
        D = np.arange(lo_d, hi + 1e-6, 0.01)
        ok = D[free(D)]
        if len(ok):
            return float(rng.choice(list(ok)))
    return rng.uniform(0.45, hi)


def add_pipes(specs, grid, beyond_f, cut_f, bvh, rng, a):
    """Pipes along drawn paths. Mostly inside a trench: the new pipe, laid on the floor (bedded a
    little, joint sockets every 6 m) and carried on at floor depth where it leaves the trench. Mostly
    outside: an existing service crossing through the walls at one depth, clear of every floor it
    crosses. Where pipes meet they do not pass through each other: laid pipes of one kind join with
    a tee or a cross, of different kinds one rises over the other; a crossing service's depth keeps it
    clear of every pipe above or below it. Buried stretches more than 1.2 m from a trench are left
    out. Separate meshes, one material per role and kind; fittings in their own."""
    made, mats = [], {}
    step = 0.15
    todo = []
    for role, kind, path in specs:
        path = plan._resample(np.asarray(path, float), step)
        if len(path) < 2:
            continue
        inside = grid.sample(beyond_f, path) < 0
        if not inside.any():
            print(f"WARNING: a {kind} pipe does not reach any trench; skipped", flush=True)
            continue
        if role != "auto":
            todo.append((role, kind, path))
            continue
        # one stroke can run along a trench for a stretch (the new pipe) and across open ground or
        # through a wall elsewhere (an existing service): split it, a stretch longer than a wall-to-wall
        # pass is laid
        laid = np.zeros(len(path), bool)
        for run in runs(inside):
            if len(run) * step > 3 * a.width + 1.0:
                laid[run] = True
        carry = int(1.2 / step)                          # laid pipe carries on into the wall it leaves by
        for run in runs(laid):
            todo.append(("lay", kind, path[max(run[0] - carry, 0):run[-1] + carry + 1]))
        for run in runs(~laid):
            if inside[run].any() and len(run) > 1:
                todo.append(("cross", kind, path[run]))
    todo.sort(key=lambda t: t[0] != "lay")               # laid first: services cross clear of them
    jobs = []
    for role, kind, path in todo:
        inside = grid.sample(beyond_f, path) < 0
        if role == "lay":
            r = min(a.pipe_diameter, 0.8 * a.width) / 2
            tan = np.gradient(path, axis=0)
            tan /= np.linalg.norm(tan, axis=1, keepdims=True) + 1e-9
            nrm = np.c_[-tan[:, 1], tan[:, 0]]
            zf = np.full(len(path), np.nan)
            for i, (c, n) in enumerate(zip(path, nrm)):
                hits = [bvh.ray_cast(Vector((c[0] + o * n[0], c[1] + o * n[1], 0.5)), Vector((0, 0, -1)))[0]
                        for o in (0.0, 0.6 * r, -0.6 * r)]
                hits = [h.z for h in hits if h is not None]
                if hits:
                    zf[i] = max(hits)
            ok = inside & ~np.isnan(zf)
            if not ok.any():
                continue
            ok &= zf <= 0.6 * np.nanmin(np.where(ok, zf, np.nan))   # on the floor, not up a ramp or wall
            vi = np.nonzero(ok)[0]
            z = zf[vi[np.abs(np.arange(len(path))[:, None] - vi[None, :]).argmin(1)]]   # held where it leaves
            k = 7
            z = np.convolve(np.pad(z, k // 2, mode="edge"), np.ones(k) / k, mode="valid") + 0.85 * r
            job = {"role": "lay", "kind": kind, "r": r, "path": np.c_[path, z], "fittings": [], "joins": []}
            for o in jobs:
                meet(job, o)
        else:
            r = a.crossing_diameter / 2
            # a branch of a service already placed (same kind, touching it) is at its depth, joined by
            # a tee; otherwise clear of everything
            kin = [o for o in jobs if o["role"] == "cross" and o["kind"] == kind
                   and pipe_contact(path, o["path"], r + o["r"] + 0.02) is not None]
            if kin:
                depth = kin[0]["depth"]
            else:
                floors = [float((-grid.sample(cut_f, path[run])).max()) for run in runs(inside)]
                depth = crossing_depth(path, r, min(floors) - r - 0.25, jobs, rng)
            job = {"role": "cross", "kind": kind, "r": r, "path": np.c_[path, np.full(len(path), -depth)],
                   "fittings": [], "joins": [], "depth": depth}
            for o in kin:
                meet(job, o)
        jobs.append(job)
    fit_bms = {}
    for job in jobs:
        role, kind, r, P = job["role"], job["kind"], job["r"], job["path"]
        b = grid.sample(beyond_f, P[:, :2])
        info = {"role": "laid" if role == "lay" else "crossing", "kind": kind, "diameter": round(2 * r, 3),
                "path": P, "fittings": len(job["fittings"]),
                "joins": [(how, [round(float(v), 3) for v in q]) for how, q in job["joins"]]}
        if role != "lay":
            info["depth"] = round(job["depth"], 2)
        name = ("Laid" if role == "lay" else "Crossing") + "".join(w.capitalize() for w in kind.split("_"))
        if name not in mats:
            mats[name] = pipe_material(name, kind)
        keep = (b < 1.2) & grid.contains(P[:, :2], 0.05)
        length = 0.0
        for run in runs(keep):
            if len(run) < 2:
                continue
            pts = P[run]
            bm = tube(pts, r)
            if role == "lay":
                along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1))]
                for j in range(1, int(along[-1] / 6) + 1):      # joint sockets
                    m = int(np.argmin(np.abs(along - j * 6.0)))
                    if 0 < m < len(pts) - 2:
                        tmp = tube(pts[m:m + 2], r * 1.12, wall=0.12)
                        me_tmp = bpy.data.meshes.new("sock"); tmp.to_mesh(me_tmp); tmp.free(); bm.from_mesh(me_tmp)
            length += float(np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1).sum())
            ob = new_object(f"{'Pipe' if role == 'lay' else 'Crossing'}{len(made) + 1}", bm)
            ob.data.materials.append(mats[name])
            for f in ob.data.polygons:
                f.use_smooth = True
        for c, t, rf, L in job["fittings"]:                     # tee and cross bodies, as collars
            fb = fit_bms.setdefault(kind, bmesh.new())
            tmp = tube(np.array([c - t * L / 2, c, c + t * L / 2]), rf, wall=0.12)
            me_tmp = bpy.data.meshes.new("fit"); tmp.to_mesh(me_tmp); tmp.free(); fb.from_mesh(me_tmp)
            bpy.data.meshes.remove(me_tmp)
        info["length"] = round(length, 1)
        made.append(info)
    hubs = [c for job in jobs for c, *_ in job["fittings"]]
    for k, J in enumerate(jobs):                                # anything still passing through anything?
        for O in jobs[:k]:
            hit = pipe_contact(J["path"], O["path"], J["r"] + O["r"])
            if hit is None:
                continue
            d, js = hit
            for i in np.nonzero(d < J["r"] + O["r"])[0]:
                q = J["path"][i]
                if np.linalg.norm(q - O["path"][js[i]]) < J["r"] + O["r"] - 0.005 and \
                        not any(np.linalg.norm(q - h) < 0.6 for h in hubs):
                    print(f"WARNING: {J['kind']} and {O['kind']} pipes pass through each other at "
                          f"({q[0]:.1f}, {q[1]:.1f}, {q[2]:.2f})", flush=True)
                    break
    for kind, fb in fit_bms.items():
        name = "Fitting" + "".join(w.capitalize() for w in kind.split("_"))
        ob = new_object(f"Junctions{name[7:]}", fb)
        ob.data.materials.append(pipe_material(name, kind))
        for f in ob.data.polygons:
            f.use_smooth = True
    return made


# grass tuft prototypes: name, blades, height (m), spread (m), share of dry (straw) blades
def place_tufts(me, grass_w, sparse_w, a, rng):
    """Tuft instances on the grass faces: count from area x grass weight; lawn tufts on full grass,
    sparse / weed / straw tufts where the grass thins out."""
    if a.grass_density <= 0:
        return None
    n = len(me.polygons)
    area = np.zeros(n); me.polygons.foreach_get("area", area)
    cen = np.zeros(n * 3); me.polygons.foreach_get("center", cen); cen = cen.reshape(-1, 3)
    nrm = np.zeros(n * 3); me.polygons.foreach_get("normal", nrm); nrm = nrm.reshape(-1, 3)
    w = area * grass_w ** 2 * (nrm[:, 2] > 0.55)                   # thins out smoothly where grass gives way
    blades_per_tuft = egrass.BLADES_PER_TUFT
    count = int(a.grass_density / blades_per_tuft * w.sum())
    if count <= 0:
        return None
    gen = np.random.default_rng(a.seed)
    faces = gen.choice(n, size=count, p=w / w.sum())
    pos = cen[faces] + np.c_[gen.normal(0, 0.012, (count, 2)), np.zeros(count)]
    thin = sparse_w[faces] / np.maximum(grass_w[faces], 1e-6)       # 0 on full grass .. ~2 on sparse grass
    lawn = gen.random(count) < np.clip(1 - 0.6 * thin, 0.1, 1)
    proto = np.where(lawn, gen.choice(3, size=count, p=[0.55, 0.4, 0.05]),
                     3 + gen.choice(3, size=count, p=[0.1, 0.6, 0.3]))
    up = nrm[faces] * 0.35 + np.array([0, 0, 0.65])                  # mostly upright, leaning with the slope
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    scale = gen.uniform(0.7, 1.3, count) * (0.8 + 0.4 * grass_w[faces])
    return {"positions": pos, "proto": proto, "yaw": gen.uniform(0, 2 * math.pi, count), "up": up,
            "scale": scale, "rng": rng}


# gravel thrown over the floor once the pipe is laid: crushed stone colours (greywacke greys, a
# brown), stone shapes (prototypes), size (m, the typical stone across), the share of stones landing on
# the pipe that stay there, and how patchy it is spread (0 even .. 1 in drifts)
GRAVEL_COLS = ((0.10, 0.105, 0.11), (0.16, 0.155, 0.145), (0.13, 0.11, 0.085), (0.06, 0.06, 0.065), (0.21, 0.20, 0.185))
GRAVEL_SHAPES, GRAVEL_SIZE, GRAVEL_ON_PIPE, GRAVEL_PATCHY = 10, 0.02, 0.35, 0.6
GRAVEL_MAX = 250_000          # stones on the whole site at most: past that, the density is thinned evenly


def place_gravel(digs, pipes, bvh, a, water=None):
    """Gravel stones over each run's floor (a.gravel per m^2, in drifts), dropped onto it by ray casts;
    some come to rest on the laid pipe; none under the puddle (water: grid, its cells, its level). Instances for write_gravel: positions, the surface's normal,
    yaw, size, shape."""
    if a.gravel <= 0:
        return None
    gen = np.random.default_rng(a.seed + 91)
    laid = [(np.asarray(p["path"], float), p["diameter"] / 2) for p in pipes if p["role"] == "laid"]
    density = min(a.gravel, GRAVEL_MAX / max(sum(d.length for d in digs) * a.width, 1e-6))
    pos, up = [], []
    for k, dig in enumerate(digs):
        n = int(density * dig.length * a.width)
        if n <= 0:
            continue
        i = gen.integers(0, len(dig.s), n)
        lat = gen.uniform(-1, 1, n) ** 3 * 0.35 + gen.uniform(-0.65, 0.65, n)   # more along the middle
        Q = dig.centre[i] + dig.normal[i] * (lat * dig.half[1][i])[:, None] + dig.tangent[i] * gen.uniform(-0.1, 0.1, (n, 1))
        drift = fbm_np(np.c_[Q * 1.3, np.full(n, 3.0 + k)], 3, 17.0)
        keep = gen.random(n) < np.clip(1 - GRAVEL_PATCHY + GRAVEL_PATCHY * (0.6 + 1.6 * drift), 0.05, 1)
        Q, i = Q[keep], i[keep]
        # over a laid pipe a stone may rest on it; just beside one it rolls off out of sight
        top = np.full(len(Q), -np.inf)
        beside = np.zeros(len(Q), bool)
        for P, r in laid:                                     # only the stones near enough to matter
            near = np.nonzero(np.all((Q > P[:, :2].min(0) - r * 1.3) & (Q < P[:, :2].max(0) + r * 1.3), 1))[0]
            if len(near) == 0:
                continue
            D = np.linalg.norm(Q[near, None, :] - P[None, :, :2], axis=2)
            j = D.argmin(1)
            d = D[np.arange(len(near)), j]
            on = d < r * 0.9
            top[near[on]] = np.maximum(top[near[on]], P[j[on], 2] + np.sqrt(r * r - d[on] ** 2))
            beside[near] |= (d >= r * 0.9) & (d < r * 1.3)
        wet = water[0].sample(water[1], Q) > 0.5 if water else np.zeros(len(Q), bool)
        for q, ii, t, b, w in zip(Q, i, top, beside, wet):
            hit, nrm = bvh.ray_cast(Vector((q[0], q[1], 2.0)), Vector((0, 0, -1)))[:2]
            if hit is None or nrm.z < 0.55 or hit.z > dig.floor[ii] + 0.25:
                continue                                        # walls and lips are not floor
            if w and hit.z < water[2] - 0.01:
                continue                                        # under the murky water: none to see
            if t > hit.z:                                       # over the pipe
                if gen.random() < GRAVEL_ON_PIPE:
                    pos.append((q[0], q[1], t)); up.append((0.0, 0.0, 1.0))
            elif not b:
                pos.append((hit.x, hit.y, hit.z)); up.append(tuple(nrm))
    if not pos:
        return None
    m = len(pos)
    size = GRAVEL_SIZE * np.exp(gen.normal(0, 0.35, m)) * np.where(gen.random(m) < 0.04, 2.0, 1.0)   # a few big ones
    pos = np.array(pos)
    pos[:, 2] -= size * 0.12                                    # bedded in a little
    return {"positions": pos, "up": np.array(up), "yaw": gen.uniform(0, 2 * math.pi, m), "scale": size / GRAVEL_SIZE,
            "proto": gen.integers(0, GRAVEL_SHAPES, m), "seed": a.seed}


def new_object(name, bm):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def join_into(target, other):
    bpy.ops.object.select_all(action="DESELECT")
    other.select_set(True); target.select_set(True)
    bpy.context.view_layer.objects.active = target
    bpy.ops.object.join()


def apply(ob, mod):
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.ops.object.modifier_apply(modifier=mod.name)


# --- shading for the bake ------------------------------------------------------------------
# where layers overlap, each pixel goes mostly to the layer whose own height map stands higher there
# (power, bias), so grass gives way to mud blade by blade, not in a smooth fade across the mesh
HEIGHT_BLEND = (4.0, 0.1)


AO_MAX_PX = 2048             # occlusion bake size cap (it is soft)
# baked occlusion reach (m): crevices, stone contacts and wall feet only. Any further and a trench's
# whole inside is darkened in its colour, on top of the renderer's own shadowing - twice as dark
AO_REACH = 0.15


def bake_material(images, tint=0.7):
    """All layers' textures (box-projected), blended by the per-vertex layer weights; wet soil darkened.
    (Spray paint is not baked: it goes on in the ground shader at its own resolution, see save_decal.)"""
    mat = bpy.data.materials.new("BakeSource")
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    bsdf = nodes["Principled BSDF"]
    tc = nodes.new("ShaderNodeTexCoord")
    weights = {}
    for attr, names in (("wA", ORDER[0:3]), ("wB", ORDER[3:6]), ("wC", ORDER[6:9])):
        va = nodes.new("ShaderNodeVertexColor"); va.layer_name = attr
        sep = nodes.new("ShaderNodeSeparateColor")
        links.new(va.outputs["Color"], sep.inputs["Color"])
        for name, ch in zip(names, ("Red", "Green", "Blue")):
            weights[name] = sep.outputs[ch]
    col_sum = rough_sum = nrm_sum = w_sum = None
    for name, (_, _, tex_set, size) in LAYERS.items():
        mapping = nodes.new("ShaderNodeMapping")
        mapping.inputs["Scale"].default_value = (1 / size, 1 / size, 1 / size)
        links.new(tc.outputs["Object"], mapping.inputs["Vector"])

        def img(kind, colour):
            n = nodes.new("ShaderNodeTexImage")
            n.image = bpy.data.images.load(str(TEX / tex_set / f"{tex_set}_{kind}.jpg"), check_existing=True)
            n.image.colorspace_settings.name = "sRGB" if colour else "Non-Color"
            n.projection, n.projection_blend = "BOX", 0.3
            links.new(mapping.outputs["Vector"], n.inputs["Vector"])
            return n

        diff, rough, nor = img("diff", True), img("rough", False), img("nor_gl", False)
        diff_out = diff.outputs["Color"]
        if name in ("grass", "sparse") and tint > 0:      # the lawn photos are full of brown leaf litter
            hs = nodes.new("ShaderNodeHueSaturation")
            hs.inputs["Hue"].default_value = 0.5 + 0.035 * tint
            hs.inputs["Saturation"].default_value = 1 + 0.15 * tint
            hs.inputs["Value"].default_value = 0.85
            links.new(diff_out, hs.inputs["Color"])
            mx = nodes.new("ShaderNodeMix"); mx.data_type = "RGBA"; mx.blend_type = "MULTIPLY"
            mx.inputs["Factor"].default_value = 0.3 * tint
            links.new(hs.outputs["Color"], mx.inputs[6])
            mx.inputs[7].default_value = (0.72, 1.0, 0.5, 1.0)
            diff_out = mx.outputs[2]
        if name in SOIL_TONE:                              # fresh-dug soil: darker, moister, browner than the photos
            val, sat = SOIL_TONE[name]
            dk = nodes.new("ShaderNodeHueSaturation")
            dk.inputs["Value"].default_value = val
            dk.inputs["Saturation"].default_value = sat
            links.new(diff_out, dk.inputs["Color"])
            diff_out = dk.outputs["Color"]
        nmap = nodes.new("ShaderNodeNormalMap")
        links.new(nor.outputs["Color"], nmap.inputs["Color"])
        hb = nodes.new("ShaderNodeMath"); hb.operation = "ADD"         # height blend: w * (h + bias)^power
        links.new(img("disp", False).outputs["Color"], hb.inputs[0]); hb.inputs[1].default_value = HEIGHT_BLEND[1]
        hp = nodes.new("ShaderNodeMath"); hp.operation = "POWER"
        links.new(hb.outputs[0], hp.inputs[0]); hp.inputs[1].default_value = HEIGHT_BLEND[0]
        wh = nodes.new("ShaderNodeMath"); wh.operation = "MULTIPLY"
        links.new(weights[name], wh.inputs[0]); links.new(hp.outputs[0], wh.inputs[1])
        w = wh.outputs[0]
        if w_sum is None:
            w_sum = w
        else:
            ws = nodes.new("ShaderNodeMath"); ws.operation = "ADD"
            links.new(w_sum, ws.inputs[0]); links.new(w, ws.inputs[1]); w_sum = ws.outputs[0]
        c = nodes.new("ShaderNodeVectorMath"); c.operation = "SCALE"
        links.new(diff_out, c.inputs[0]); links.new(w, c.inputs["Scale"])
        r = nodes.new("ShaderNodeMath"); r.operation = "MULTIPLY"
        links.new(rough.outputs["Color"], r.inputs[0]); links.new(w, r.inputs[1])
        nv = nodes.new("ShaderNodeVectorMath"); nv.operation = "SCALE"
        links.new(nmap.outputs["Normal"], nv.inputs[0]); links.new(w, nv.inputs["Scale"])
        if col_sum is None:
            col_sum, rough_sum, nrm_sum = c.outputs[0], r.outputs[0], nv.outputs[0]
        else:
            a = nodes.new("ShaderNodeVectorMath"); a.operation = "ADD"
            links.new(col_sum, a.inputs[0]); links.new(c.outputs[0], a.inputs[1]); col_sum = a.outputs[0]
            b = nodes.new("ShaderNodeMath"); b.operation = "ADD"
            links.new(rough_sum, b.inputs[0]); links.new(r.outputs[0], b.inputs[1]); rough_sum = b.outputs[0]
            d = nodes.new("ShaderNodeVectorMath"); d.operation = "ADD"
            links.new(nrm_sum, d.inputs[0]); links.new(nv.outputs[0], d.inputs[1]); nrm_sum = d.outputs[0]
    norm = nodes.new("ShaderNodeVectorMath"); norm.operation = "NORMALIZE"
    links.new(nrm_sum, norm.inputs[0])
    inv = nodes.new("ShaderNodeMath"); inv.operation = "DIVIDE"
    inv.inputs[0].default_value = 1.0
    wmax = nodes.new("ShaderNodeMath"); wmax.operation = "MAXIMUM"; wmax.inputs[1].default_value = 1e-4
    links.new(w_sum, wmax.inputs[0]); links.new(wmax.outputs[0], inv.inputs[1])
    cn = nodes.new("ShaderNodeVectorMath"); cn.operation = "SCALE"
    links.new(col_sum, cn.inputs[0]); links.new(inv.outputs[0], cn.inputs["Scale"]); col_sum = cn.outputs[0]
    rn = nodes.new("ShaderNodeMath"); rn.operation = "MULTIPLY"
    links.new(rough_sum, rn.inputs[0]); links.new(inv.outputs[0], rn.inputs[1]); rough_sum = rn.outputs[0]
    # wet soil round standing water: darker
    wd = nodes.new("ShaderNodeVertexColor"); wd.layer_name = "wD"
    wsep = nodes.new("ShaderNodeSeparateColor"); links.new(wd.outputs["Color"], wsep.inputs["Color"])
    wf = nodes.new("ShaderNodeMath"); wf.operation = "MULTIPLY_ADD"
    links.new(wsep.outputs["Red"], wf.inputs[0]); wf.inputs[1].default_value = -0.45; wf.inputs[2].default_value = 1.0
    dark = nodes.new("ShaderNodeVectorMath"); dark.operation = "SCALE"
    links.new(col_sum, dark.inputs[0]); links.new(wf.outputs[0], dark.inputs["Scale"])
    col_sum = dark.outputs[0]
    links.new(col_sum, bsdf.inputs["Base Color"])
    links.new(rough_sum, bsdf.inputs["Roughness"])
    links.new(norm.outputs[0], bsdf.inputs["Normal"])
    bsdf.inputs["Metallic"].default_value = 0.0
    targets = {}
    for key, im in images.items():
        n = nodes.new("ShaderNodeTexImage"); n.image = im; targets[key] = n
    return mat, targets


def bake_device(sc):
    """Cycles on the GPU (OptiX, else CUDA) if there is one, else the CPU; says which in the log."""
    sc.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    sc.cycles.device, name = "CPU", "CPU"
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind; prefs.get_devices()
        except Exception:
            continue
        gpus = [d for d in prefs.devices if d.type == kind]
        if gpus:
            for d in prefs.devices:
                d.use = d.type == kind
            sc.cycles.device, name = "GPU", f"{kind} {gpus[0].name}"
            break
    sc.render.bake.margin = 8
    # one tile: tiled, Cycles writes each tile to a file on disk and reads them all back, ~2.5 s a bake
    # for well under a tenth of a second of GPU work; a 4K bake fits on any GPU it would run on
    sc.cycles.use_auto_tile = False
    print(f"BAKE on {name}", flush=True)


def bake_alone(ob, **kw):
    """Bake ob with nothing else in the render: colour and normal passes cast no rays at other objects,
    and the renderer then need not load the whole site for them."""
    others = [o for o in bpy.context.scene.objects if o is not ob and not o.hide_render]
    for o in others:
        o.hide_render = True
    try:
        bpy.ops.object.bake(**kw)
    finally:
        for o in others:
            o.hide_render = False


def export_material(name, images, rough):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    b = nt.nodes.new("ShaderNodeTexImage"); b.image = images["base"]
    n = nt.nodes.new("ShaderNodeTexImage"); n.image = images["normal"]
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(b.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = rough
    nt.links.new(n.outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Metallic"].default_value = 0.0
    return mat


DETAIL_PX = 1024             # detail map size: ~1 mm a pixel at the scans' tile sizes
DETAIL_CUTOFF = 0.06         # m: coarser than this the bake already has it; the detail map keeps only finer


def detail_map(tex_set, tile, dst_dir):
    """A scan's high-pass detail map (see assets/TrenchGround.mdl), cached beside the scan and copied
    to dst_dir; returns the copy's path. R, G: the normal's fine tilt (0.5 flat); B: brightness over
    its local average (0.5 unchanged)."""
    import shutil
    r = max(1, int(round(DETAIL_CUTOFF / 2 / (tile / DETAIL_PX))))
    name = f"{tex_set}_detail_{DETAIL_PX}_{r}.png"
    cache = TEX / tex_set / name
    if not cache.exists():
        def load(kind):
            im = bpy.data.images.load(str(TEX / tex_set / f"{tex_set}_{kind}.jpg"), check_existing=True)
            im.colorspace_settings.name = "Non-Color"            # raw values: sRGB decoded by hand below
            px = np.zeros(im.size[0] * im.size[1] * 4, np.float32); im.pixels.foreach_get(px)
            px = px.reshape(im.size[1], im.size[0], 4)[..., :3]
            k = px.shape[0] // DETAIL_PX
            return px.reshape(DETAIL_PX, k, DETAIL_PX, k, 3).mean((1, 3)) if k > 1 else px
        lum = (load("diff") ** 2.2) @ np.array((0.2126, 0.7152, 0.0722))
        nrm = load("nor_gl")[..., :2] * 2 - 1
        hp = lambda f: f - layout.box_blur(f, r, mode="wrap")
        out = np.ones((DETAIL_PX, DETAIL_PX, 4), np.float32)
        out[..., 0] = np.clip(0.5 + 0.5 * hp(nrm[..., 0]), 0, 1)
        out[..., 1] = np.clip(0.5 + 0.5 * hp(nrm[..., 1]), 0, 1)
        out[..., 2] = np.clip(0.5 * lum / np.maximum(layout.box_blur(lum, r, mode="wrap"), 1e-4), 0, 1)
        im = bpy.data.images.new(name, DETAIL_PX, DETAIL_PX)
        im.colorspace_settings.name = "Non-Color"
        im.pixels.foreach_set(out.ravel())
        im.filepath_raw = str(cache); im.file_format = "PNG"
        im.save()
    dst = dst_dir / name
    if not dst.exists():
        shutil.copyfile(cache, dst)
    return dst


DECAL = [None]               # this build's paint decal: (file name, (x0, y0, width, height) in m)
MACRO = [None]               # the surround's macro variation map: (file name, (x0, y0, width, height) in m)


def save_decal(paint, tex_dir, stem):
    """The spray paint and boot prints (props.Site.paint_map: linear RGBA over the plan) as an sRGB PNG
    with straight alpha, for the ground shader to lay on top-down."""
    arr, rect = paint
    ny, nx = arr.shape[:2]
    px = arr.copy()
    rgb = np.clip(px[..., :3], 0, 1)
    nz = rgb > 0                                              # most of the site is unpainted: gamma only the paint
    rgb[nz] = rgb[nz] ** (1 / 2.2)
    px[..., :3] = rgb
    im = bpy.data.images.new(f"{stem}_paint", nx, ny, alpha=True)
    im.colorspace_settings.name = "sRGB"
    im.alpha_mode = "STRAIGHT"
    im.pixels.foreach_set(px.ravel())
    name = f"{stem}_paint.png"
    im.filepath_raw = str(tex_dir / name); im.file_format = "PNG"
    im.save()
    bpy.data.images.remove(im)
    return name, rect


def ground_mdl(st, out):
    """Each ground layer's material (and the surround's) gets the TrenchGround MDL: its baked textures
    plus the layer's scan as a tiled detail map. The preview surface stays for other renderers."""
    from pxr import Sdf, UsdShade
    import shutil
    shutil.copyfile(HERE / "assets" / "TrenchGround.mdl", out.parent / "TrenchGround.mdl")
    layer_of = {v[0]: k for k, v in LAYERS.items()} | {"Surround": "grass"}
    for name, k in layer_of.items():
        p = st.GetPrimAtPath(f"/Trench/_materials/{name}")
        if not p:
            continue
        files = {}
        for c in p.GetChildren():
            sh = UsdShade.Shader(c)
            f = sh.GetInput("file") if sh else None
            if f and f.Get() is not None:
                files[sh.GetInput("sourceColorSpace").Get()] = f.Get().path
        if "sRGB" not in files or "raw" not in files:
            continue
        _, _, tex_set, tile = LAYERS[k]
        detail = detail_map(tex_set, tile, out.parent / "textures")
        mdl = UsdShade.Shader.Define(st, p.GetPath().AppendChild("Ground"))
        mdl.SetSourceAsset(Sdf.AssetPath("./TrenchGround.mdl"), "mdl")
        mdl.SetSourceAssetSubIdentifier("TrenchGround", "mdl")
        for inp, path, space in (("base_texture", files["sRGB"], "sRGB"), ("normal_texture", files["raw"], "raw"),
                                 ("detail_texture", f"textures/{detail.name}", "raw")):
            i = mdl.CreateInput(inp, Sdf.ValueTypeNames.Asset)
            i.Set(Sdf.AssetPath("./" + path.lstrip("./")))
            i.GetAttr().SetColorSpace(space)
        if DECAL[0] and name != "Surround":
            file, (x0, y0, w, h) = DECAL[0]
            i = mdl.CreateInput("paint_texture", Sdf.ValueTypeNames.Asset)
            i.Set(Sdf.AssetPath(f"./textures/{file}"))
            i.GetAttr().SetColorSpace("sRGB")
            mdl.CreateInput("paint_origin", Sdf.ValueTypeNames.Float2).Set((float(x0), float(y0)))
            mdl.CreateInput("paint_size", Sdf.ValueTypeNames.Float2).Set((float(w), float(h)))
        if MACRO[0] and name == "Surround":
            file, (x0, y0, w, h) = MACRO[0]
            i = mdl.CreateInput("macro_texture", Sdf.ValueTypeNames.Asset)
            i.Set(Sdf.AssetPath(f"./textures/{file}"))
            i.GetAttr().SetColorSpace("raw")
            mdl.CreateInput("macro_origin", Sdf.ValueTypeNames.Float2).Set((float(x0), float(y0)))
            mdl.CreateInput("macro_size", Sdf.ValueTypeNames.Float2).Set((float(w), float(h)))
        mdl.CreateInput("tile", Sdf.ValueTypeNames.Float).Set(float(tile))
        mdl.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(ROUGH[k]))
        UsdShade.Material(p).CreateSurfaceOutput("mdl").ConnectToSource(mdl.CreateOutput("out", Sdf.ValueTypeNames.Token))


# --- the ground round the site ---------------------------------------------------------------
def apply_scene(scene, site, grass, gravel):
    """A swale crosses the site: lift everything built on the flat by its height there (a vertical
    shear: walls and posts stay vertical, the trench floor and pipes follow the dip, as on a job).
    Mesh vertices, grass and gravel instances (their normals with them), SimReady kit, cameras; the
    water by one amount, so it stays level. Nothing to do without one: the verge lies past the site."""
    if scene is None or "swale" not in scene["features"]:
        return
    H = lambda P: layout.scene_fields(scene, np.atleast_2d(np.asarray(P, float))[:, :2])["add"]
    e = 0.05

    def grad(P):
        P = np.atleast_2d(np.asarray(P, float))[:, :2]
        return (H(P + [e, 0]) - H(P - [e, 0])) / (2 * e), (H(P + [0, e]) - H(P - [0, e])) / (2 * e)

    def tilt(n, P):                                          # normals under z += H(x, y)
        n = np.atleast_2d(np.asarray(n, float))
        gx, gy = grad(P)
        m = np.c_[n[:, 0] - gx * n[:, 2], n[:, 1] - gy * n[:, 2], n[:, 2]]
        return m / np.linalg.norm(m, axis=1, keepdims=True)

    shift = (site.puddle or {}).get("shift", 0.0) if site else 0.0
    for ob in bpy.data.objects:
        if ob.type != "MESH" or ob.name.startswith("Surround"):
            continue
        me = ob.data
        co = np.zeros(len(me.vertices) * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
        M = np.array(ob.matrix_world)
        w = co @ M[:3, :3].T + M[:3, 3]
        w[:, 2] += shift if ob.name.startswith("Water") else H(w)
        co = (w - M[:3, 3]) @ np.linalg.inv(M[:3, :3]).T
        me.vertices.foreach_set("co", co.ravel())
        me.update()
    for inst in (grass, gravel):
        if inst is not None:
            inst["positions"] = inst["positions"].copy()
            inst["up"] = tilt(inst["up"], inst["positions"])
            inst["positions"][:, 2] += H(inst["positions"])
    if site:
        site.refs = [(asset, x, y, z + float(H((x, y))[0]), yaw,
                      *([tuple(tilt(up[0], (x, y))[0])] if up else []))
                     for asset, x, y, z, yaw, *up in site.refs]
        site.cameras = [(name, eye + Vector((0, 0, float(H(target[:2])[0]))), target + Vector((0, 0, float(H(target[:2])[0]))))
                        for name, eye, target in site.cameras]


def lawn_macro(P, seed, lo, hi):
    """The surround lawn's broad variation at plan points, never repeating: brightness (about 0.8..1.2),
    dryness (0..1, in a few big patches), and how much of it shows (0 at the site's edge, all by 10 m out)."""
    Q = np.c_[np.asarray(P, float)[:, :2], np.zeros(len(P))]
    bright = 1 + 0.13 * fbm_np(Q / 28.0, 3, seed + 1.0) + 0.06 * fbm_np(Q / 6.0, 2, seed + 2.0)
    dry = smoothstep(0.05, 0.45, fbm_np(Q / 40.0, 3, seed + 3.0) + 0.25 * fbm_np(Q / 9.0, 2, seed + 4.0))
    out = np.maximum.reduce([lo[0] - Q[:, 0], Q[:, 0] - hi[0], lo[1] - Q[:, 1], Q[:, 1] - hi[1]])
    return bright, dry, smoothstep(0.5, 10.0, out)


def save_macro(seed, lo, hi, tex_dir, stem, size=512, reach=400.0):
    """lawn_macro over the surround (and on out to the horizon) as a top-down map for the MDL."""
    c = (np.asarray(lo) + np.asarray(hi)) / 2
    x0, y0, w = c[0] - reach, c[1] - reach, 2 * reach
    g = (np.arange(size) + 0.5) / size * w
    X, Y = np.meshgrid(x0 + g, y0 + g)                     # rows bottom-up, as Blender keeps them
    bright, dry, show = lawn_macro(np.c_[X.ravel(), Y.ravel()], seed, lo, hi)
    px = np.ones((size * size, 4), np.float32)
    px[:, 0], px[:, 1], px[:, 2] = np.clip(bright / 1.5, 0, 1), dry, show
    im = bpy.data.images.new(f"{stem}_surround_macro", size, size)
    im.colorspace_settings.name = "Non-Color"
    im.pixels.foreach_set(px.ravel())
    name = f"{stem}_surround_macro.png"
    im.filepath_raw = str(tex_dir / name); im.file_format = "PNG"; im.save()
    return name, (float(x0), float(y0), float(w), float(w))


def bake_patch(patch, tint, files, size=2048):
    """The surround's lawn texture: one patch (patch m square) of the site's lawn shader, baked to files
    (surround: {k: (path, image name, non-colour)}). Returns the images."""
    # the patch: grass with soft sparse patches, all periodic over the patch
    n = 64
    g = np.linspace(0, patch, n + 1)
    PX, PY = np.meshgrid(g, g)
    # an even lawn: anything patchy here would repeat every patch; the variation comes from the macro
    # map (lawn_macro), which covers the whole surround once
    sparse = np.full(PX.shape, 0.12)
    bm = bmesh.new()
    vs = [[bm.verts.new((PX[j, i], PY[j, i], 0.0)) for i in range(n + 1)] for j in range(n + 1)]
    for j in range(n):
        for i in range(n):
            bm.faces.new((vs[j][i], vs[j][i + 1], vs[j + 1][i + 1], vs[j + 1][i]))
    plane = new_object("SurroundPatch", bm)
    pm = plane.data
    W = {k: np.zeros(len(pm.vertices)) for k in ORDER}
    W["grass"], W["sparse"] = (1 - sparse).ravel(), sparse.ravel()
    for attr, chans in (("wA", ORDER[0:3]), ("wB", ORDER[3:6]), ("wC", ORDER[6:9]), ("wD", ())):
        att = pm.color_attributes.new(attr, "FLOAT_COLOR", "POINT")
        data = np.zeros((len(pm.vertices), 4)); data[:, 3] = 1
        for c, k in enumerate(chans):
            data[:, c] = W[k]
        att.data.foreach_set("color", data.ravel())
    uv = pm.uv_layers.new(name="st")
    co = np.zeros(len(pm.vertices) * 3); pm.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    lv = np.zeros(len(pm.loops), np.int32); pm.loops.foreach_get("vertex_index", lv)
    uv.data.foreach_set("uv", (co[lv, :2] / patch).ravel())
    images = {k: bpy.data.images.new(files[k][1], size, size) for k in ("base", "normal")}
    images["normal"].colorspace_settings.name = "Non-Color"
    src, targets = bake_material(images, tint)
    pm.materials.append(src)
    bpy.ops.object.select_all(action="DESELECT")
    plane.select_set(True); bpy.context.view_layer.objects.active = plane
    sc = bpy.context.scene
    for key, btype, kw in (("base", "DIFFUSE", {"pass_filter": {"COLOR"}}), ("normal", "NORMAL", {"normal_space": "TANGENT"})):
        src.node_tree.nodes.active = targets[key]
        sc.cycles.samples = 2 if key == "base" else 1
        bake_alone(plane, type=btype, use_clear=True, **kw)
        im = images[key]
        im.filepath_raw = str(files[key][0])
        im.file_format = "JPEG" if key == "base" else "PNG"
        im.save()
    bpy.data.objects.remove(plane)
    return images


def surround(a, lo, hi, seeds, tint, tex_dir, stem, scene=None):
    """Undisturbed lawn for --surround m round the dug site, then a skirt to the horizon, shaped by the
    scene (layout.scene_fields: a swale, the road and footpath tucked under their slabs). Its
    grid runs along the scene's frame, fine across its feature and long along it far out. The same
    undulation as the site, so the two meet; under the site's edge by a hair, so no crack shows.
    Its texture is one patch of the site's own lawn shader, baked once and repeated: the patch is a
    whole number of the lawn scans' tiles, so it lines up with the site's bake at the seam. Returns
    the object and grass tufts for it (as place_tufts), thinning out away from the site."""
    patch = 6 * LAYERS["grass"][3]
    files = {k: (tex_dir / f"{stem}_surround_{k}.{'jpg' if k == 'base' else 'png'}", f"{stem}_surround_{k}", k == "normal")
             for k in ("base", "normal")}
    scans = [TEX / ts / f"{ts}_{k}.jpg" for _, _, ts, _ in LAYERS.values() for k in ("diff", "rough", "nor_gl", "disp")]
    key = cache_key("surround patch", patch, tint, bpy.app.version_string, LAYERS, SOIL_TONE, HEIGHT_BLEND,
                    code=(bake_patch, bake_material, bake_device, bake_alone), files=scans)
    images = cached_images(key, files, lambda: bake_patch(patch, tint, files))
    stage('surround bake')

    # the ground: fine near the site, a few long quads out to the horizon
    r, far = a.surround, 400.0
    MACRO[0] = save_macro(a.seed, lo, hi, tex_dir, stem, reach=far)
    stage('surround macro')
    step = 0.25
    flat = scene is None or scene["kind"] == "flat"
    o = np.zeros(2) if flat else scene["o"]
    u = np.array([1.0, 0.0]) if flat else scene["u"]
    v = np.array([-u[1], u[0]])
    box = np.array([(lo[0] - r, lo[1] - r), (hi[0] + r, lo[1] - r), (hi[0] + r, hi[1] + r), (lo[0] - r, hi[1] + r)]) - o
    (s0, s1), (t0, t1) = ((box @ u).min(), (box @ u).max()), ((box @ v).min(), (box @ v).max())
    if flat:                                                 # exactly the site's own grid lines, as before
        s0, s1, t0, t1 = lo[0] - r, hi[0] + r, lo[1] - r, hi[1] + r
    xs = np.r_[s0 - far, s0 - 40, np.arange(s0, s1 + 1e-6, step), s1 + 40, s1 + far]
    ys = np.r_[t0 - far, t0 - 40, np.arange(t0, t1 + 1e-6, step), t1 + 40, t1 + far]
    X, Y = np.meshgrid(xs, ys)
    P = o + np.outer(X.ravel(), u) + np.outer(Y.ravel(), v)
    out = np.maximum.reduce([lo[0] - P[:, 0], P[:, 0] - hi[0], lo[1] - P[:, 1], P[:, 1] - hi[1]])   # >0 outside the site
    sf = layout.scene_fields(scene, P)
    Z = (undulation(P, seeds) * smoothstep(r + 20, r, out) * (1 - sf["flat"]) + sf["add"]
         - 0.012 * smoothstep(0.4, 0.0, out))
    bm = bmesh.new()
    verts = [bm.verts.new((x, y, z)) for (x, y), z in zip(P, Z)]
    nx = len(xs)
    inner = 0.1
    for j in range(len(ys) - 1):
        for i in range(nx - 1):
            q = [j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i]
            if all(lo[0] + inner < P[k, 0] < hi[0] - inner and lo[1] + inner < P[k, 1] < hi[1] - inner for k in q):
                continue                                 # the site covers it
            bm.faces.new([verts[k] for k in q]).smooth = True
    ob = new_object("Surround", bm)
    me = ob.data
    uv = me.uv_layers.new(name="st")
    lv = np.zeros(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", lv)
    uv.data.foreach_set("uv", (P[lv] / patch).ravel())
    me.materials.append(export_material("Surround", images, ROUGH["grass"]))

    # tufts, full where the site's lawn stops, thinning to a fifth by 8 m out
    if a.grass_density <= 0:
        return ob, None
    gen = np.random.default_rng(a.seed + 78)
    blades_per_tuft = egrass.BLADES_PER_TUFT
    area = (hi[0] - lo[0] + 2 * r) * (hi[1] - lo[1] + 2 * r)
    cand = int(a.grass_density / blades_per_tuft * area)
    Q = np.c_[gen.uniform(lo[0] - r, hi[0] + r, cand), gen.uniform(lo[1] - r, hi[1] + r, cand)]
    d = np.maximum.reduce([lo[0] - Q[:, 0], Q[:, 0] - hi[0], lo[1] - Q[:, 1], Q[:, 1] - hi[1]])
    qf = layout.scene_fields(scene, Q)
    _, dry, show = lawn_macro(Q, a.seed, lo, hi)             # thinner where the lawn is dry
    keep = (d > 0) & ~qf["bare"] & (gen.random(cand) < (0.2 + 0.8 * smoothstep(8.0, 0.0, d)) * (1 - 0.45 * qf["face"])
                                    * (1 - 0.6 * dry * show))
    Q, d = Q[keep], d[keep]
    count = len(Q)
    qf = layout.scene_fields(scene, Q)
    pos = np.c_[Q, undulation(Q, seeds) * smoothstep(r + 20, r, d) * (1 - qf["flat"]) + qf["add"]]
    rough = np.clip(0.15 + 0.6 * qf["wet"] + 0.35 * qf["face"], 0, 0.9)   # rank in the swale, rougher on its sides
    lawn = gen.random(count) >= rough
    proto = np.where(lawn, gen.choice(3, size=count, p=[0.55, 0.4, 0.05]), 3 + gen.choice(3, size=count, p=[0.1, 0.6, 0.3]))
    e = 0.2                                                  # leaning with the scene's slope
    gx = (layout.scene_fields(scene, Q + [e, 0])["add"] - layout.scene_fields(scene, Q - [e, 0])["add"]) / (2 * e)
    gy = (layout.scene_fields(scene, Q + [0, e])["add"] - layout.scene_fields(scene, Q - [0, e])["add"]) / (2 * e)
    up = np.c_[gen.normal(0, 0.08, (count, 2)) - 0.35 * np.c_[gx, gy], np.ones(count)]
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    return ob, {"positions": pos, "proto": proto, "yaw": gen.uniform(0, 2 * math.pi, count), "up": up,
                "scale": gen.uniform(0.7, 1.3, count)}


# --- build ---------------------------------------------------------------------------------
_T0 = [0.0]


def stage(name):
    """Print how long the previous stage took (--timing)."""
    import time
    now = time.time()
    if _T0[0] and TIMING:
        print(f"STAGE {name:<22s} {now - _T0[0]:6.1f}s", flush=True)
    _T0[0] = now


TIMING = False


def erode_lips(grid, Z, outside, per, iters=30):
    """Thermal erosion round the lips: soil steeper than it will stand slides to its lower
    neighbours, most where two runs meet (the knife-edge corners between them crumble into rounded
    shoulders), a little along every lip. Only the top half metre of the walls: the dug faces stay
    cut below it, and what falls past that is lost to the floor. Worked on the cells near a lip only:
    nothing else moves."""
    ny, nx, res = grid.ny, grid.nx, grid.res
    b1, b2 = np.full(len(Z), 99.0), np.full(len(Z), 99.0)    # distance past the nearest lip, and the next run's
    for sel, f in per:
        old = b1[sel]
        b2[sel] = np.minimum(b2[sel], np.maximum(old, f["beyond"]))
        b1[sel] = np.minimum(old, f["beyond"])
    live = np.nonzero((Z > outside - 0.5) & (b1 < 1.5))[0]
    junction = smoothstep(1.6, 0.2, b2[live])
    talus = res * np.tan(np.radians(72 - 30 * junction))     # 72 deg at a lip, 42 where runs meet
    rate = 0.08 + 0.32 * junction
    Zg = Z.copy()
    ys, xs = np.divmod(live, nx)
    at = np.full(len(Z), -1); at[live] = np.arange(len(live))
    # each way soil can slide: the neighbour it slides to (wrapping round the grid's edges, as np.roll
    # does), and where that neighbour is among the live cells (-1: not live, it takes nothing in)
    ways = []
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nb = ((ys - dy) % ny) * nx + (xs - dx) % nx
        to = at[nb]
        ways.append((nb, np.nonzero(to >= 0)[0], to[to >= 0]))
    for _ in range(iters):
        z = Zg[live]
        out, inflow = np.zeros(len(live)), np.zeros(len(live))
        for nb, src, to in ways:
            drop = np.clip(z - Zg[nb] - talus, 0, None) * rate / 8
            out += drop
            inflow[to] += drop[src]
        Zg[live] = z + (inflow - out)
    return Zg


def height_field_solid(X, Y, Z, bottom):
    """A closed block whose top is the height field Z over the X, Y grid and whose bottom is flat."""
    ny, nx = Z.shape
    top = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
    bot = np.c_[X.ravel(), Y.ravel(), np.full(nx * ny, bottom)]
    verts = np.vstack([top, bot])
    ij = np.arange(nx * ny).reshape(ny, nx)
    a, b, c, d = ij[:-1, :-1].ravel(), ij[:-1, 1:].ravel(), ij[1:, 1:].ravel(), ij[1:, :-1].ravel()
    faces = [np.c_[a, b, c, d], np.c_[a, d, c, b] + nx * ny]          # top up, bottom down
    off = nx * ny
    for edge in (ij[0, :], ij[:, -1], ij[-1, ::-1], ij[::-1, 0]):      # the four sides, walking around
        e0, e1 = edge[:-1], edge[1:]
        faces.append(np.c_[e1, e0, e0 + off, e1 + off])
    faces = np.vstack(faces)
    me = bpy.data.meshes.new("ground")                  # straight from the arrays (from_pydata wants lists)
    me.vertices.add(len(verts))
    me.vertices.foreach_set("co", verts.astype(np.float32).ravel())
    me.loops.add(faces.size)
    me.loops.foreach_set("vertex_index", faces.astype(np.int32).ravel())
    me.polygons.add(len(faces))
    me.polygons.foreach_set("loop_start", (np.arange(len(faces), dtype=np.int32) * 4))
    me.update(calc_edges=True)
    bm = bmesh.new(); bm.from_mesh(me)
    bm.normal_update()                                  # wound outward as built: no recalculation needed
    bpy.data.meshes.remove(me)
    return bm


def build(a):
    stage("start")
    rng = random.Random(a.seed)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    PROP_TEX_DIR[0] = Path(a.out).resolve().parent / "textures"
    PROP_TEX_DIR[0].mkdir(parents=True, exist_ok=True)
    # the whole surface (ground, spill, spoil and the dug runs) is one height field, so nothing is stuck
    # on and junctions need no special care; it is closed into a solid and remeshed evenly
    s = layout.plan_site(a, rng, load_rgba(a.image) if a.image else None,
                         layout.PLAN_RES if a.plan_only else layout.GRID_RES, site_cls=props.Site, tube=tube)
    digs, pipe_specs, site, grid, fields, outside, seeds = s.digs, s.pipe_specs, s.site, s.grid, s.fields, s.outside, s.seeds
    mess, bottom = a.mess, -(a.depth + 0.6)
    lo, hi = grid.lo, grid.hi
    beyond_f, cut_f, heap_f = fields["beyond"], fields["cut"], fields["heap"]
    stage('plan')
    if a.plan_only:                                          # just plan.json, for a quick debug_plan.py look
        return {"plan_only": True, "volumes": write_plan(Path(a.out).resolve(), a, digs, layout.drawn_pipes(pipe_specs),
                                                         site, grid, fields, heap_f, cut_f)}
    Z = smin(outside, cut_f, a.lip_round)                    # crumbled, rounded lips
    Z = erode_lips(grid, Z, outside, fields["per"])          # and the corners where runs meet worn round
    ground = new_object("Trench", height_field_solid(grid.X, grid.Y, Z.reshape(grid.ny, grid.nx), bottom))
    turf = []
    stage('height field')
    # bigger sites get a coarser mesh, so a build keeps to about the same time and size
    voxel = max(a.voxel, a.voxel * math.sqrt(float(np.prod(hi - lo)) / 180.0))
    mod = ground.modifiers.new("even", "REMESH")
    mod.mode, mod.voxel_size, mod.use_smooth_shade = "VOXEL", voxel, True
    apply(ground, mod)

    stage('remesh')
    # keep the ground surface, the dig and the heap: drop the block's sides and bottom
    pc = np.zeros(len(ground.data.polygons) * 3); ground.data.polygons.foreach_get("center", pc); pc = pc.reshape(-1, 3)
    edge = 2 * voxel
    near_side = np.minimum.reduce([np.abs(pc[:, 0] - lo[0]), np.abs(pc[:, 0] - hi[0]),
                                   np.abs(pc[:, 1] - lo[1]), np.abs(pc[:, 1] - hi[1])]) < edge
    drop_idx = np.nonzero((pc[:, 2] < bottom + edge) | (near_side & (pc[:, 2] < -edge)))[0]
    bm = bmesh.new(); bm.from_mesh(ground.data)
    bm.faces.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.faces[i] for i in drop_idx], context="FACES")
    bm.to_mesh(ground.data); bm.free()

    me = ground.data
    co = np.zeros(len(me.vertices) * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    nrm = np.zeros(len(me.vertices) * 3); me.vertices.foreach_get("normal", nrm); nrm = nrm.reshape(-1, 3)

    stage('trim block')
    # where each vertex is: in a trench, past the nearest lip, on a heap
    beyond = grid.sample(beyond_f, co)
    dug = (co[:, 2] < -0.06) & (beyond < 0.3)
    thick = co[:, 2] - undulation(co, seeds)                # soil lying on the undisturbed ground
    loose = smoothstep(0.015, 0.12, thick) * (beyond > -0.1)
    heap = thick > 0.25

    stage('masks')
    # roughen along the normals: crumbly walls, lumpy heap, churned lip, quiet far ground
    n1 = fbm_np(co * 2.2, 3, seeds)
    n2 = fbm_np(co * 7.0, 2, seeds + 9)
    near = np.clip(1 - beyond / (1.5 + 3.0 * mess), 0, 1) * (~dug)
    n3 = perlin(co * np.array([1.2, 1.2, 7.0]) + seeds)
    n4 = fbm_np(co * 1.1, 2, seeds + 41)
    ground_amp1 = (0.015 + 0.035 * mess) * near + 0.004
    ground_amp2 = (0.008 + 0.012 * mess) * near + 0.002
    vd = a.shape == "vditch"                                # sloped ditch sides face the sun: calmer
    amp1 = np.where(dug, 0.018 if vd else 0.04, ground_amp1 + loose * (0.035 - ground_amp1))
    amp2 = np.where(dug, 0.01, (ground_amp2 + loose * (0.01 - ground_amp2)) * 0.5)   # fine grain, kept low
    amp3 = np.where(dug, 0.008 if vd else 0.012, 0.0)       # faint bucket scrapes in the walls
    amp4 = np.where(heap, 0.04, 0.0)                        # broad lumps on the spoil
    calm = np.ones(len(co))
    if site:                                                 # flat bearing, crisp tracks, a smooth sand pile
        churned = grid.sample(site.churn_f, co)
        calm = 1 - np.maximum.reduce([grid.sample(site.clear_f, co), 0.5 * grid.sample(site.track_f, co) * (1 - churned),
                                      0.8 * grid.sample(site.bed_f, co)]) + 0.35 * churned  # churned: a bit rougher
    push = (amp1 * n1 + amp2 * n2 + amp3 * n3 + amp4 * n4) * calm
    for y in (site.yard if site else ()):                   # tipped piles: their own grain, not calmed
        amp, (f_across, f_down) = PILE_ROUGH[y["kind"]]
        rel = co[:, :2] - y["c"]
        on = grid.sample(site.pile_f[y["kind"]], co)
        sel = np.nonzero(on > 0.01)[0]
        if len(sel) == 0:
            continue
        arc = np.arctan2(rel[sel, 1], rel[sel, 0]) * y["r"]  # round the pile, so streaks run downhill
        rho = np.linalg.norm(rel[sel], axis=1)
        P = np.c_[arc * f_across, rho * f_down, co[sel, 2] * f_down]
        push[sel] += on[sel] * amp * (fbm_np(P, 3, seeds + 57) + 0.4 * fbm_np(P * 3.0, 2, seeds + 59))
    co = co + nrm * push[:, None] * a.roughness * 2
    me.vertices.foreach_set("co", co.ravel())
    me.update()

    stage('noise roughen')
    # stones, dropped onto the real surfaces with ray casts and partly buried
    bvh = BVHTree.FromObject(ground, bpy.context.evaluated_depsgraph_get())
    rocks = bmesh.new()

    def drop_on(x, y, r):
        if site and grid.sample(site.clear_f + site.bed_f, np.array([[x, y]]))[0] > 0.2:
            return                                           # nothing poking up through plates, stock or sand
        hit = bvh.ray_cast(Vector((x, y, 5.0)), Vector((0, 0, -1)))
        if hit[0] is not None:
            lump(rocks, (x, y, hit[0].z + r * 0.1), r, rng, squash=rng.uniform(0.45, 0.8), detail=1, jag=0.5)

    run_length = sum(d.length for d in digs)
    for _ in range(int(a.rocks * run_length / 8)):
        dig = digs[0] if len(digs) == 1 else rng.choices(digs, weights=[d.length for d in digs])[0]
        i = rng.randrange(len(dig.s))
        kind = rng.random()
        if kind < 0.35 and dig.heap_fp:                     # on the spoil heap
            hs, setback, width = dig.heap_fp
            p = dig.centre[i] + dig.normal[i] * hs * (dig.top_offset(hs, i) + setback + rng.uniform(0.1, width))
            drop_on(p[0], p[1], rng.uniform(0.03, 0.14))
        elif kind < 0.6:                                    # on the floor
            p = dig.centre[i] + dig.normal[i] * rng.uniform(-0.6, 0.6) * dig.half[1][i]
            drop_on(p[0], p[1], rng.uniform(0.04, 0.12))
        elif kind < 0.68:                                   # sticking out of the walls
            sd = rng.choice((-1, 1))
            z = rng.uniform(dig.floor[i] + 0.1, -0.3)
            p = dig.centre[i] + dig.normal[i] * sd * (dig.wall_offset(sd, i, z) + 0.02)
            r = rng.uniform(0.04, 0.14)
            if grid.sample(Z, p[None])[0] > z - 0.03:      # in the wall, not in the air of a junction
                lump(rocks, (p[0], p[1], z), r, rng, squash=0.8, detail=1, jag=0.5)
        else:                                               # on the ground near the lip
            sd = rng.choice((-1, 1))
            p = dig.centre[i] + dig.normal[i] * sd * (dig.top_offset(sd, i) + abs(rng.gauss(0.2, 0.6)))
            drop_on(p[0], p[1], rng.uniform(0.03, 0.1))
    n_ground = len(me.vertices)
    rk = new_object("rocks", rocks)
    for p in rk.data.polygons:
        p.use_smooth = False                                # faceted, broken stone
    join_into(ground, rk)
    me = ground.data

    stage('stones')
    pipes = add_pipes(pipe_specs, grid, beyond_f, cut_f, bvh, rng, a)
    stage('pipes')
    water = None
    if site and site.puddle:                                 # none thrown where it would be under the water
        wet = np.zeros(len(grid.P)); wet[site.puddle["cells"]] = 1.0
        water = (grid, wet, site.puddle["z"])
    gravel = place_gravel(digs, pipes, bvh, a, water)
    stage('gravel')
    if site:
        site.build(bvh, prop_material, pipes, pipe_material_named)
        site.cameras = site.views(bvh, pipes)
    stage('props')
    # layer weights per vertex: what the bake blends and what the lidar parts come from
    co = np.zeros(len(me.vertices) * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    nrm = np.zeros(len(me.vertices) * 3); me.vertices.foreach_get("normal", nrm); nrm = nrm.reshape(-1, 3)
    nv = len(co)
    is_rock = np.arange(nv) >= n_ground
    pad = lambda arr, fill: np.r_[arr, np.full(nv - len(arr), fill)]
    beyond, dug, loose = pad(beyond, 0.0), pad(dug, False), pad(loose, 0.0)
    m1 = fbm_np(co * 0.9, 3, seeds + 21)     # broad patches
    m2 = fbm_np(co * 3.0, 2, seeds + 33)     # boundary breakup
    z = co[:, 2]
    W = {k: np.zeros(nv) for k in ORDER}
    ground_lvl = (~dug & ~is_rock) * (1 - loose)
    # steep faces around the lip are the broken edge of the topsoil, not grass
    steep = ground_lvl * smoothstep(0.85, 0.55, nrm[:, 2]) * smoothstep(1.0, 0.0, beyond)
    trample = smoothstep(0.3 + 3.2 * mess, 0.0, beyond + 0.6 * m1 + 0.3 * m2) \
        * np.clip(0.3 + 0.9 * mess + 0.5 * m1, 0, 1)            # tidy digs keep patches of grass in the mud
    wet = layout.scene_fields(fields["scene"], co)["wet"]       # a swale's damp bottom: mud and thin grass
    trample = np.maximum(trample, 0.55 * wet * np.clip(0.6 + m1, 0, 1))
    sparse = np.maximum(smoothstep(2.4 + 4.0 * mess, 0.8 + 2.0 * mess, beyond + 0.8 * m1 + 0.3 * m2),
                        0.7 * smoothstep(0.05, 0.4, wet)) * (1 - trample)
    W["trample"] = ground_lvl * trample * (1 - steep)
    W["sparse"] = ground_lvl * sparse * (1 - steep)
    W["grass"] = ground_lvl * (1 - trample - sparse).clip(0) * (1 - steep)
    topsoil_z = (-0.18 if a.shape == "vditch" else -0.32) + 0.08 * m1 + 0.04 * m2
    gravel_mid, gravel_th = -0.75 * a.depth + 0.1 * m1, 0.13 + 0.05 * m2
    wall = dug & ~is_rock
    in_top = smoothstep(topsoil_z - 0.04, topsoil_z + 0.04, z)
    in_gravel = smoothstep(gravel_th, gravel_th * 0.4, np.abs(z - gravel_mid))
    floor = smoothstep(0.55, 0.85, nrm[:, 2]) * smoothstep(-0.5 * a.depth, -0.8 * a.depth, z)
    W["topsoil"] = wall * in_top + steep
    W["gravel"] = wall * (1 - in_top) * np.maximum(0.4 * in_gravel, 0.3 * floor * smoothstep(0.1, 0.5, m1))
    W["subsoil"] = wall * (1 - in_top) * (1 - W["gravel"])
    spoil_gravel = smoothstep(0.45, 0.8, m1 + 0.3 * m2)
    loose_soil = loose * (~dug & ~is_rock)
    W["spoil"] = loose_soil * (1 - 0.35 * spoil_gravel)
    W["gravel"] += loose_soil * 0.35 * spoil_gravel
    W["rock"] = is_rock.astype(float)
    fl = grid.sample(fields["fill"], co) * (~is_rock)       # backfilled: loose turned-over soil, the face of it
    if fl.any():                                             # too; patches of topsoil spread back over the top
        top_fill = smoothstep(-0.15, 0.0, z) * smoothstep(-0.1, 0.4, m1 + 0.3 * m2)
        for k in ORDER:
            W[k] = W[k] * (1 - fl)
        W["topsoil"] += fl * 0.55 * top_fill
        W["trample"] += fl * 0.15
        W["spoil"] += fl * (0.85 - 0.55 * top_fill)
    wet = np.zeros(nv)
    if site:
        on_ground = (~dug & ~is_rock).astype(float)
        trk = grid.sample(site.track_f, co) * on_ground       # churned mud in the tracks
        clr = grid.sample(site.clear_f, co) * on_ground       # grass worn off under plates and stock
        for k in ("grass", "sparse"):
            W[k] *= (1 - np.maximum(trk, clr))
        W["trample"] = np.maximum(W["trample"], np.maximum(trk, 0.7 * clr) * on_ground)
        for layer, f in site.pile_f.items():                  # the yard's piles and what spilled round them
            pf = grid.sample(f, co) * (~is_rock)
            for k in ORDER:
                W[k] = W[k] * (1 - pf)
            W[layer] = W[layer] + pf
        low_dug = dug & ~is_rock & (z < -0.4 * a.depth)        # where a bed can be at all
        for p in pipes:                                       # the laid pipe sits on a bed of the same sand
            if p["role"] == "laid" and "path" in p:
                pts = np.asarray(p["path"])[::3, :2]
                lo_p, hi_p = pts.min(0) - 0.45, pts.max(0) + 0.45   # no bed further off than this
                sel = np.nonzero(low_dug & np.all((co[:, :2] > lo_p) & (co[:, :2] < hi_p), 1))[0]
                if len(sel) == 0:
                    continue
                dd = np.sqrt(((co[sel, None, :2] - pts[None]) ** 2).sum(-1)).min(1)
                bedw = smoothstep(0.45, 0.2, dd) * smoothstep(-0.4 * a.depth, -0.6 * a.depth, z[sel])
                for k in ORDER:
                    W[k][sel] = W[k][sel] * (1 - 0.8 * bedw)
                W["bedding"][sel] = np.maximum(W["bedding"][sel], 0.8 * bedw)
        wet = 0.5 * grid.sample(site.churn_f, co) * (~is_rock)  # churned mud is wet and dark
        if site.puddle:                                       # wet, dark soil round the water
            pd = site.puddle
            wet = np.maximum(wet, smoothstep(pd["z"] + 0.12, pd["z"] - 0.02, z) * dug)
    if turf:   # turf pads: grass on top, the topsoil they were cut from on their sides
        tc = np.array([t[0] for t in turf]); tr = np.array([t[1] for t in turf])
        on_pad = np.zeros(nv, bool)
        for k in range(0, nv, 100000):
            d = np.linalg.norm(co[k:k + 100000, None, :2] - tc[None, :, :2], axis=2) / tr[None, :] * 0.85
            near_pad = d.argmin(1)
            on_pad[k:k + 100000] = (d.min(1) < 1.0) & (co[k:k + 100000, 2] > tc[near_pad, 2] - 0.05)
        on_pad &= ~is_rock & ~dug
        top_face = smoothstep(0.35, 0.6, nrm[:, 2])
        for k2 in ORDER:
            W[k2] = np.where(on_pad, 0.0, W[k2])
        W["grass"] = np.where(on_pad, 0.25 * top_face, W["grass"])      # cut turf: flattened, muddy grass
        W["sparse"] = np.where(on_pad, 0.55 * top_face, W["sparse"])
        W["trample"] = np.where(on_pad, 0.2 * top_face, W["trample"])
        W["topsoil"] = np.where(on_pad, 1 - top_face, W["topsoil"])
    total = sum(W.values()) + 1e-6
    for k in W:
        W[k] /= total

    def colour_attr(name, chans):
        att = me.color_attributes.new(name, "FLOAT_COLOR", "POINT")
        data = np.ones((nv, 4))
        for j, k in enumerate(chans):
            data[:, j] = W[k] if k else 0.0
        att.data.foreach_set("color", data.ravel())
    colour_attr("wA", ORDER[0:3]); colour_attr("wB", ORDER[3:6]); colour_attr("wC", ORDER[6:9])
    W["_wet"] = wet
    colour_attr("wD", ["_wet"])
    del W["_wet"]

    # each face's layer (its material, for lidar annotation): the dominant weight over its corners
    loops = np.zeros(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", loops)
    counts = np.zeros(len(me.polygons), np.int32); me.polygons.foreach_get("loop_total", counts)
    face_of_loop = np.repeat(np.arange(len(me.polygons)), counts)
    fw = np.zeros((len(me.polygons), len(ORDER)))
    np.add.at(fw, face_of_loop, np.stack([W[k] for k in ORDER], 1)[loops])
    face_layer = fw.argmax(1).astype(np.int32)
    grass_w = (fw[:, ORDER.index("grass")] + 0.45 * fw[:, ORDER.index("sparse")]) / np.maximum(counts, 1)
    sparse_w = fw[:, ORDER.index("sparse")] / np.maximum(counts, 1)

    stage('weights')
    # photogrammetry-like detail: push the surface along its normals by the layers' own height maps,
    # box-projected exactly like the colour bake, so every clod and pebble in the photo is a real bump
    disp = np.zeros(nv)
    proj_w = np.abs(nrm) ** 4
    proj_w /= proj_w.sum(1, keepdims=True) + 1e-9
    for k in ORDER:
        amp = DISP_AMP.get(k, 0.0)
        if amp <= 0 or W[k].max() < 1e-3:
            continue
        tex_set, size = LAYERS[k][2], LAYERS[k][3]
        h = height_map(TEX / tex_set / f"{tex_set}_disp.jpg")
        hh, ww = h.shape
        val = np.zeros(nv)
        for ax, (u, v) in enumerate(((1, 2), (0, 2), (0, 1))):   # planes seen along x, y, z
            px = (np.mod(co[:, u] / size, 1.0) * (ww - 1)).astype(int)
            py = ((1 - np.mod(co[:, v] / size, 1.0)) * (hh - 1)).astype(int)
            val += proj_w[:, ax] * h[py, px]
        disp += W[k] * amp * (val - 0.5) * 2
    co = co + nrm * disp[:, None] * (~is_rock)[:, None]
    me.vertices.foreach_set("co", co.ravel())
    me.update()

    stage('height-map detail')
    grass = place_tufts(me, grass_w, sparse_w, a, rng)
    stage('grass tufts')

    # UVs for the bake, then bake the blended look into one texture set
    bpy.context.view_layer.objects.active = ground
    bpy.ops.object.select_all(action="DESELECT"); ground.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(70), island_margin=0.0015, scale_to_bounds=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    me.uv_layers[0].name = "st"
    stage('smart project')
    pc = np.zeros(len(me.polygons) * 3); me.polygons.foreach_get("center", pc); pc = pc.reshape(-1, 3)
    pn = np.zeros(len(me.polygons) * 3); me.polygons.foreach_get("normal", pn); pn = pn.reshape(-1, 3)
    fb = grid.sample(beyond_f, pc)
    piled = (grid.sample(heap_f, pc) > 0.1) | ((grid.sample(site.bed_f, pc) > 0.3) if site else False)
    density = np.select([(pc[:, 2] < -0.06) & (fb < 0.3) & (np.abs(pn[:, 2]) < 0.7), piled, fb > UV_FAR],
                        [UV_DENSITY["wall"], UV_DENSITY["pile"], UV_DENSITY["far"]], 1.0)
    weight_uv_islands(me, density)
    stage('uv weights')
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.pack_islands(shape_method="AABB", rotate=True, scale=True, margin_method="FRACTION", margin=UV_MARGIN)
    bpy.ops.object.mode_set(mode="OBJECT")

    stage('uv unwrap')
    out = Path(a.out).resolve()
    tex_dir = out.parent / "textures"
    tex_dir.mkdir(parents=True, exist_ok=True)
    stem = out.stem
    images = {k: bpy.data.images.new(f"{stem}_{k}", a.tex, a.tex) for k in ("base", "normal")}
    images["normal"].colorspace_settings.name = "Non-Color"
    paint = site.paint_map(grid, heap_f, pipes, beyond_f, pipe_specs) if site else None
    DECAL[0] = save_decal(paint, tex_dir, stem) if paint is not None else None
    src, targets = bake_material(images, a.grass_tint)
    me.materials.clear(); me.materials.append(src)

    sc = bpy.context.scene
    bake_device(sc)
    sc.cycles.samples = 4
    stage('bake setup')
    ao_px = min(a.tex // 2, AO_MAX_PX)                   # occlusion is soft: a coarser bake is plenty
    ao = bpy.data.images.new(f"{stem}_ao", ao_px, ao_px)
    ao.colorspace_settings.name = "Non-Color"
    ao_node = src.node_tree.nodes.new("ShaderNodeTexImage"); ao_node.image = ao
    sc.world = bpy.data.worlds.new("bake") if sc.world is None else sc.world
    sc.world.light_settings.distance = AO_REACH             # contact darkening only: the renderer shades the rest
    src.node_tree.nodes.active = ao_node
    sc.cycles.samples = 32
    bpy.ops.object.bake(type="AO", use_clear=True)
    stage('ao bake')
    for key, btype, kw in (("base", "DIFFUSE", {"pass_filter": {"COLOR"}}),
                           ("normal", "NORMAL", {"normal_space": "TANGENT"})):
        src.node_tree.nodes.active = targets[key]
        sc.cycles.samples = 2 if key == "base" else 1     # no lighting in these passes: few samples do
        bake_alone(ground, type=btype, use_clear=True, **kw)
        stage(f"bake {key}")
        im = images[key]
        if key == "base":   # multiply the occlusion in: crevices, wall feet and stone contacts darken
            px = np.zeros(a.tex * a.tex * 4, np.float32); im.pixels.foreach_get(px)
            occ = np.zeros(ao_px * ao_px * 4, np.float32); ao.pixels.foreach_get(occ)
            up = a.tex // ao_px
            occ = occ.reshape(ao_px, ao_px, 4)[:, :, 0].repeat(up, 0).repeat(up, 1).reshape(-1, 1)
            px = px.reshape(-1, 4)
            px[:, :3] *= (1 - a.ao + a.ao * occ)
            im.pixels.foreach_set(px.ravel())
        jpg = key == "base"                                 # colour as JPEG (smaller, faster); normals stay lossless
        for old in tex_dir.glob(f"{stem}_{key}.*"):
            old.unlink()
        im.filepath_raw = str(tex_dir / f"{stem}_{key}.{'jpg' if jpg else 'png'}")
        im.file_format = "JPEG" if jpg else "PNG"
        if jpg:
            sc.render.image_settings.quality = 92
        im.save()
        stage(f"save {key}")

    stage('bakes')
    # one material per layer, all on the baked textures
    me.materials.clear()
    for k in ORDER:
        me.materials.append(export_material(LAYERS[k][0], images, ROUGH[k]))
    me.polygons.foreach_set("material_index", face_layer)
    for name in ("wA", "wB", "wC", "wD"):
        me.color_attributes.remove(me.color_attributes[name])
    apply_scene(fields["scene"], site, grass, gravel)
    if "verge" in fields["scene"]["features"]:
        props.build_verge(fields["scene"]["features"]["verge"], lo, hi, a.surround, prop_material)
    if a.surround > 0:
        _, more = surround(a, lo, hi, seeds, a.grass_tint, tex_dir, stem, fields["scene"])
        if grass is not None and more is not None:
            for k in ("positions", "proto", "yaw", "up", "scale"):
                grass[k] = np.concatenate([grass[k], more[k]])
        stage('surround')

    bpy.ops.wm.usd_export(filepath=str(out), selected_objects_only=False, export_materials=True,
                          generate_preview_surface=True, export_textures=False, relative_paths=True,
                          export_uvmaps=True, export_normals=True, root_prim_path="/Trench")
    stage('export')
    finish(out, digs, a, grass, site.refs if site else [], site.simready if site else None,
           site.cameras if site else [], gravel)
    volumes = write_plan(out, a, digs, pipes, site, grid, fields, heap_f, cut_f)
    sizes = np.bincount(face_layer, minlength=len(ORDER))
    return {"faces": len(me.polygons), "runs": len(digs), "length": round(run_length, 2), "voxel": round(voxel, 4),
            "site_m": [round(float(v), 1) for v in hi - lo], "width": a.width, "depth": a.depth,
            "pipes": [{k: v for k, v in p.items() if k != "path"} for p in pipes],
            "props": site.summary() if site else {}, "volumes_m3": volumes,
            "materials": {LAYERS[k][0]: f"{100 * c / sizes.sum():.0f}%" for k, c in zip(ORDER, sizes)}}


GRIME_LEVELS = 1            # site-worn looks per kit model: each one is another copy of its geometry on the GPU
TEX_HASHES = Path.home() / ".cache" / "trenchgen" / "texture_hashes.json"
MDL_TEXTURE = re.compile(r'(\w+)\s*:\s*texture_2d\(\s*"([^"]+)"\s*,\s*::tex::(gamma_\w+)\s*\)')
_same = {"hashes": None, "first": {}}


def same_texture(path):
    """The first file seen this build with exactly the same bytes as path. SimReady variants each
    ship their own copies of shared 4K maps, and the renderer loads every distinct path again."""
    import hashlib
    if _same["hashes"] is None:
        _same["hashes"] = json.loads(TEX_HASHES.read_text()) if TEX_HASHES.exists() else {}
    p = Path(path)
    st = p.stat()
    key = f"{p}:{st.st_size}:{int(st.st_mtime)}"
    h = _same["hashes"].get(key)
    if h is None:
        h = _same["hashes"][key] = hashlib.md5(p.read_bytes()).hexdigest()
        TEX_HASHES.parent.mkdir(parents=True, exist_ok=True)
        TEX_HASHES.write_text(json.dumps(_same["hashes"]))
    return _same["first"].setdefault(h, str(p))


def share_textures(sh):
    """Point an MDL shader's built-in textures (its module's parameter defaults) at shared files,
    as USD inputs: the same images at full size, loaded once."""
    from pxr import Sdf
    mdl = sh.GetSourceAsset("mdl")
    if not mdl or not mdl.resolvedPath or not mdl.resolvedPath.endswith(".mdl"):
        return
    src = Path(mdl.resolvedPath)
    for name, rel, gamma in MDL_TEXTURE.findall(src.read_text(errors="ignore")):
        f = (src.parent / rel).resolve()
        inp = sh.GetInput(name)
        if inp and isinstance(inp.Get(), Sdf.AssetPath) and inp.Get().resolvedPath:   # the asset set its own
            f = Path(inp.Get().resolvedPath)
        if not f.exists():
            continue
        inp = sh.CreateInput(name, Sdf.ValueTypeNames.Asset)
        inp.Set(Sdf.AssetPath(same_texture(f)))
        inp.GetAttr().SetColorSpace("sRGB" if gamma == "gamma_srgb" else "raw")


def kit_prototype(out, simready, asset, g):
    """props/<asset>_<level>.usda beside the build: the SimReady model, site-worn by g (duller,
    rougher), its own file, made once a build. Copies on site reference it as instances, so USD
    shares one prototype among them and nothing of it is left standing in the scene itself."""
    from pxr import Gf, Sdf, Usd, UsdShade
    rel = f"./props/{asset}_{round(g * 100)}.usda"
    path = out.parent / rel
    if str(path) in _protos_made:
        return rel
    st, proto = eu.new_stage(path, "/Prop", kind=None, doc=f"{asset} from the SimReady pack, site-worn by {g:.2f} (trenchgen).")
    layer = st.GetRootLayer()
    proto.GetReferences().AddReference(str(Path(simready) / asset / f"{asset}.usd"), "/RootNode")
    every = Usd.PrimAllPrimsPredicate
    todo = [proto]
    while todo:                                          # its own materials: nothing inside left instanced
        p = todo.pop()
        if p.IsInstanceable():
            p.SetInstanceable(False)
        todo += p.GetFilteredChildren(every)
    for p in Usd.PrimRange(proto, every):
        if not p.IsA(UsdShade.Shader):
            continue
        sh = UsdShade.Shader(p)
        share_textures(sh)
        tint = sh.GetInput("diffuse_tint")
        cur = Gf.Vec3f(tint.Get()) if tint and tint.Get() is not None else Gf.Vec3f(1, 1, 1)
        sh.CreateInput("diffuse_tint", Sdf.ValueTypeNames.Color3f).Set(cur * (1 - 0.25 * g))
        sh.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(0.6 + 0.35 * g)
    layer.Save()
    _protos_made.add(str(path))
    return rel


#: The prop files kit_prototype has written this build.
_protos_made: set[str] = set()


def finish(out: Path, digs, a, grass=None, refs=(), simready=None, cameras=(), gravel=None):
    """Units, kind, lidar tags per material, the outline; Blender's leftovers removed."""
    from pxr import Usd, UsdGeom, UsdShade
    st = Usd.Stage.Open(str(out))
    eu.set_units(st)
    root = st.GetPrimAtPath("/Trench")
    st.SetDefaultPrim(root)
    Usd.ModelAPI(root).SetKind(eu.stage.KINDS["component"])
    root.SetDocumentation("Procedural pipe trench (trenchgen). Origin: ground level, "
                          + ("centre of the drawing." if a.image else "middle of the centre line."))
    root.SetCustomDataByKey("trenchgen", json.dumps({k: v for k, v in vars(a).items() if k != "out"}))
    lidar = {v[0]: (v[1], "none") for v in LAYERS.values()} | {
        role + "".join(w.capitalize() for w in kind.split("_")): (v[1], "none")
        for kind, v in PIPES.items() for role in ("Pipe", "Laid", "Crossing", "Fitting")} | {
        name: (v[3], v[4]) for name, v in props.PROP_MATS.items()} | {
        name: props.PROP_MATS[s["base"]][3:5] for name, s in props.SURFACES.items()} | {
        "Surround": ("leaf_grass", "none")}
    for p in st.Traverse():
        if p.IsA(UsdShade.Material) and p.GetName() == "Water" and Path(props.WATER_MDL[0]).exists():
            mdl_material(st, str(p.GetPath()), props.WATER_MDL[0], sub_id=props.WATER_MDL[1], all_outputs=True)
        if p.IsA(UsdShade.Material) and p.GetName().startswith("BarrierTape"):
            translucent_tape(st, p, out)
        if p.IsA(UsdShade.Material) and p.GetName() in lidar:
            eu.nonvisual(p, *lidar[p.GetName()])
        if p.IsA(UsdGeom.Mesh) and p.GetName().startswith("BarrierTape"):
            UsdGeom.Mesh(p).CreateDoubleSidedAttr(True)        # one sheet, seen from both sides
        if p.IsA(UsdGeom.Mesh):
            for name in ("primvars:sharp_face", "primvars:displayColor", "primvars:displayOpacity"):
                if p.HasProperty(name):
                    p.RemoveProperty(name)
    ground_mdl(st, out)
    ols = [d.outline() for d in digs]
    eu.custom(root, "trench:outlinePoints", np.concatenate(ols))
    eu.custom(root, "trench:outlineCounts", np.array([len(ol) for ol in ols]))
    eu.custom(root, "trench:cutsTerrain", True)
    looks = Looks(st, "/Trench/_materials", out_dir=out.parent)
    if grass is not None:
        g = grass
        egrass.write_grass(st, "/Trench/Grass/Tufts", looks, out.parent, g["positions"], g["up"], g["yaw"], g["scale"],
                           g["proto"], seed=a.seed, lean=1.0, tint=a.grass_tint, tufts=egrass.TUFTS[:6])
    if gravel is not None:
        g = gravel
        estones.write_gravel(st, "/Trench/Gravel/Stones", looks, g["positions"], g["up"], g["yaw"], g["scale"],
                             shapes=GRAVEL_SHAPES, size=GRAVEL_SIZE, colours=GRAVEL_COLS, seed=g["seed"] + 5,
                             proto=g["proto"])
    # SimReady props, referenced from the pack (their own materials, semantics and lidar names)
    # and model files (props.MODEL_LENGTH), fitted to size, Z up, standing on their spot, tilted to the surface
    counts = {}
    rng = np.random.default_rng(a.seed + 23)
    for asset, x, y, z, yaw, *up in refs:
        is_file = asset.endswith((".usd", ".usda", ".usdc", ".usdz"))
        if is_file and not Path(asset).exists():
            continue
        if not is_file and simready is None:
            continue
        stem_ = Path(asset).stem if is_file else asset
        counts[stem_] = counts.get(stem_, 0) + 1
        name = "".join(w.capitalize() for w in stem_.replace("-", "_").split("_")) + str(counts[stem_])
        if is_file:
            eu.reference_fitted(st, f"/Trench/Site/{name}", asset, props.MODEL_LENGTH[asset], xyz=(x, y, z),
                                yaw=math.radians(yaw), up=up[0] if up else None)
            continue
        prim = UsdGeom.Xform.Define(st, f"/Trench/Site/{name}")
        eu.place(prim.GetPrim(), (x, y, z), math.radians(yaw), up=up[0] if up else None)
        if not is_file:
            lo, hi = props.GRIME.get(layout.KIT_KIND.get(asset), (0.0, 0.0))
            g = lo + (hi - lo) * (rng.integers(GRIME_LEVELS) + 0.5) / GRIME_LEVELS
            prim.GetPrim().GetReferences().AddReference(kit_prototype(out, simready, asset, g))
            prim.GetPrim().SetInstanceable(True)
    # preview cameras framing each thing on site (props.Site.views); render them all with preview.py
    for name, eye, target in cameras:
        eu.look_at(st, f"/Trench/Cameras/{name}", eye, target, focal=props.CAM_FOCAL, aperture=props.CAM_APERTURE,
                   clip=(0.05, 1000.0))
    st.GetRootLayer().Save()


def write_plan(out, a, digs, pipes, site, grid, fields, heap_f, cut_f):
    """<asset dir>/plan.json (+ heap.npy) for debug_plan.py. Returns the dug and heaped volumes."""
    D = layout.plan_dict(a, digs, pipes, site, grid, fields, heap_f, cut_f)
    (out.parent / "plan.json").write_text(json.dumps(D))
    np.save(out.parent / "heap.npy", heap_f.reshape(grid.ny, grid.nx).astype(np.float32))
    return D["volumes"]


def load_rgba(path):
    """A drawing as float RGBA, rows bottom to top (Blender has no Pillow)."""
    im = bpy.data.images.load(str(Path(path).resolve()))
    px = np.empty(im.size[0] * im.size[1] * im.channels, np.float32)
    im.pixels.foreach_get(px)
    return px.reshape(im.size[1], im.size[0], im.channels)


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = options.parser().parse_args(argv)
    if not args.out:
        sys.exit("make_trench.py: --out is required")
    TIMING = args.timing
    info = build(options.finish(args))
    stage("finish")
    print("TRENCH", json.dumps(info))
