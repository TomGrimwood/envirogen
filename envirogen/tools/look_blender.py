"""Blender's side of `envirogen.tools.look`: open a USD scene and render its cameras.

    blender -b --factory-startup --python-exit-code 1 -P look_blender.py -- SCENE OUT_DIR SETTINGS_JSON

Reads the scene with Blender's USD importer (meshes, instancing, cameras, lights, and each
material's UsdPreviewSurface: the look every renderer has, not RTX's MDL), then renders each
camera named in the settings (all, if none) with Cycles to ``OUT_DIR/<camera>.png``, the
picture's shape the camera's film back's. Runs on Blender's own Python: no envirogen imports.

Settings for measuring lights (`look.fit_lights`): "only_lights" (names of the lights left on, the
rest off), "emission" (false: glowing surfaces dark), "blocks" ([across, down]: also save
``<camera>.npy``, the picture's linear RGB averaged over that grid of blocks, before exposure).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1 :]
scene_file, out_dir, settings = Path(argv[0]), Path(argv[1]), json.loads(argv[2])
out_dir.mkdir(parents=True, exist_ok=True)


def log(msg: str) -> None:
    print(f"look: {msg}", flush=True)


t0 = time.time()
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.usd_import(
    filepath=str(scene_file),
    import_cameras=True,
    import_lights=True,
    import_materials=True,
    import_usd_preview=True,
    mtl_purpose="MTL_FULL",
    support_scene_instancing=True,
    import_visible_only=True,
    import_proxy=False,
    import_guide=False,
    light_intensity_scale=float(settings.get("light_scale", 1.0)),
    create_world_material=False,
)
log(f"read {scene_file.name} in {time.time() - t0:.1f} s")

sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.samples = int(settings.get("samples", 64))
sc.cycles.use_denoising = True
sc.cycles.max_bounces = 6
prefs = bpy.context.preferences.addons["cycles"].preferences
for kind in ("OPTIX", "CUDA"):
    try:
        prefs.compute_device_type = kind
        prefs.get_devices()
        if any(d.type == kind for d in prefs.devices):
            for d in prefs.devices:
                d.use = d.type == kind
            sc.cycles.device = "GPU"
            break
    except TypeError:
        continue
log(f"Cycles on {sc.cycles.device} ({prefs.compute_device_type})")
sc.view_settings.view_transform = "Standard"  # no tone mapping: linear light straight to sRGB
sc.view_settings.exposure = float(settings.get("exposure", 0.0))
world = bpy.data.worlds.new("Look")  # a dim grey surround, so nothing outside the scene lights it
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[1].default_value = float(settings.get("ambient", 0.05))
sc.world = world

only = settings.get("only_lights")
if only is not None:  # just these lights on
    for ob in sc.objects:
        mine = ob.name in only or (ob.parent is not None and ob.parent.name in only)  # a lamp's sides with it
        if ob.type == "LIGHT" and not mine:
            ob.data.energy = 0.0
if not settings.get("emission", True):  # glowing surfaces dark
    for mat in bpy.data.materials:
        for node in mat.node_tree.nodes if mat.use_nodes else ():
            if node.type == "BSDF_PRINCIPLED":
                node.inputs["Emission Strength"].default_value = 0.0
            elif node.type == "EMISSION":
                node.inputs["Strength"].default_value = 0.0
blocks = settings.get("blocks")

wanted = settings.get("cameras") or []
cameras = [ob for ob in sc.objects if ob.type == "CAMERA" and (not wanted or ob.name in wanted)]
width = int(settings.get("width", 1280))
for cam in sorted(cameras, key=lambda o: o.name):
    data = cam.data
    aspect = data.sensor_width / data.sensor_height if data.sensor_height else 16 / 9
    data.sensor_fit = "HORIZONTAL"
    sc.render.resolution_x, sc.render.resolution_y = width, round(width / aspect)
    sc.render.resolution_percentage = 100
    sc.camera = cam
    sc.render.filepath = str(out_dir / f"{cam.name}.png")
    t = time.time()
    bpy.ops.render.render(write_still=True)
    if blocks:  # linear light averaged over blocks: the render saved as EXR (before exposure) and read back
        fmt = sc.render.image_settings.file_format
        sc.render.image_settings.file_format = "OPEN_EXR"
        exr = out_dir / f"{cam.name}.exr"
        bpy.data.images["Render Result"].save_render(str(exr))
        sc.render.image_settings.file_format = fmt
        img = bpy.data.images.load(str(exr))
        h, w = img.size[1], img.size[0]
        px = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)[::-1, :, :3]
        bx, by = int(blocks[0]), int(blocks[1])
        px = px[: h - h % by, : w - w % bx]
        means = px.reshape(by, px.shape[0] // by, bx, px.shape[1] // bx, 3).mean(axis=(1, 3))
        np.save(out_dir / f"{cam.name}.npy", means)
    log(f"{cam.name}: {time.time() - t:.1f} s")
(out_dir / "look.json").write_text(json.dumps({"cameras": [c.name for c in cameras], "seconds": time.time() - t0}))
