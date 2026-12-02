"""Helpers for scripts that run inside Blender (bpy), started by `envirogen.tools.blender.BlenderJob`.

Imports only numpy at module level; bpy is imported in the functions, so this file can be read
(and its pure parts tested) outside Blender.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def log(msg: str, prefix: str | None = None) -> None:
    """A line BlenderJob.run passes on (it echoes lines starting with the script's name and a colon)."""
    if prefix is None:
        prefix = Path(sys.argv[sys.argv.index("-P") + 1]).stem if "-P" in sys.argv else "blender"
    print(f"{prefix}: {msg}", flush=True)


class Job:
    def __init__(self, folder: Path, out: Path):
        self.folder, self.out = Path(folder), Path(out)
        self.meta = json.loads((self.folder / "job.json").read_text())
        self.arrays = dict(np.load(self.folder / "job.npz"))
        self.measured: dict = {}

    @classmethod
    def from_argv(cls) -> Job:
        argv = sys.argv[sys.argv.index("--") + 1 :]
        return cls(Path(argv[0]), Path(argv[1]))

    def meshes(self):
        """(name, part info, (points, counts, indices, st or None)) for each mesh handed over."""
        for part in self.meta.get("parts", []):
            n = part["name"]
            a = self.arrays
            yield n, part, (a[f"{n}_pts"], a[f"{n}_counts"], a[f"{n}_idx"], a.get(f"{n}_st"))

    def export(self, root: str = "/World", **kw) -> Path:
        """Write measured.json and the scene as USD to the job's output (meshes, UVs, normals; no
        materials, lights or cameras: the build binds its own materials)."""
        import bpy

        (self.folder / "measured.json").write_text(json.dumps(self.measured))
        opts = dict(selected_objects_only=False, export_materials=False, export_uvmaps=True, rename_uvmaps=True,
                    export_normals=True, root_prim_path=root, export_lights=False, export_cameras=False,
                    evaluation_mode="RENDER")  # fmt: skip
        opts.update(kw)
        bpy.ops.wm.usd_export(filepath=str(self.out), **opts)
        return self.out


def mesh_object(name: str, arrays, *, parent=None, smooth: bool = True, collection=None):
    """A Blender object from (points [n, 3], face sizes, indices, st per point or per face corner)."""
    import bpy

    pts, counts, idx, st = (list(arrays) + [None])[:4]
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
    (collection or bpy.context.scene.collection).objects.link(ob)
    ob.parent = parent
    return ob


def mesh_arrays(ob, world: bool = True):
    """An object's mesh as arrays: points (world space by default), face sizes, indices."""
    me = ob.data
    pts = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", pts)
    pts = pts.reshape(-1, 3)
    if world:
        m = np.array(ob.matrix_world)
        pts = pts @ m[:3, :3].T + m[:3, 3]
    counts = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_total", counts)
    idx = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", idx)
    return pts, counts, idx


def apply_modifiers(ob) -> None:
    """Bake an object's modifiers into its mesh."""
    import bpy

    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    old = ob.data
    ob.modifiers.clear()
    ob.data = me
    bpy.data.meshes.remove(old)


def image_to_array(im) -> np.ndarray:
    """A Blender image's pixels as float [h, w, channels], top row first (Blender keeps bottom-up).
    trenchgen repeated this foreach_get + reshape + flip about seven times."""
    px = np.empty(im.size[0] * im.size[1] * im.channels, np.float32)
    im.pixels.foreach_get(px)
    return px.reshape(im.size[1], im.size[0], im.channels)[::-1]


def array_to_image(name: str, a: np.ndarray, path: str | Path | None = None, *, non_colour: bool = False):
    """A Blender image from float [h, w, 3|4] (top row first), saved to `path` if given (PNG or JPEG by suffix)."""
    import bpy

    a = np.asarray(a, np.float32)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, -1)
    if a.shape[2] == 3:
        a = np.concatenate([a, np.ones(a.shape[:2] + (1,), np.float32)], -1)
    h, w = a.shape[:2]
    im = bpy.data.images.new(name, w, h, alpha=True)
    im.pixels.foreach_set(a[::-1].ravel())
    if non_colour:
        im.colorspace_settings.name = "Non-Color"
    if path is not None:
        im.filepath_raw = str(path)
        im.file_format = "JPEG" if str(path).lower().endswith((".jpg", ".jpeg")) else "PNG"
        im.save()
    return im
