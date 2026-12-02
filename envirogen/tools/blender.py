"""Hand work to headless Blender (remeshing, voxel snow, booleans, Cycles bakes) and take back a USD
layer, with materials bound by name. Generalised from forestgen's `blender.Handoff`.

The build side (this module, plain Python):

    job = BlenderJob(run / "blender")
    job.mesh("Terrain", ground_mesh, material="/World/Looks/Ground", group="Ground")
    job.meta["seed"] = 3
    layer = job.run(MY_SCRIPT, run / "features.usdc")        # Blender writes it; we bind materials
    # or job.start(...), other work while Blender runs, then layer = job.wait()

The Blender side (`MY_SCRIPT`, run by Blender's own Python) uses `envirogen.tools.blender_side`:

    from envirogen.tools import blender_side as bs
    job = bs.Job.from_argv()                  # job.meta, job.arrays, job.meshes()
    for name, info, mesh in job.meshes():
        ob = bs.mesh_object(name, mesh, smooth=info.get("smooth", True))
    job.measured["something"] = 1.0           # comes back as BlenderJob.measured
    job.export(root="/World")
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .. import config
from ..meshdata import MeshData
from ..run import plain

REPO = Path(__file__).resolve().parents[2]


def available() -> bool:
    return config.have("blender")


#: How many of Blender's latest results `cache` keeps (each can be hundreds of MB).
KEEP = 4


def _caching() -> bool:
    return os.environ.get("ENVIROGEN_BLENDER_CACHE", "1") != "0"


def _cache_dir(key: str) -> Path:
    return config.path("cache") / "blender" / key


def _keep(d: Path, files: list[Path]) -> None:
    """Keep `files` under `d` (whole or not at all), and only the KEEP used latest of such folders."""
    tmp = d.with_name(d.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for f in files:
        if f.exists():
            shutil.copyfile(f, tmp / f.name)
    shutil.rmtree(d, ignore_errors=True)
    tmp.rename(d)
    kept = sorted((p for p in d.parent.iterdir() if p.is_dir() and not p.name.endswith(".tmp")),
                  key=lambda p: p.stat().st_mtime, reverse=True)  # fmt: skip
    for old in kept[KEEP:]:
        shutil.rmtree(old, ignore_errors=True)


class BlenderJob:
    def __init__(self, folder: str | Path | None = None):
        #: Where job.json, job.npz and measured.json go (may be given to `run` instead).
        self.folder = Path(folder) if folder is not None else None
        self.meta: dict = {}
        self.arrays: dict[str, np.ndarray] = {}
        self.parts: list[dict] = []
        #: Material path for each object name Blender writes (or a regex prefix: "Snow.*").
        self.materials: dict[str, str] = {}
        #: Mesh names (or regexes: "Glass_.*") Blender writes that are seen from both sides.
        self.double_sided: set[str] = set()
        self.measured: dict = {}
        #: Material paths the build has made (e.g. ``{str(m.GetPath()) for m in looks.made.values()}``):
        #: when given, binding fails on any mesh whose material is not among them.
        self.known_materials: set[str] | None = None

    def mesh(self, name: str, mesh: MeshData, *, material: str | None = None, group: str = "", smooth: bool = True,
             double_sided: bool = False, **info) -> None:  # fmt: skip
        """A mesh for Blender to work on (stored as <name>_pts, _counts, _idx, _st)."""
        self.arrays[f"{name}_pts"] = np.asarray(mesh.points, np.float32)
        self.arrays[f"{name}_counts"] = np.asarray(mesh.counts, np.int32)
        self.arrays[f"{name}_idx"] = np.asarray(mesh.indices, np.int32)
        if mesh.st is not None:
            self.arrays[f"{name}_st"] = np.asarray(mesh.st, np.float32)
        self.parts.append({"name": name, "group": group, "smooth": smooth, **info})
        if material:
            self.materials[name] = material
        if double_sided:
            self.double_sided.add(name)

    def run(self, script: str | Path, out: str | Path, *, folder: str | Path | None = None, blender: str | Path | None = None,
            timeout: float | None = None, echo: str = "", bind: bool = True, cache: bool = False,
            code: tuple = ()) -> Path:  # fmt: skip
        """Run `script` in headless Blender (factory settings) on this job; it writes `out`. Lines it
        prints starting with `echo` (default the script's name and a colon) are passed on. Raises
        SystemExit with the tail of Blender's output if it fails. With `cache`, a job the same as one
        Blender did lately (its parts, arrays and meta; the script, `code` (other files the script
        reads), envirogen's Blender side and the Blender) takes back what it wrote then, in a moment."""
        self.start(script, out, folder=folder, blender=blender, echo=echo, cache=cache, code=code)
        return self.wait(timeout=timeout, bind=bind)

    def start(self, script: str | Path, out: str | Path, *, folder: str | Path | None = None,
              blender: str | Path | None = None, echo: str = "", cache: bool = False, code: tuple = ()) -> None:  # fmt: skip
        """`run`, without waiting: Blender works on the job while the caller does other things; then
        `wait`. Its output goes to blender.log in the job's folder (read at `wait`)."""
        if folder is not None:
            self.folder = Path(folder)
        if self.folder is None:
            raise ValueError("BlenderJob: no folder for the job (give one to BlenderJob or run)")
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / "job.json").write_text(json.dumps({**self.meta, "parts": self.parts}, default=plain))
        np.savez(self.folder / "job.npz", **self.arrays)
        self._out = Path(out).resolve()
        self._script = script
        exe = Path(blender) if blender else config.need("blender")
        self._echo = echo or f"{Path(script).stem}:"
        self._t0 = time.time()
        self._kept = _cache_dir(self._key(script, exe, code)) if cache and _caching() else None
        if self._kept is not None and (self._kept / self._out.name).exists():  # the same job as before
            shutil.copyfile(self._kept / self._out.name, self._out)
            if (self._kept / "measured.json").exists():
                shutil.copyfile(self._kept / "measured.json", self.folder / "measured.json")
            self._kept.touch()  # kept longest: used lately
            self._proc = None
            return
        env = dict(
            os.environ, PYTHONPATH=os.pathsep.join([str(REPO), os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep)
        )
        self._log = open(self.folder / "blender.log", "w+")
        self._proc = subprocess.Popen(
            # --python-use-system-env: Blender's Python ignores PYTHONPATH (envirogen's path) without it.
            # --python-exit-code: without it Blender exits 0 when the script raises.
            [str(exe), "-b", "--factory-startup", "--python-use-system-env", "--python-exit-code", "1", "-P", str(script), "--",
             str(self.folder.resolve()), str(self._out)],
            stdout=self._log, stderr=subprocess.STDOUT, text=True, env=env,
        )  # fmt: skip

    def cancel(self) -> None:
        """Stop the Blender `start`ed, if it is still running."""
        if getattr(self, "_proc", None) is not None and self._proc.poll() is None:
            self._proc.kill()
            self._proc.wait()

    def wait(self, *, timeout: float | None = None, bind: bool = True) -> Path:
        """Wait for the Blender `start`ed; returns the layer it wrote, materials bound (unless not `bind`)."""
        if self._proc is None:  # taken from the cache
            print(f"blender: the same job as before: what it wrote then ({time.time() - self._t0:.1f} s)",
                  file=sys.stderr, flush=True)  # fmt: skip
            return self._finish(bind)
        try:
            code = self._proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            raise
        self._log.seek(0)
        output = self._log.read()
        self._log.close()
        for line in output.splitlines():
            if line.startswith(self._echo):
                print(f"blender: {line[len(self._echo) :].strip()}", file=sys.stderr, flush=True)
        out = self._out
        if code != 0 or not out.exists():
            tail = "\n".join(output.splitlines()[-30:])
            raise SystemExit(f"Blender failed ({code}) on {self._script}:\n{tail}")
        print(f"blender: done ({time.time() - self._t0:.0f} s)", file=sys.stderr, flush=True)
        if self._kept is not None:  # kept as Blender wrote it, before binding changes it
            _keep(self._kept, [out, self.folder / "measured.json"])
        return self._finish(bind)

    def _finish(self, bind: bool) -> Path:
        out = self._out
        if (self.folder / "measured.json").exists():
            self.measured = json.loads((self.folder / "measured.json").read_text())
        if bind:
            self.bind(out)
        return out

    def _key(self, script, exe: Path, code) -> str:
        """What Blender's output depends on, as a hash: the job, the scripts it runs, the Blender."""
        h = hashlib.sha1()
        h.update(json.dumps({**self.meta, "parts": self.parts}, default=plain, sort_keys=True).encode())
        for name in sorted(self.arrays):
            a = np.ascontiguousarray(self.arrays[name])
            h.update(f"{name}:{a.dtype}:{a.shape}".encode())
            h.update(a.tobytes())
        for f in (script, Path(__file__).with_name("blender_side.py"), *code):
            h.update(Path(f).read_bytes())
        h.update(str(Path(exe).resolve()).encode())
        return h.hexdigest()[:20]

    @staticmethod
    def _matches(name: str, keys) -> bool:
        base = re.sub(r"[._]\d{3}$", "", name)
        return any(k in (name, base) or (any(c in k for c in ".*^$[") and re.fullmatch(k, name)) for k in keys)

    def material_for(self, name: str) -> str | None:
        """The material for a mesh Blender wrote: by its name, its name less Blender's .001-style
        suffix, or the first regex key that matches."""
        base = re.sub(r"[._]\d{3}$", "", name)
        for key in (name, base, name.split("_")[0]):
            if key in self.materials:
                return self.materials[key]
        for key, path in self.materials.items():
            if any(c in key for c in ".*^$[") and re.fullmatch(key, name):
                return path
        return None

    def bind(self, file: str | Path) -> None:
        """Bind each mesh in Blender's file to its material (by name, see material_for)."""
        from pxr import Sdf, Usd, UsdGeom, UsdShade

        layer = Sdf.Layer.FindOrOpen(str(file))
        stage = Usd.Stage.Open(layer)
        unknown: set[str] = set()
        for prim in stage.Traverse():
            if not prim.IsA(UsdGeom.Mesh):
                continue
            name = prim.GetName()
            if self._matches(name, self.double_sided):
                UsdGeom.Mesh(prim).CreateDoubleSidedAttr(True)
            path = self.material_for(name)
            if path and self.known_materials is not None and path not in self.known_materials:
                unknown.add(f"{name} -> {path}")
                continue
            if path:
                UsdShade.MaterialBindingAPI.Apply(prim)
                prim.CreateRelationship("material:binding").SetTargets([Sdf.Path(path)])
        layer.Save()
        if unknown:
            # forestgen bound its chapel's dressings to /Forest/Looks/ChurchDressing, a material that
            # was never made (it is ChurchDressings): they rendered with no material at all.
            raise ValueError(f"meshes from Blender named for materials the build does not make: {sorted(unknown)}")
