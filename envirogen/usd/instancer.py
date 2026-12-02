"""PointInstancers from numpy arrays, with mesh or referenced prototypes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pxr import Sdf, Usd, UsdGeom, Vt

from ..meshdata import MeshData
from . import quat
from .mesh import write_mesh
from .refs import place, units_of
from .stage import ensure_parent


def prototypes_root(stage: Usd.Stage, instancer_path: str) -> str:
    """`<instancer>/Prototypes`, a Scope (not drawn by itself), defined if missing."""
    path = f"{instancer_path}/Prototypes"
    if not stage.GetPrimAtPath(path):
        ensure_parent(stage, instancer_path)
        stage.DefinePrim(path, "Scope")
    return path


def mesh_prototype(stage: Usd.Stage, instancer_path: str, name: str, mesh: MeshData, **write_kw) -> Sdf.Path:
    """A mesh prototype under the instancer's Prototypes (write_kw as write_mesh: material, double_sided)."""
    return write_mesh(stage, f"{prototypes_root(stage, instancer_path)}/{name}", mesh, **write_kw).GetPath()


def reference_prototype(
    stage: Usd.Stage, instancer_path: str, name: str, file: str | Path, *, prim_path: str | None = None,
    scale: float = 1.0, in_metres: bool = True,
) -> Sdf.Path:  # fmt: skip
    """A prototype referencing another file, scaled from its units to the stage's (forestgen's ferns,
    clumps and stones)."""
    p = UsdGeom.Xform.Define(stage, f"{prototypes_root(stage, instancer_path)}/{name}").GetPrim()
    if prim_path:
        p.GetReferences().AddReference(str(file), prim_path)
    else:
        p.GetReferences().AddReference(str(file))
    if in_metres:
        scale = scale * units_of(str(file)) / UsdGeom.GetStageMetersPerUnit(stage)
    place(p, scale=scale)
    return p.GetPath()


def copied_prototype(stage: Usd.Stage, instancer_path: str, name: str, file: str | Path, prim_path: str) -> Sdf.Path:
    """A prototype copied into the stage's edit layer from another file's prim (Sdf.CopySpec), not
    referenced. Isaac Sim 6.2's Fabric renderer drew nothing for an instancer whose prototypes
    referenced named prims in Blender's pieces.usdc ("invalid protoIndex ... numPrototypes=0"),
    though forestgen's prototypes referencing NVIDIA files' default prims draw fine; and bindings
    inside a referenced prototype to the scene's own materials are dropped as out of scope. A copy
    has neither problem, and the prototype still exists once."""
    root = prototypes_root(stage, instancer_path)
    dst = Sdf.Path(f"{root}/{name}")
    src = Sdf.Layer.FindOrOpen(str(file))
    layer = stage.GetEditTarget().GetLayer()
    Sdf.CreatePrimInLayer(layer, dst)
    if not Sdf.CopySpec(src, Sdf.Path(prim_path), layer, dst):
        raise ValueError(f"could not copy {prim_path} from {file}")
    return dst


def write_instancer(
    stage: Usd.Stage,
    path: str,
    prototypes: list[Sdf.Path | str],
    positions: np.ndarray,
    *,
    orientations: np.ndarray | None = None,
    scales: np.ndarray | float | None = None,
    proto_indices: np.ndarray | None = None,
    doc: str | None = None,
) -> UsdGeom.PointInstancer:
    """A PointInstancer at `path`.

    positions [n, 3]; orientations [n, 4] quaternions in Vt's layout (see `quat`: e.g.
    ``quat.on_slope(normals, yaw)``); scales a number, [n] uniform or [n, 3]; proto_indices [n]
    (default all 0). Every array goes in through ``Vt.*FromNumpy``, never a Python list."""
    ensure_parent(stage, path)
    inst = UsdGeom.PointInstancer.Define(stage, path)
    pos = np.ascontiguousarray(np.asarray(positions, float).reshape(-1, 3), np.float32)
    n = len(pos)
    inst.CreatePrototypesRel().SetTargets([Sdf.Path(str(p)) for p in prototypes])
    inst.CreatePositionsAttr(Vt.Vec3fArray.FromNumpy(pos))
    idx = np.zeros(n, np.int32) if proto_indices is None else np.asarray(proto_indices, np.int32)
    if len(idx) != n:
        raise ValueError(f"{len(idx)} proto indices for {n} positions")
    if n and (idx.min() < 0 or idx.max() >= len(prototypes)):
        raise ValueError(f"proto indices {idx.min()}..{idx.max()} for {len(prototypes)} prototypes")
    inst.CreateProtoIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(idx)))
    if orientations is not None:
        q = np.asarray(orientations, float).reshape(-1, 4)
        if len(q) != n:
            raise ValueError(f"{len(q)} orientations for {n} positions")
        inst.CreateOrientationsAttr(quat.to_vt(q))
    if scales is not None:
        s = np.asarray(scales, float)
        s = np.broadcast_to(s.reshape(-1, 1) if s.ndim == 1 else s, (n, 3)) if s.ndim < 2 else s
        inst.CreateScalesAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(s, np.float32)))
    if doc is None:
        doc = f"{n} instances of {len(prototypes)} prototypes."
    inst.GetPrim().SetDocumentation(doc)
    return inst
