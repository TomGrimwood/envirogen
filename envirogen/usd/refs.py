"""Referencing other files: their units, fitting a model to a size, placing a referenced prim."""

from __future__ import annotations

import math
from functools import cache
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom

from .stage import ensure_parent, layer_info


@cache
def units_of(file: str | Path) -> float:
    """A file's metersPerUnit (USD's fallback when it says nothing: 0.01, centimetres)."""
    return float(layer_info(Sdf.Layer.FindOrOpen(str(file)), "metersPerUnit", 0.01) or 0.01)


@cache
def up_axis_of(file: str | Path) -> str:
    return str(layer_info(Sdf.Layer.FindOrOpen(str(file)), "upAxis", "Y") or "Y")


def place(
    prim: Usd.Prim,
    xyz=(0.0, 0.0, 0.0),
    yaw: float = 0.0,
    scale: float | tuple = 1.0,
    *,
    up: tuple | np.ndarray | None = None,
    suffix: str = "placed",
) -> None:
    """Translate, tilt +Z onto `up` (optional), turn `yaw` radians about Z and scale, ahead of any
    transform the prim already has (e.g. one its referenced file gives it). forestgen's `_place`,
    with trenchgen's tilt onto the ground."""
    x = UsdGeom.Xformable(prim)
    theirs = list(x.GetXformOpOrderAttr().Get() or [])
    ops = []
    if any(float(v) for v in xyz):
        ops.append(x.AddTranslateOp(opSuffix=suffix))
        ops[-1].Set(Gf.Vec3d(*map(float, xyz)))
    if up is not None:
        q = Gf.Rotation(Gf.Vec3d(0, 0, 1), Gf.Vec3d(*map(float, up)).GetNormalized()).GetQuat()
        ops.append(x.AddOrientOp(opSuffix=suffix))
        ops[-1].Set(Gf.Quatf(q))
    if yaw:
        ops.append(x.AddRotateZOp(opSuffix=suffix))
        ops[-1].Set(math.degrees(float(yaw)))
    s = np.broadcast_to(np.asarray(scale, float), 3)
    if not np.allclose(s, 1.0):
        ops.append(x.AddScaleOp(opSuffix=suffix))
        ops[-1].Set(Gf.Vec3f(*s.tolist()))
    x.GetXformOpOrderAttr().Set([op.GetOpName() for op in ops] + theirs)


def reference(
    stage: Usd.Stage,
    path: str | Sdf.Path,
    file: str | Path,
    *,
    prim_path: str | None = None,
    xyz=(0.0, 0.0, 0.0),
    yaw: float = 0.0,
    scale: float | tuple = 1.0,
    up=None,
    in_metres: bool = True,
    instanceable: bool = True,
    attrs: dict | None = None,
) -> Usd.Prim:
    """An Xform at `path` referencing `file` (its default prim, or `prim_path`), placed with
    `place` (`scale` one number, or one per axis). With `in_metres`, the file's own units are scaled to the stage's, so a centimetre
    asset comes in at its real size. `attrs` are written as custom attributes (see stage.custom).
    `instanceable` unless the file holds curves (`has_curves`)."""
    from .stage import custom

    ensure_parent(stage, path)
    prim = UsdGeom.Xform.Define(stage, str(path)).GetPrim()
    if prim_path:
        prim.GetReferences().AddReference(str(file), prim_path)
    else:
        prim.GetReferences().AddReference(str(file))
    if in_metres:
        scale = np.asarray(scale, float) * units_of(str(file)) / UsdGeom.GetStageMetersPerUnit(stage)
    place(prim, xyz, yaw, scale, up=up)
    if instanceable and not has_curves(file):
        prim.SetInstanceable(True)
    for k, v in (attrs or {}).items():
        custom(prim, k, v)
    return prim


def bounds(file: str | Path, prim_path: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """World-aligned bounds of a file's default prim (or `prim_path`), in its own units and axes."""
    src = Usd.Stage.Open(str(file))
    prim = src.GetPrimAtPath(prim_path) if prim_path else (src.GetDefaultPrim() or src.GetPseudoRoot())
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(prim).ComputeAlignedRange()
    return np.array(box.GetMin()), np.array(box.GetMax())


def fit_model(file: str | Path, length: float) -> Gf.Matrix4d:
    """A transform taking a model file (any units, Y or Z up) to its longest side `length` along x,
    Z up, centred over the origin and standing on it. From trenchgen's `props.fit_model`. Measured
    once per (file, length) in a process: a site places the same model many times."""
    return Gf.Matrix4d(_fit_model(str(file), float(length)))


@cache
def _fit_model(file: str, length: float) -> Gf.Matrix4d:
    src = Usd.Stage.Open(str(file))
    box = (
        UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
        .ComputeWorldBound(src.GetDefaultPrim() or src.GetPseudoRoot())
        .ComputeAlignedRange()
    )
    M = Gf.Matrix4d(1.0)
    if UsdGeom.GetStageUpAxis(src) == UsdGeom.Tokens.y:
        M = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), 90))
    corners = [M.Transform(box.GetCorner(k)) for k in range(8)]
    lo = Gf.Vec3d(*(min(c[i] for c in corners) for i in range(3)))
    hi = Gf.Vec3d(*(max(c[i] for c in corners) for i in range(3)))
    if hi[1] - lo[1] > hi[0] - lo[0]:  # longest side along x
        M = M * Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), 90))
        lo, hi = Gf.Vec3d(-hi[1], lo[0], lo[2]), Gf.Vec3d(-lo[1], hi[0], hi[2])
    size = hi - lo
    s = length / max(size[0], size[1], size[2])
    centre = Gf.Vec3d((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2])
    return M * Gf.Matrix4d().SetTranslate(-centre) * Gf.Matrix4d().SetScale(s)


def reference_fitted(
    stage: Usd.Stage, path: str | Sdf.Path, file: str | Path, length: float, *, xyz=(0, 0, 0), yaw: float = 0.0,
    up=None, instanceable: bool = True,
) -> Usd.Prim:  # fmt: skip
    """A model file brought in at `length` metres long, standing on `xyz`: an Xform placed there and
    a `Model` child referencing the file, fitted (fit_model)."""
    ensure_parent(stage, path)
    outer = UsdGeom.Xform.Define(stage, str(path)).GetPrim()
    place(outer, xyz, yaw, up=up)
    model = UsdGeom.Xform.Define(stage, f"{path}/Model")
    model.GetPrim().GetReferences().AddReference(str(file))
    model.AddTransformOp().Set(fit_model(file, length))
    if instanceable and not has_curves(file):
        model.GetPrim().SetInstanceable(True)
    return outer


def has_curves(file: str | Path) -> bool:
    """Whether a file holds any BasisCurves (SimReady assets' hidden grasp markers are some): Kit
    (Isaac Sim 6.2, its stage windows) aborts opening a stage where curves are inside an instance
    ("Used null prim"), so a file with them is referenced without instancing. Looked at once a file."""
    return _has_curves(str(Path(file).resolve()))


@cache
def _has_curves(file: str) -> bool:
    src = Usd.Stage.Open(file)
    return any(p.IsA(UsdGeom.BasisCurves) for p in Usd.PrimRange(src.GetPseudoRoot(), Usd.TraverseInstanceProxies()))
