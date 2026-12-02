"""Stages and layers: new files Z up in metres, layer stacks, safe saving, custom attributes."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from pxr import Gf, Kind, Sdf, Usd, UsdGeom, Vt

KINDS = {
    "assembly": Kind.Tokens.assembly,
    "component": Kind.Tokens.component,
    "group": Kind.Tokens.group,
    "subcomponent": Kind.Tokens.subcomponent,
}


def new_layer(path: str | Path) -> Sdf.Layer:
    """A new, empty layer at `path` (.usda/.usdc/.usd), replacing any file there. A layer already
    open in this process is cleared rather than created again (USD refuses to)."""
    path = str(path)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    layer = Sdf.Layer.Find(path)
    if layer is None and os.path.exists(path):
        layer = Sdf.Layer.FindOrOpen(path)
    if layer is not None:
        layer.Clear()
        return layer
    return Sdf.Layer.CreateNew(path)


def layer_info(layer: Sdf.Layer, key: str, default=None):
    """A layer's metadata (metersPerUnit, upAxis, defaultPrim...), or `default` if not authored.

    Asks HasInfo first: with usd-core 26.11, ``pseudoRoot.GetInfo("metersPerUnit")`` can raise a
    Boost.Python ArgumentError ("did not match C++ signature ... TfToken") after other USD work in
    the process (forestgen's build hit it in `_unit` on an NVIDIA rock), and HasInfo first avoids it."""
    pr = layer.pseudoRoot
    return pr.GetInfo(key) if pr.HasInfo(key) else default


def set_units(target: Usd.Stage | Sdf.Layer, mpu: float = 1.0, up: str = "Z") -> None:
    """metersPerUnit and upAxis on a stage or layer."""
    if isinstance(target, Usd.Stage):
        UsdGeom.SetStageMetersPerUnit(target, mpu)
        UsdGeom.SetStageUpAxis(target, UsdGeom.Tokens.z if up.upper() == "Z" else UsdGeom.Tokens.y)
    else:
        target.pseudoRoot.SetInfo("metersPerUnit", float(mpu))
        target.pseudoRoot.SetInfo("upAxis", up.upper())


def new_stage(
    path: str | Path,
    root: str = "/World",
    *,
    kind: str | None = "assembly",
    mpu: float = 1.0,
    up: str = "Z",
    doc: str | None = None,
    root_type: str = "Xform",
) -> tuple[Usd.Stage, Usd.Prim]:
    """A new stage at `path`, Z up in metres by default, with `root` as its default prim of `kind`.
    Returns the stage and the root prim. Save with `stage.Save()` or `save_atomic(stage)`."""
    layer = new_layer(path)
    stage = Usd.Stage.Open(layer)
    set_units(stage, mpu, up)
    prim = stage.DefinePrim(root, root_type)
    stage.SetDefaultPrim(prim)
    if kind:
        Usd.ModelAPI(prim).SetKind(KINDS[kind])
    if doc:
        layer.documentation = doc
    return stage, prim


def layer_stack(
    path: str | Path,
    sublayers: list[str],
    *,
    default_prim: str | None = None,
    like: str | Path | None = None,
    mpu: float | None = None,
    up: str | None = None,
    custom: dict | None = None,
    doc: str | None = None,
) -> Sdf.Layer:
    """A layer at `path` that is only sublayers (strongest first) plus metadata.

    Units and default prim come from `like` (default: the first sublayer that exists) unless given.
    For a scene's root file (forestgen's Forest.usda over season, sky, forest, features) and for
    wrapper files that edit someone else's asset (pruned trees, snowy rocks, hidden prims)."""
    layer = new_layer(path)
    layer.subLayerPaths = [str(s) for s in sublayers]
    src = None
    if like is not None:
        src = Sdf.Layer.FindOrOpen(str(like))
    else:
        base = Path(path).parent
        for s in sublayers:
            f = Path(s) if Path(s).is_absolute() else base / s
            if f.exists():
                src = Sdf.Layer.FindOrOpen(str(f))
                break
    if src is not None:
        default_prim = default_prim or src.defaultPrim
        mpu = mpu if mpu is not None else layer_info(src, "metersPerUnit")
        up = up or layer_info(src, "upAxis")
    if default_prim:
        layer.defaultPrim = default_prim
    layer.pseudoRoot.SetInfo("metersPerUnit", float(mpu if mpu is not None else 1.0))
    layer.pseudoRoot.SetInfo("upAxis", up or "Z")
    if custom:
        layer.customLayerData = custom
    if doc:
        layer.documentation = doc
    layer.Save()
    return layer


def save_atomic(target: Usd.Stage | Sdf.Layer, path: str | Path | None = None) -> Path:
    """Write the root layer to a temporary file and rename it over `path` (default: the layer's own
    file). A reader never sees half a file, and a binary layer saved in place does not keep what was
    removed from it (treegen's `finish`)."""
    layer = target.GetRootLayer() if isinstance(target, Usd.Stage) else target
    path = Path(path or layer.realPath)
    tmp = path.with_name(f".{path.stem}.tmp{path.suffix}")
    layer.Export(str(tmp))
    os.replace(tmp, path)
    return path


def define(stage: Usd.Stage, path: str | Sdf.Path, type_name: str = "Xform", *, kind: str | None = None,
           doc: str | None = None) -> Usd.Prim:  # fmt: skip
    """Define a prim, and any missing parents as Xforms (USD alone leaves them typeless, so they
    cannot be moved)."""
    path = Sdf.Path(str(path))
    for parent in reversed(list(path.GetParentPath().GetPrefixes())):
        if not stage.GetPrimAtPath(parent):
            stage.DefinePrim(parent, "Xform")
    prim = stage.DefinePrim(path, type_name)
    if kind:
        Usd.ModelAPI(prim).SetKind(KINDS[kind])
    if doc:
        prim.SetDocumentation(doc)
    return prim


def ensure_parent(stage: Usd.Stage, path: str | Sdf.Path) -> None:
    """Define `path`'s missing ancestors as Xforms; existing ones are left as they are."""
    parent = Sdf.Path(str(path)).GetParentPath()
    if parent != Sdf.Path.absoluteRootPath and not stage.GetPrimAtPath(parent):
        define(stage, parent)


def _value_type(value):
    if isinstance(value, bool):
        return Sdf.ValueTypeNames.Bool, value
    if isinstance(value, int | np.integer):
        return Sdf.ValueTypeNames.Int, int(value)
    if isinstance(value, float | np.floating):
        return Sdf.ValueTypeNames.Float, float(value)
    if isinstance(value, str):
        return Sdf.ValueTypeNames.String, value
    a = np.asarray(value)
    if a.dtype.kind in "iu":
        if a.ndim == 1:
            return Sdf.ValueTypeNames.IntArray, Vt.IntArray.FromNumpy(a.astype(np.int32))
    if a.dtype.kind == "f":
        if isinstance(value, tuple) and a.ndim == 1 and a.shape[0] in (2, 3):  # a tuple is one vector
            return (
                (Sdf.ValueTypeNames.Float2, Gf.Vec2f(*a))
                if a.shape[0] == 2
                else (Sdf.ValueTypeNames.Float3, Gf.Vec3f(*a))
            )
        if a.ndim == 1:
            return Sdf.ValueTypeNames.FloatArray, Vt.FloatArray.FromNumpy(a.astype(np.float32))
        if a.ndim == 2 and a.shape[1] == 2:
            return Sdf.ValueTypeNames.Float2Array, Vt.Vec2fArray.FromNumpy(a.astype(np.float32))
        if a.ndim == 2 and a.shape[1] == 3:
            return Sdf.ValueTypeNames.Float3Array, Vt.Vec3fArray.FromNumpy(a.astype(np.float32))
    if a.dtype.kind in "UO" and a.ndim == 1:
        return Sdf.ValueTypeNames.StringArray, [str(v) for v in a]
    raise TypeError(f"no USD type for {type(value).__name__} {getattr(a, 'shape', '')}")


def custom(prim: Usd.Prim, name: str, value) -> Usd.Attribute:
    """A custom attribute, its USD type taken from the value: bool, int, float, str, a 2- or
    3-tuple (one vector), or arrays of ints, floats, 2D or 3D points, or strings. E.g. ``custom(tree,
    "forest:dbh", 0.31)``, ``custom(root, "forest:route", route_xyz)``."""
    kind, v = _value_type(value)
    attr = prim.CreateAttribute(name, kind, custom=True)
    attr.Set(v)
    return attr
