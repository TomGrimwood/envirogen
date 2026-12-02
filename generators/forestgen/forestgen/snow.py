"""Winter on what stands in the snow: snow lying on trees, rocks, stone and timber, and deciduous
trees' leaves gone.

Each material a thing uses is pointed at `assets/Snowy.mdl`, given the material's own colour
texture and cut-out (read as grim.foliage.core reads a leaf's: from its shader, else from the
OmniPBR file it wraps). The material's own shader stays as it was beside it. Edits go to the
stage's edit target, so a tree's or a rock's own copy (written beside the build) carries them to
every instance of it.
"""

from __future__ import annotations

import re
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

SHADER = "Snowy"
#: What a leaf (or needle) material's name or colour texture says.
LEAF = re.compile(r"leaf|leaves|needle|frond|foliage|blossom|flower", re.I)
#: Inputs Snowy takes by OmniPBR's names, and their types.
TAKES = {
    "diffuse_texture": Sdf.ValueTypeNames.Asset,
    "diffuse_color_constant": Sdf.ValueTypeNames.Color3f,
    "diffuse_tint": Sdf.ValueTypeNames.Color3f,
    "opacity_texture": Sdf.ValueTypeNames.Asset,
    "enable_opacity": Sdf.ValueTypeNames.Bool,
    "texture_scale": Sdf.ValueTypeNames.Float2,
    "texture_translate": Sdf.ValueTypeNames.Float2,
}


def materials(stage: Usd.Stage, root: Sdf.Path) -> list[UsdShade.Material]:
    """Every material bound to geometry under `root` (into instances, to read), each once."""
    found: dict[Sdf.Path, UsdShade.Material] = {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root), Usd.TraverseInstanceProxies()):
        if prim.IsA(UsdGeom.Gprim) or prim.IsA(UsdGeom.Subset):
            mat = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
            if mat and mat.GetPath() not in found:
                found[mat.GetPath()] = mat
    return list(found.values())


def cover(stage: Usd.Stage, mats, mdl: str, deciduous: bool, leaves_module) -> tuple[int, int, int]:
    """Snow on these materials; a deciduous plant's leaves taken away. `mdl` is Snowy.mdl's path as
    the edited layer should name it. Returns how many were given snow, how many leaves taken away,
    and how many left as they were (inside an instance, or not of OmniPBR)."""
    snowy = gone = left = 0
    for mat in mats:
        prim = mat.GetPrim()
        if prim.IsInstanceProxy():
            left += 1
            continue
        own = leaves_module._own(mat)
        given = (leaves_module.inputs(own) if own else None)
        if given is None:
            left += 1
            continue
        picture = given.get("diffuse_texture")
        named = [prim.GetName(), Path(picture.path).name if isinstance(picture, Sdf.AssetPath) else ""]
        leaf = bool(prim.GetChild(leaves_module.SHADER)) or any(LEAF.search(n) for n in named)
        write(stage, mat, mdl, given, leaf, deciduous and leaf)
        if deciduous and leaf:
            gone += 1
        else:
            snowy += 1
    return snowy, gone, left


def write(stage: Usd.Stage, mat: UsdShade.Material, mdl: str, given: dict, leaf: bool, gone: bool) -> None:
    """Point `mat` at a Snowy shader with these inputs (OmniPBR's names)."""
    sh = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild(SHADER))
    sh.SetSourceAsset(Sdf.AssetPath(mdl), "mdl")
    sh.SetSourceAssetSubIdentifier("Snowy", "mdl")
    for name, kind in TAKES.items():
        if name not in given:
            continue
        value = given[name]
        made = sh.CreateInput(name, kind)
        if kind == Sdf.ValueTypeNames.Asset:
            if not (isinstance(value, Sdf.AssetPath) and value.path):
                continue
            made.Set(value)
            made.GetAttr().SetColorSpace("sRGB" if name == "diffuse_texture" else "raw")
        elif kind == Sdf.ValueTypeNames.Float2:
            made.Set(Gf.Vec2f(*value))
        elif kind == Sdf.ValueTypeNames.Color3f:
            made.Set(Gf.Vec3f(*value))
        else:
            made.Set(value)
    sh.CreateInput("leaf", Sdf.ValueTypeNames.Bool).Set(leaf)
    sh.CreateInput("gone", Sdf.ValueTypeNames.Bool).Set(gone)
    out = sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput("mdl").ConnectToSource(out)
