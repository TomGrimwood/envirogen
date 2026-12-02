"""What is in a USD scene, as a dict: for validating a build and comparing two builds.

s = summarise("out/funky_lizard/Forest.usda")
problems(s)                       # [] when it looks right
diff(before, after)               # what changed, as lines of text
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdShade


def _layer_assets(stage: Usd.Stage) -> tuple[list[str], list[str]]:
    """Files named in the stage's layers that exist (absolute paths), and paths that do not resolve."""
    found, missing = set(), set()
    for layer in stage.GetUsedLayers():
        # Anonymous layers, and layers inside a .usdz (their paths resolve inside the package).
        if layer.anonymous or "[" in layer.identifier or layer.realPath.endswith(".usdz"):
            continue
        base = Path(layer.realPath).parent

        def visit(path, layer=layer, base=base):
            spec = layer.GetObjectAtPath(path)
            if isinstance(spec, Sdf.AttributeSpec) and spec.typeName in (
                Sdf.ValueTypeNames.Asset,
                Sdf.ValueTypeNames.AssetArray,
            ):
                vals = spec.default
                vals = [vals] if isinstance(vals, Sdf.AssetPath) else list(vals or [])
                for v in vals:
                    p = v.path
                    if (
                        not p
                        or "<UDIM>" in p
                        or not p.lower().endswith(
                            (".jpg", ".png", ".exr", ".mdl", ".hdr", ".tga", ".tif", ".usd", ".usda", ".usdc", ".usdz")
                        )
                    ):
                        continue
                    if p.endswith(".mdl") and "/" not in p:
                        continue  # a built-in module (OmniPBR.mdl) Kit finds itself
                    f = Path(p) if Path(p).is_absolute() else base / p
                    if f.exists():
                        found.add(str(f.resolve()))
                    else:
                        missing.add(p)

        layer.Traverse(Sdf.Path.absoluteRootPath, visit)
    return sorted(found), sorted(missing)


def _blank_images(files: list[str], folder: Path) -> list[str]:
    """Images in the build's folder that are one flat colour: a bake that came out black, a mask
    that is all zeros. trenchgen once wrote an all-black ground bake and reported success."""
    from PIL import Image

    out = []
    for f in files:
        p = Path(f)
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png") or folder not in p.parents:
            continue
        if p.stat().st_nlink > 1:
            continue  # a scan linked in from the texture store (a flat roughness map is fine), not made here
        try:
            im = Image.open(p)
            im.draft("RGB", (256, 256))  # JPEGs decode small: fast on 4K bakes
            a = np.asarray(im.convert("RGB").resize((128, 128)), float)
        except OSError:
            continue
        if a.std() < 1.0:
            out.append(str(p.relative_to(folder)))
    return out


#: What makes a scene heavy in Omniverse (RTX, real time): unique triangles on the GPU, texture
#: memory, how many materials have to compile. Past these, summarise() says so.
BUDGET = {"unique_triangles": 4_000_000, "texture_mb": 3000, "materials": 400, "mdl_shaders": 150}


def _perf(stage, found: list[str]) -> dict:
    """Unique triangles (each prototype and instance master once), instances, materials, MDL shaders,
    and texture memory if every image is loaded with mips (RGBA8 + 1/3)."""
    from PIL import Image

    tris = 0
    seen = set()

    def count(root):
        nonlocal tris
        for prim in Usd.PrimRange(root, Usd.PrimAllPrimsPredicate):
            if prim.IsA(UsdGeom.Mesh) and str(prim.GetPath()) not in seen:
                seen.add(str(prim.GetPath()))
                c = np.asarray(UsdGeom.Mesh(prim).GetFaceVertexCountsAttr().Get() or [], int)
                tris += int(np.maximum(c - 2, 0).sum())

    count(stage.GetPseudoRoot())
    for proto in stage.GetPrototypes():  # instanceable references' masters, once each
        count(proto)
    mdl = sum(1 for p in stage.Traverse() if p.IsA(UsdShade.Shader) and UsdShade.Shader(p).GetSourceAsset("mdl"))
    mb = 0.0
    for f in found:
        if f.lower().endswith((".png", ".jpg", ".jpeg")):
            try:
                w, h = Image.open(f).size
                mb += w * h * 4 * 4 / 3 / 1e6
            except OSError:
                pass
    return {
        "unique_triangles": tris,
        "mdl_shaders": mdl,
        "texture_mb": round(mb),
        "prototypes": len(stage.GetPrototypes()),
    }


def summarise(file: str | Path, *, check_images: bool = True) -> dict:
    """Units, default prim, layers, prim counts by type, mesh points and faces, instancer instances,
    references, materials and their lidar tags, cameras, unbound meshes, bindings to missing
    materials, missing files, bounds. Materials and unbound meshes count only what the scene's own
    layers define, not what referenced assets bring."""
    stage = Usd.Stage.Open(str(file))
    types: Counter = Counter()
    points = faces = instances = 0
    instancers = {}
    meshes_unbound = []
    materials = {}
    cameras = []
    refs: Counter = Counter()
    instanceable = 0
    broken = []
    local = {layer.identifier for layer in stage.GetLayerStack(True)}

    def own(prim) -> bool:
        # Defined in the scene's own layers, not brought in by a reference (an NVIDIA plant, a sky).
        return any(
            spec.specifier == Sdf.SpecifierDef and spec.layer.identifier in local for spec in prim.GetPrimStack()
        )

    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)):
        if prim.IsInstanceProxy():
            continue
        types[prim.GetTypeName() or "(none)"] += 1
        if prim.IsInstanceable():
            instanceable += 1
        for item in prim.GetMetadata("references").GetAddedOrExplicitItems() if prim.HasMetadata("references") else []:
            refs[Path(item.assetPath).name or "(internal)"] += 1
        rel = prim.GetRelationship("material:binding")
        if rel:
            targets = rel.GetTargets()
            for target in targets:
                if not stage.GetPrimAtPath(target):
                    broken.append(f"{prim.GetPath()} -> {target}")
            if not targets and any(spec.targetPathList.GetAddedOrExplicitItems() for spec in rel.GetPropertyStack()):
                # authored but dropped by USD: a target outside the reference that brought the prim in
                broken.append(f"{prim.GetPath()} -> (dropped: outside its reference)")
        if prim.IsA(UsdGeom.Mesh):
            m = UsdGeom.Mesh(prim)
            c = m.GetFaceVertexCountsAttr().Get() or []
            p = m.GetPointsAttr().Get() or []
            points += len(p)
            faces += len(c)
            bound = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
            subs = UsdGeom.Subset.GetAllGeomSubsets(m)
            if (
                own(prim)
                and not bound
                and not any(UsdShade.MaterialBindingAPI(s.GetPrim()).ComputeBoundMaterial()[0] for s in subs)
            ):
                meshes_unbound.append(str(prim.GetPath()))
        elif prim.IsA(UsdGeom.PointInstancer):
            n = len(UsdGeom.PointInstancer(prim).GetProtoIndicesAttr().Get() or [])
            instances += n
            instancers[str(prim.GetPath())] = n
        elif prim.IsA(UsdShade.Material) and own(prim):
            tag = prim.GetAttribute("omni:simready:nonvisual:base")
            materials[str(prim.GetPath())] = tag.Get() if tag and tag.HasAuthoredValue() else None
        elif prim.IsA(UsdGeom.Camera):
            cameras.append(str(prim.GetPath()))
    found, missing = _layer_assets(stage)
    blank = _blank_images(found, Path(file).resolve().parent) if check_images else []
    perf = _perf(stage, found)
    bounds = None
    dp = stage.GetDefaultPrim()
    if dp:
        box = (
            UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(dp).ComputeAlignedRange()
        )
        if not box.IsEmpty():
            bounds = [np.round(np.array(box.GetMin()), 2).tolist(), np.round(np.array(box.GetMax()), 2).tolist()]
    return {
        "file": str(file),
        "metersPerUnit": UsdGeom.GetStageMetersPerUnit(stage),
        "upAxis": str(UsdGeom.GetStageUpAxis(stage)),
        "defaultPrim": str(dp.GetPath()) if dp else None,
        "layers": [Path(layer.realPath).name for layer in stage.GetLayerStack(False) if not layer.anonymous],
        "prims": dict(sorted(types.items())),
        "mesh_points": points,
        "mesh_faces": faces,
        "instances": instances,
        "instancers": instancers,
        "instanceable": instanceable,
        "references": dict(sorted(refs.items())),
        "materials": materials,
        "untagged_materials": sorted(k for k, v in materials.items() if v is None),
        "unbound_meshes": meshes_unbound,
        "broken_bindings": broken,
        "cameras": cameras,
        "assets_found": len(found),
        "assets_missing": missing,
        "blank_images": blank,
        "perf": {**perf, "materials": len(materials), "instances": instances},
        "bounds": bounds,
    }


def problems(s: dict) -> list[str]:
    """What looks wrong in a summary."""
    out = []
    if s["metersPerUnit"] != 1.0:
        out.append(f"metersPerUnit is {s['metersPerUnit']}, not 1")
    if s["upAxis"] != "Z":
        out.append(f"upAxis is {s['upAxis']}, not Z")
    if not s["defaultPrim"]:
        out.append("no default prim")
    if s["assets_missing"]:
        out.append(f"{len(s['assets_missing'])} missing files, e.g. {s['assets_missing'][:3]}")
    if s.get("broken_bindings"):
        out.append(
            f"{len(s['broken_bindings'])} bindings to materials that do not exist, e.g. {s['broken_bindings'][:3]}"
        )
    if s.get("blank_images"):
        out.append(f"{len(s['blank_images'])} images of one flat colour (a failed bake?), e.g. {s['blank_images'][:3]}")
    if s["unbound_meshes"]:
        out.append(f"{len(s['unbound_meshes'])} meshes with no material, e.g. {s['unbound_meshes'][:3]}")
    if s["untagged_materials"]:
        out.append(f"{len(s['untagged_materials'])} materials without a lidar tag, e.g. {s['untagged_materials'][:3]}")
    perf = s.get("perf") or {}
    for key, limit in BUDGET.items():
        if perf.get(key, 0) > limit:
            out.append(f"heavy for Omniverse: {key} {perf[key]:,} (budget {limit:,})")
    if not s["cameras"]:
        out.append("no cameras")
    return out


def diff(a: dict, b: dict, rel: float = 0.05) -> list[str]:
    """Differences between two summaries worth a look: counts changed by more than `rel`, prims,
    materials, instancers or cameras added or gone."""
    out = []
    for k in ("metersPerUnit", "upAxis", "defaultPrim"):
        if a[k] != b[k]:
            out.append(f"{k}: {a[k]} -> {b[k]}")
    for k in ("mesh_points", "mesh_faces", "instances", "instanceable", "assets_found"):
        x, y = a[k], b[k]
        if abs(x - y) > rel * max(abs(x), abs(y), 1):
            out.append(f"{k}: {x} -> {y} ({(y - x) / max(x, 1):+.0%})")
    for k in ("prims", "references", "instancers"):
        for name in sorted(set(a[k]) | set(b[k])):
            x, y = a[k].get(name, 0), b[k].get(name, 0)
            if abs(x - y) > rel * max(x, y, 1):
                out.append(f"{k}[{name}]: {x} -> {y}")
    for k in ("materials", "cameras"):
        sa, sb = {Path(p).name for p in a[k]}, {Path(p).name for p in b[k]}
        if sa - sb:
            out.append(f"{k} gone: {sorted(sa - sb)}")
        if sb - sa:
            out.append(f"{k} new: {sorted(sb - sa)}")
    return out
