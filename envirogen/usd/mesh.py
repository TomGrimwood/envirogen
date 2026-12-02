"""Write `MeshData` as UsdGeom.Mesh: points, faces, st, normals, extent, GeomSubsets per group,
material bindings."""

from __future__ import annotations

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

from ..meshdata import MeshData
from .stage import ensure_parent


def bind(prim: Usd.Prim | UsdGeom.Imageable | UsdGeom.Subset, material: UsdShade.Material | str | Sdf.Path) -> None:
    """Bind a material (or a material's path, which need not exist yet: e.g. one in another layer)."""
    prim = prim.GetPrim() if hasattr(prim, "GetPrim") else prim
    api = UsdShade.MaterialBindingAPI.Apply(prim)
    if isinstance(material, UsdShade.Material):
        api.Bind(material)
    else:
        prim.CreateRelationship("material:binding").SetTargets([Sdf.Path(str(material))])


def _interp(kind: str) -> str:
    return UsdGeom.Tokens.vertex if kind == "vertex" else UsdGeom.Tokens.faceVarying


def write_mesh(
    stage: Usd.Stage,
    path: str | Sdf.Path,
    mesh: MeshData,
    *,
    material: UsdShade.Material | str | None = None,
    materials: dict[str, UsdShade.Material | str] | None = None,
    double_sided: bool = False,
    doc: str | None = None,
) -> UsdGeom.Mesh:
    """A UsdGeom.Mesh at `path` from `mesh` (no subdivision). `material` binds the whole mesh;
    `materials` binds the mesh's groups, each as a GeomSubset named for its group. Groups without a
    material still get a subset (lidar and segmentation read them)."""
    ensure_parent(stage, path)
    m = UsdGeom.Mesh.Define(stage, str(path))
    pts = np.ascontiguousarray(mesh.points, np.float32)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts))
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(mesh.counts, np.int32)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(mesh.indices, np.int32)))
    m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    if len(pts):
        lo, hi = pts.min(0), pts.max(0)
        m.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*lo.tolist()), Gf.Vec3f(*hi.tolist())]))
    if double_sided:
        m.CreateDoubleSidedAttr(True)
    if mesh.st is not None:
        pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, _interp(mesh.interpolation(mesh.st))
        )
        pv.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(mesh.st, np.float32)))
    if mesh.normals is not None:
        m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(mesh.normals, np.float32)))
        m.SetNormalsInterpolation(_interp(mesh.interpolation(mesh.normals)))
    if material is not None:
        bind(m, material)
    subsets = mesh.subsets()
    if subsets:
        UsdShade.MaterialBindingAPI.Apply(m.GetPrim())
        for name, faces in subsets.items():
            sub = UsdGeom.Subset.CreateGeomSubset(
                m, _token(name), UsdGeom.Tokens.face, Vt.IntArray.FromNumpy(faces.astype(np.int32)),
                UsdShade.Tokens.materialBind,
            )  # fmt: skip
            if materials and name in materials:
                bind(sub, materials[name])
    if doc:
        m.GetPrim().SetDocumentation(doc)
    return m


def _token(name: str) -> str:
    """A valid prim name from any group name."""
    out = "".join(c if c.isalnum() or c == "_" else "_" for c in name)
    return out if out and not out[0].isdigit() else f"_{out}"


def read_mesh(prim: Usd.Prim, time: Usd.TimeCode | None = None) -> MeshData:
    """A UsdGeom.Mesh back as MeshData (points in its own space), with st and normals if it has
    them, and its face GeomSubsets as groups."""
    time = Usd.TimeCode.Default() if time is None else time
    m = UsdGeom.Mesh(prim)
    pts = np.asarray(m.GetPointsAttr().Get(time), float)
    counts = np.asarray(m.GetFaceVertexCountsAttr().Get(time), np.int32)
    idx = np.asarray(m.GetFaceVertexIndicesAttr().Get(time), np.int32)
    st = None
    pv = UsdGeom.PrimvarsAPI(m).GetPrimvar("st")
    if pv and pv.HasValue():
        st = np.asarray(pv.ComputeFlattened(time), float)
    nrm = m.GetNormalsAttr().Get(time)
    nrm = np.asarray(nrm, float) if nrm else None
    groups, names = None, []
    subs = UsdGeom.Subset.GetAllGeomSubsets(m)
    if subs:
        groups = np.full(len(counts), -1, np.int32)
        for k, s in enumerate(subs):
            names.append(s.GetPrim().GetName())
            groups[np.asarray(s.GetIndicesAttr().Get(time), int)] = k
        if (groups < 0).any():
            names.append("default")
            groups[groups < 0] = len(names) - 1
    return MeshData(pts, counts, idx, st, nrm, groups, names)
