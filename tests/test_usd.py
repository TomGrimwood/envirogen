import tempfile
from pathlib import Path

import numpy as np
import pytest
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

from envirogen import usd
from envirogen.looks import Looks, Tex
from envirogen.meshdata import MeshData, grid_quads, heightfield_mesh


@pytest.fixture
def stage(tmp_path):
    st, _ = usd.new_stage(tmp_path / "s.usda", "/World")
    return st


def test_new_stage_units_and_default(tmp_path):
    st, root = usd.new_stage(tmp_path / "a.usdc", "/Site", kind="component")
    assert UsdGeom.GetStageMetersPerUnit(st) == 1.0
    assert UsdGeom.GetStageUpAxis(st) == "Z"
    assert st.GetDefaultPrim() == root
    assert Usd.ModelAPI(root).GetKind() == "component"
    # Again at the same path (already open in this process): cleared, not refused.
    st2, _ = usd.new_stage(tmp_path / "a.usdc", "/Other")
    assert not st2.GetPrimAtPath("/Site")


def test_mesh_extent_subsets_and_bindings(stage):
    m = heightfield_mesh(np.linspace(0, 4, 5), np.linspace(0, 2, 3), np.zeros((3, 5)))
    m.groups = (m.face_centres()[:, 0] > 2).astype(int)
    m.group_names = ["Grass", "Mud"]
    looks = Looks(stage)
    mats = {"Grass": looks.preview("Grass", colour=(0, 1, 0), tag="leaf_grass")}
    mesh = usd.write_mesh(stage, "/World/Ground/Terrain", m, materials=mats)
    ext = mesh.GetExtentAttr().Get()
    assert tuple(ext[0]) == (0, 0, 0) and tuple(ext[1]) == (4, 2, 0)
    subs = UsdGeom.Subset.GetAllGeomSubsets(mesh)
    faces = sorted(i for s in subs for i in s.GetIndicesAttr().Get())
    assert faces == list(range(m.n_faces))  # every face in exactly one subset
    grass = next(s for s in subs if s.GetPrim().GetName() == "Grass")
    assert UsdShade.MaterialBindingAPI(grass.GetPrim()).ComputeBoundMaterial()[0].GetPath() == mats["Grass"].GetPath()
    assert stage.GetPrimAtPath("/World/Ground").GetTypeName() == "Xform"
    back = usd.read_mesh(mesh.GetPrim())
    assert np.allclose(back.points, m.points) and back.group_names[:2] == ["Grass", "Mud"]


def test_instancer_lengths_and_validation(stage):
    box = MeshData([[0, 0, 0], [1, 0, 0], [1, 1, 0]], [3], [0, 1, 2])
    p = usd.mesh_prototype(stage, "/World/I", "Tri", box)
    n = 5
    q = usd.quat.yaw(np.linspace(0, 1, n))
    inst = usd.write_instancer(stage, "/World/I", [p], np.zeros((n, 3)), orientations=q, scales=np.ones(n))
    assert (
        len(inst.GetPositionsAttr().Get())
        == len(inst.GetOrientationsAttr().Get())
        == len(inst.GetScalesAttr().Get())
        == n
    )
    assert stage.GetPrimAtPath("/World/I/Prototypes").GetTypeName() == "Scope"
    with pytest.raises(ValueError):
        usd.write_instancer(stage, "/World/J", [p], np.zeros((2, 3)), proto_indices=[0, 1])


def test_quaternions_rotate_up_onto_normals():
    rng = np.random.default_rng(1)
    n = rng.normal(size=(50, 3))
    n[:, 2] = np.abs(n[:, 2]) + 0.1
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    yaw = rng.uniform(0, 6, 50)
    q = usd.quat.on_slope(n, yaw, lean=1.0)
    assert np.allclose(usd.quat.rotate(q, np.array([0, 0, 1.0])), n, atol=1e-9)
    # Vt layout: imaginary first. Gf's real part is the 4th component.
    vt = usd.quat.to_vt(usd.quat.yaw(np.array([np.pi / 2])))
    assert abs(vt[0].GetReal() - np.cos(np.pi / 4)) < 1e-3
    assert abs(vt[0].GetImaginary()[2] - np.sin(np.pi / 4)) < 1e-3


def test_yaw_matches_gf():
    q = usd.quat.tilt_yaw(np.array([[0, 0, 1.0]]), np.array([0.7]))[0]
    g = Gf.Rotation(Gf.Vec3d(0, 0, 1), np.degrees(0.7)).GetQuat()
    assert np.allclose(q, [*g.GetImaginary(), g.GetReal()])


def test_reference_scales_units_and_places(tmp_path, stage):
    asset, root = usd.new_stage(tmp_path / "rock.usda", "/Rock", kind="component", mpu=0.01)
    UsdGeom.Cube.Define(asset, "/Rock/Cube").CreateSizeAttr(100.0)  # 1 m in centimetres
    asset.Save()
    prim = usd.reference(stage, "/World/Rocks/R0", tmp_path / "rock.usda", xyz=(5, 0, 0), yaw=np.pi / 2)
    assert prim.IsInstanceable()
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"]).ComputeWorldBound(prim).ComputeAlignedRange()
    assert np.allclose(np.array(box.GetSize()), [1, 1, 1], atol=1e-6)
    assert np.allclose(np.array(box.GetMidpoint()), [5, 0, 0], atol=1e-6)


def test_fit_model(tmp_path):
    asset, _ = usd.new_stage(tmp_path / "m.usda", "/M", mpu=0.01, up="Y")
    c = UsdGeom.Cube.Define(asset, "/M/Box")
    c.CreateSizeAttr(1.0)
    UsdGeom.XformCommonAPI(c).SetScale(Gf.Vec3f(4, 1, 2))
    asset.Save()
    M = usd.fit_model(tmp_path / "m.usda", 2.0)
    pts = np.array([M.Transform(Gf.Vec3d(x, y, z)) for x in (-2, 2) for y in (-0.5, 0.5) for z in (-1, 1)])
    size = pts.max(0) - pts.min(0)
    assert np.isclose(size.max(), 2.0) and np.isclose(pts[:, 2].min(), 0.0)


def test_mdl_material_with_fallback_and_tag(stage):
    looks = Looks(stage)
    m = looks.mdl(
        "Ground",
        "./assets/Ground.mdl",
        inputs={"tile": 2.0, "tint": (1, 0.9, 0.8), "mask": Tex("./a.png", raw=True)},
        fallback=dict(colour=(0.3, 0.3, 0.1)),
        tag="dirt",
    )
    assert looks.mdl("Ground", "./other.mdl") is m  # made once
    assert m.GetSurfaceOutput("mdl").HasConnectedSource()
    assert m.GetSurfaceOutput().HasConnectedSource()
    assert usd.nonvisual_of(m.GetPrim()) == "dirt"
    sh = UsdShade.Shader(stage.GetPrimAtPath(f"{m.GetPath()}/Shader"))
    assert sh.GetInput("mask").GetAttr().GetColorSpace() == "raw"


def test_preview_material_tiles(stage, tmp_path):
    from envirogen.looks import TextureSet

    folder = tmp_path / "textures" / "mud"
    folder.mkdir(parents=True)
    for m in ("diff", "nor_gl", "rough"):
        (folder / f"mud_{m}.jpg").write_bytes(b"x")
    ts = TextureSet("mud", folder, tmp_path)
    assert ts.asset("diff") == "./textures/mud/mud_diff.jpg"
    mat = Looks(stage).preview("Mud", texset=ts, tile=3.0)
    xf = UsdShade.Shader(stage.GetPrimAtPath(f"{mat.GetPath()}/Preview_tile"))
    assert tuple(xf.GetInput("scale").Get()) == (3, 3)


def test_layer_stack_takes_units_from_sublayer(tmp_path):
    usd.new_stage(tmp_path / "base.usdc", "/Forest")[0].Save()
    top = usd.layer_stack(
        tmp_path / "Forest.usda", ["./season.usdc", "./base.usdc"], custom={"renderSettings": {"a": 1}}
    )
    assert top.defaultPrim == "Forest" and top.pseudoRoot.GetInfo("upAxis") == "Z"


def test_custom_attr_types(stage):
    p = stage.GetPrimAtPath("/World")
    assert usd.custom(p, "x:f", 0.5).GetTypeName() == Sdf.ValueTypeNames.Float
    assert usd.custom(p, "x:s", "oak").GetTypeName() == Sdf.ValueTypeNames.String
    assert usd.custom(p, "x:route", np.zeros((4, 3))).GetTypeName() == Sdf.ValueTypeNames.Float3Array
    assert usd.custom(p, "x:v", (1.0, 2.0, 3.0)).GetTypeName() == Sdf.ValueTypeNames.Float3


def test_camera_look_at(stage):
    cam = usd.look_at(stage, "/World/Cameras/c", (10, 0, 2), (0, 0, 2), iso=200, path_traced=True)
    m = cam.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    fwd = m.TransformDir(Gf.Vec3d(0, 0, -1))
    assert np.allclose(np.array(fwd), [-1, 0, 0], atol=1e-9)
    assert cam.GetPrim().GetAttribute("preview:iso").Get() == 200


def test_grid_quads_winding():
    q = grid_quads(3, 2)
    assert q.tolist() == [[0, 1, 4, 3], [1, 2, 5, 4]]


def test_meshdata_concat_merges_groups():
    a = MeshData([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [3], [0, 1, 2], groups=[0], group_names=["Wood"])
    b = MeshData([[0, 0, 1], [1, 0, 1], [0, 1, 1]], [3], [0, 1, 2], groups=[0], group_names=["Steel"])
    c = MeshData.concat([a, b, a])
    assert c.group_names == ["Wood", "Steel"] and c.groups.tolist() == [0, 1, 0]
    assert c.indices.max() == 8


def test_a_rect_light_s_folders_are_xforms_so_every_renderer_places_it_alike():
    from pxr import Gf, Usd, UsdGeom

    from envirogen.usd.lights import rect_light

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World/Lab").AddTranslateOp().Set(Gf.Vec3d(0, 0, -1.5))
    rect_light(stage, "/World/Lab/Lights/Panel", (1, 2, 3), (0.6, 0.6), 1000.0)
    assert stage.GetPrimAtPath("/World/Lab/Lights").GetTypeName() == "Xform"
    assert stage.GetPrimAtPath("/World/Lab").GetTypeName() == "Xform"  # a typed one left as it was
    where = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath("/World/Lab/Lights/Panel"))
    assert Gf.IsClose(where.ExtractTranslation(), Gf.Vec3d(1, 2, 1.5), 1e-9)


def test_a_panel_light_s_sides_glow_outwards_round_it():
    from pxr import Gf, Usd, UsdGeom

    from envirogen.usd.lights import rect_light

    stage = Usd.Stage.CreateInMemory()
    rect_light(stage, "/World/Lights/Panel", (0, 0, 3), (0.6, 0.4), 1000.0, sides=0.05, tilt=0.0)
    cache = UsdGeom.XformCache()
    for tag, out in (("PX", (1, 0, 0)), ("NX", (-1, 0, 0)), ("PY", (0, 1, 0)), ("NY", (0, -1, 0))):
        side = stage.GetPrimAtPath(f"/World/Lights/Panel/Panel_Side_{tag}")
        m = cache.GetLocalToWorldTransform(side)
        assert Gf.IsClose(m.TransformDir(Gf.Vec3d(0, 0, -1)).GetNormalized(), Gf.Vec3d(*out), 1e-6)  # it shines out
        assert abs(m.ExtractTranslation()[2] - 3.025) < 1e-6  # up the fitting's side, from its face
    rect_light(stage, "/World/Lights/Tilted", (0, 0, 3), (0.6, 0.4), 1000.0, sides=0.05)  # 45 degrees down
    m = cache.GetLocalToWorldTransform(stage.GetPrimAtPath("/World/Lights/Tilted/Tilted_Side_PX"))
    assert Gf.IsClose(m.TransformDir(Gf.Vec3d(0, 0, -1)).GetNormalized(), Gf.Vec3d(0.7071068, 0, -0.7071068), 1e-6)


def test_a_file_with_curves_is_referenced_without_instancing():
    from pxr import Usd, UsdGeom

    from envirogen.usd.refs import reference

    def asset(name: str, curves: bool) -> str:
        file = str(Path(tempfile.mkdtemp()) / f"{name}.usda")
        s = Usd.Stage.CreateNew(file)
        root = UsdGeom.Xform.Define(s, "/Asset")
        s.SetDefaultPrim(root.GetPrim())
        UsdGeom.Cube.Define(s, "/Asset/Body")
        if curves:
            UsdGeom.BasisCurves.Define(s, "/Asset/Grasp/Marker")
        s.Save()
        return file

    stage = Usd.Stage.CreateInMemory()
    plain = reference(stage, "/World/Plain", asset("plain", False))
    marked = reference(stage, "/World/Marked", asset("marked", True))
    assert plain.IsInstanceable() and not marked.IsInstanceable()
