"""envirogen.window_lights: panes cut into coloured cells, lights made, and set by the sun (plain trig)."""

import numpy as np
import pytest
from PIL import Image

from envirogen import window_lights as wl

pxr = pytest.importorskip("pxr")
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade  # noqa: E402


def _pane(stage, path, corners, picture):
    """An upright quad pane, st over it, a material with the picture as its `glass` input."""
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*c) for c in corners])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    st.Set([(0, 0), (1, 0), (1, 1), (0, 1)])
    mat = UsdShade.Material.Define(stage, path + "Look")
    sh = UsdShade.Shader.Define(stage, path + "Look/Shader")
    sh.CreateInput("glass", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(picture)))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)


@pytest.fixture
def stage(tmp_path):
    # The picture: red on its left half, blue on its right, a lead (black) band across the middle.
    img = np.zeros((40, 40, 3), np.uint8)
    img[:, :20] = (255, 0, 0)
    img[:, 20:] = (0, 0, 255)
    img[18:22] = 0
    picture = tmp_path / "glass.png"
    Image.fromarray(img).save(picture)
    s = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(s, UsdGeom.Tokens.z)
    # A: 1 m wide, 2 m tall, in the plane y = 0 (the building is at y < 0: it faces +Y); B: in x = -3, facing -X.
    _pane(s, "/Church/A", [(-0.5, 0, 1), (0.5, 0, 1), (0.5, 0, 3), (-0.5, 0, 3)], picture)
    _pane(s, "/Church/B", [(-3, -1.5, 1), (-3, -2.5, 1), (-3, -2.5, 3), (-3, -1.5, 3)], picture)
    sun = UsdLux.DistantLight.Define(s, "/Sun")
    sun.CreateIntensityAttr(5000.0)
    sun.AddRotateXYZOp().Set(Gf.Vec3f(-60, 0, 0))  # shines down -Z turned: towards -Y and down
    return s


def test_panes_cells_colours_and_outward(stage):
    found = {p.path: p for p in wl.panes(stage, cell=0.1, inside=(0, -2, 2))}
    a = found["/Church/A"]
    assert np.allclose(a.outward, (0, 1, 0), atol=1e-6)  # away from the inside
    assert np.allclose(found["/Church/B"].outward, (-1, 0, 0), atol=1e-6)
    # 10 x 20 cells less the lead band; the picture's left (u = 0) is the pane's first corner (x = -0.5).
    assert 150 < len(a.cells) < 200
    left = a.cells[:, 0] < -0.1
    right = a.cells[:, 0] > 0.1
    assert (a.colours[left][:, 2] < 0.1).all() and np.median(a.colours[left][:, 0]) > 0.9  # red (edge cells part lead)
    assert (a.colours[right][:, 0] < 0.1).all() and np.median(a.colours[right][:, 2]) > 0.9  # blue
    assert np.all(np.abs(a.cells[:, 1]) < 1e-6) and a.cells[:, 2].min() > 1 and a.cells[:, 2].max() < 3


def test_follow_the_sun(stage, tmp_path):
    wl.add(stage, cell=0.1, inside=(0, -2, 2))
    stage.GetRootLayer().Export(str(tmp_path / "saved.usda"))  # what add wrote survives a save
    stage = Usd.Stage.Open(str(tmp_path / "saved.usda"))
    assert list(stage.GetRootLayer().customLayerData["windowLights"]) == ["/WindowLights"]
    f = wl.Follower(stage)
    assert {w.path for w in f.windows} == {"/WindowLights/A", "/WindowLights/B"}
    assert f.tick(0.0) > 0
    session = stage.GetSessionLayer()

    def lights(name):
        w = next(w for w in f.windows if w.path.endswith(name))
        return [session.GetPrimAtPath(p) for p in w.lights]

    # The sun is out beyond +Y, its light going -Y and down: A lit, aimed along it; B side on to it, dark.
    a = lights("A")
    shine = -Gf.Vec3d(*a[0].attributes["xformOp:transform"].default.GetRow3(2))
    travel = UsdGeom.Xformable(stage.GetPrimAtPath("/Sun")).ComputeLocalToWorldTransform(0).TransformDir((0, 0, -1))
    assert Gf.Dot(shine, travel.GetNormalized()) > 0.999
    assert all(s.attributes["inputs:intensity"].default > 0 for s in a)
    assert all(s.attributes["inputs:intensity"].default == 0 for s in lights("B"))
    # Inside the building: in from the glass (y < 0).
    assert a[0].attributes["xformOp:transform"].default.ExtractTranslation()[1] < 0
    # A still sun costs nothing; a moved one is followed (once THROTTLE has passed); behind the wall: dark.
    assert f.tick(0.5) == 0
    turn = UsdGeom.Xformable(stage.GetPrimAtPath("/Sun")).GetOrderedXformOps()[0]
    turn.Set(Gf.Vec3f(-50, 0, 0))
    assert f.tick(0.6) > 0
    turn.Set(Gf.Vec3f(60, 0, 0))
    assert f.tick(0.6 + wl.THROTTLE / 2) == 0  # moving: not again so soon
    assert f.tick(0.6 + wl.THROTTLE * 2) > 0
    assert all(s.attributes["inputs:intensity"].default == 0 for s in lights("A"))
    # Dimmed to half: half as bright.
    UsdGeom.Xformable(stage.GetPrimAtPath("/Sun")).GetOrderedXformOps()[0].Set(Gf.Vec3f(-60, 0, 0))
    f.tick(1.0)
    full = lights("A")[0].attributes["inputs:intensity"].default
    UsdLux.DistantLight(stage.GetPrimAtPath("/Sun")).GetIntensityAttr().Set(2500.0)
    f.tick(2.0)
    assert lights("A")[0].attributes["inputs:intensity"].default == pytest.approx(full / 2)
