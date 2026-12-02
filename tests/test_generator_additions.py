"""What moving forestgen and trenchgen onto the library added to it (see FRICTION.md)."""

import numpy as np
import pytest
from PIL import Image
from pxr import Sdf, UsdShade

from envirogen import geom2d, usd
from envirogen.cache import cache_key, cached
from envirogen.field import Grid, Heightfield, ops
from envirogen.imageio import save_png
from envirogen.looks import Looks, preview_shader
from envirogen.meshdata import MeshData
from envirogen.scatter import WalkGrid
from envirogen.tools.blender import BlenderJob
from envirogen.tools.summary import problems, summarise


def test_grid_samples_any_field_and_heightfield_is_a_grid():
    g = Grid.covering((0, 0), (10, 4.9), 0.5, round_up=False)  # trenchgen's rounding: 4.9 m -> 9 cells
    assert g.shape == (10, 21)
    F = g.X * 2 + g.Y
    assert np.isclose(g.at(F, np.array([[3.25, 1.5]]))[0], 8.0)
    hf = Heightfield.over((0, 0), (10, 5), 0.5)
    hf.z = hf.X.copy()
    assert isinstance(hf, Grid) and np.isclose(hf.sample(np.array([[2.5, 1]]))[0], 2.5)
    assert len(hf.within((5, 2.5), 1.0)) > 0


def test_paint_groups_faces():
    hf = Heightfield.over((0, 0), (4, 2), 1.0)
    m = hf.to_mesh()
    ops.paint(m, hf, {"A": (hf.X < 2).astype(float), "B": (hf.X >= 2).astype(float)})
    assert m.group_names == ["A", "B"] and set(m.groups.tolist()) == {0, 1}


def test_png_writer_round_trips(tmp_path):
    a = (np.random.default_rng(0).random((7, 5, 3)) * 255).astype(np.uint8)
    save_png(tmp_path / "x.png", a)
    assert np.array_equal(np.asarray(Image.open(tmp_path / "x.png")), a)
    save_png(tmp_path / "g.png", np.linspace(0, 1, 12).reshape(3, 4))
    assert Image.open(tmp_path / "g.png").mode == "L"


def test_distances_from_matches_route_length():
    wg = WalkGrid((0, 0), (20, 20), cell=0.25)
    wg.block_capsule((10, 0), (10, 15), 0.3)
    d = wg.distances_from((5, 5), body=0.3)
    j, i = wg.at((15, 5))
    assert d[j, i] > 20  # round the end of the wall, not the 10 m straight line
    assert abs(d[j, i] - wg.distance((5, 5), (15, 5), body=0.3)) < 1.5


def test_resample_never_more_than_step_apart():
    p = geom2d.resample(np.array([[0, 0], [10.5, 0]]), 1.0)
    assert np.diff(p[:, 0]).max() <= 1.0 + 1e-9 and np.isclose(p[-1, 0], 10.5)
    assert len(geom2d.resample(np.array([[1, 1], [1, 1]]), 1.0)) == 1


def test_layer_info_default(tmp_path):
    layer = Sdf.Layer.CreateAnonymous()
    assert usd.layer_info(layer, "metersPerUnit", 0.01) == 0.01  # GetInfo alone can raise here
    layer.pseudoRoot.SetInfo("metersPerUnit", 1.0)
    assert usd.layer_info(layer, "metersPerUnit") == 1.0


def test_preview_shader_and_looks_by_texture_name(tmp_path, monkeypatch):
    monkeypatch.setenv("ENVIROGEN_TEXTURES", str(tmp_path / "store"))
    (tmp_path / "store/mud").mkdir(parents=True)
    for m in ("diff", "nor_gl"):
        (tmp_path / f"store/mud/mud_{m}.jpg").write_bytes(b"x")
    st, _ = usd.new_stage(tmp_path / "build/s.usda", "/World")
    looks = Looks(st, out_dir=tmp_path / "build")
    mat = looks.preview("Mud", texset="mud", maps=("diff",))
    assert (tmp_path / "build/textures/mud/mud_diff.jpg").exists()  # linked into the build
    sh = preview_shader(mat)
    assert sh.GetIdAttr().Get() == "UsdPreviewSurface"
    assert not st.GetPrimAtPath("/World/Looks/Mud/Preview_normal")  # only the maps asked for


def test_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("ENVIROGEN_CACHE", str(tmp_path / "cache"))
    made = []

    def make():
        made.append(1)
        (tmp_path / "a.txt").write_text("hello")

    k = cache_key("thing", 1, code=[make])
    cached(k, {"a": tmp_path / "a.txt"}, make)
    (tmp_path / "a.txt").unlink()
    cached(k, {"a": tmp_path / "a.txt"}, make)
    assert made == [1] and (tmp_path / "a.txt").read_text() == "hello"
    assert cache_key("thing", 2) != k


def test_blender_bind_matches_and_refuses_unknown_materials(tmp_path):
    st, _ = usd.new_stage(tmp_path / "features.usda", "/World")
    tri = MeshData([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [3], [0, 1, 2])
    for name in ("Glass_007", "Wall_001", "Roof"):
        usd.write_mesh(st, f"/World/{name}", tri)
    st.Save()
    job = BlenderJob()
    job.materials = {"Wall": "/World/Looks/Wall", "Roof": "/World/Looks/Roof"}
    job.double_sided = {"Glass_.*"}
    job.bind(tmp_path / "features.usda")
    layer = Sdf.Layer.FindOrOpen(str(tmp_path / "features.usda"))
    layer.Reload()
    from pxr import Usd, UsdGeom

    s = Usd.Stage.Open(layer)
    assert UsdGeom.Mesh(s.GetPrimAtPath("/World/Glass_007")).GetDoubleSidedAttr().Get()
    assert s.GetPrimAtPath("/World/Wall_001").GetRelationship("material:binding").GetTargets() == [
        Sdf.Path("/World/Looks/Wall")
    ]
    job.known_materials = {"/World/Looks/Wall"}
    with pytest.raises(ValueError, match="Roof"):
        job.bind(tmp_path / "features.usda")


def test_summary_finds_broken_bindings_and_blank_images(tmp_path):
    st, _ = usd.new_stage(tmp_path / "s.usda", "/World")
    m = usd.write_mesh(st, "/World/M", MeshData([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [3], [0, 1, 2]))
    usd.bind(m, "/World/Looks/Gone")
    (tmp_path / "textures").mkdir()
    save_png(tmp_path / "textures/bake.png", np.zeros((64, 64, 3)))
    mat = Looks(st).preview("Baked", diffuse="./textures/bake.png", tag="dirt")
    usd.bind(usd.write_mesh(st, "/World/N", MeshData([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [3], [0, 1, 2])), mat)
    st.Save()
    s = summarise(tmp_path / "s.usda")
    assert s["broken_bindings"] == ["/World/M -> /World/Looks/Gone"]
    assert s["blank_images"] == ["textures/bake.png"]
    assert any("flat colour" in p for p in problems(s))
    assert UsdShade.Material(st.GetPrimAtPath("/World/Looks/Baked"))
