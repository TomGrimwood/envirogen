import json

import pytest
from pxr import Sdf, Usd, UsdGeom, UsdShade

from envirogen import tagging
from envirogen.usd import tags


def _scene(tmp_path):
    """A downloaded tree (outside the scene's folder) instanced twice, a ground, two of the
    scene's own materials (one with a tag RTX does not know), and the root file over them."""
    pack = tmp_path / "packs" / "Oak.usda"
    pack.parent.mkdir()
    stage = Usd.Stage.CreateNew(str(pack))
    root = UsdGeom.Xform.Define(stage, "/Root")
    stage.SetDefaultPrim(root.GetPrim())
    UsdShade.Material.Define(stage, "/Root/Looks/Oak_bark_Mat")
    UsdShade.Material.Define(stage, "/Root/Looks/Mat2")  # says nothing of itself
    UsdGeom.Mesh.Define(stage, "/Root/Trunk")
    stage.Save()
    scene = tmp_path / "Yard"
    scene.mkdir()
    stage = Usd.Stage.CreateNew(str(scene / "dressing.usda"))
    UsdGeom.Xform.Define(stage, "/World")
    for name in ("Oak_1", "Oak_2"):
        tree = UsdGeom.Xform.Define(stage, f"/World/Trees/{name}").GetPrim()
        tree.GetReferences().AddReference("../packs/Oak.usda")
        tree.SetInstanceable(True)
    UsdGeom.Mesh.Define(stage, "/World/Ground")
    tags.nonvisual(UsdShade.Material.Define(stage, "/World/Looks/GroundDirt").GetPrim(), "dirt")
    old = UsdShade.Material.Define(stage, "/World/Looks/Window").GetPrim()
    for name, value in (("base", "glass"), ("coating", "none")):  # as an old generator wrote it
        old.CreateAttribute(f"{tags.NV}:{name}", Sdf.ValueTypeNames.Token, custom=True).Set(value)
    stage.Save()
    root_file = scene / "Yard.usda"
    layer = Sdf.Layer.CreateNew(str(root_file))
    layer.subLayerPaths = ["./dressing.usda"]
    layer.defaultPrim = "World"
    layer.Save()
    return root_file, pack


def _base(stage, path):
    return stage.GetPrimAtPath(path).GetAttribute(f"{tags.NV}:base").Get()


def test_everything_is_tagged_and_nothing_downloaded_is_written(tmp_path):
    root_file, pack = _scene(tmp_path)
    was = pack.read_text()
    report = tagging.tag(root_file)
    assert pack.read_text() == was  # the download is as it came
    stage = Usd.Stage.Open(str(root_file))
    # inside the instanced trees, through a wrapper the scene now references
    assert _base(stage, "/World/Trees/Oak_1/Looks/Oak_bark_Mat") == "bark"
    assert _base(stage, "/World/Trees/Oak_2/Looks/Mat2") == "leaf_grass"  # a tree's: by what it belongs to
    assert report["wrapped"] and (root_file.parent / "tagged").is_dir()
    assert "tagged/" in (root_file.parent / "dressing.usda").read_text()
    # the scene's own: kept when right, put right when RTX would not know it
    assert _base(stage, "/World/Looks/GroundDirt") == "dirt"
    assert _base(stage, "/World/Looks/Window") == "clear_glass"
    assert report["renamed"] == 1 and report["kept"] == 1
    # classes: the trees as a group, the ground
    labels = stage.GetPrimAtPath("/World/Trees").GetAttribute("semantics:labels:class").Get()
    assert list(labels) == ["tree"]
    assert list(stage.GetPrimAtPath("/World/Ground").GetAttribute("semantics:labels:class").Get()) == ["ground"]
    assert json.loads((root_file.parent / "tags.json").read_text())["classes"]["tree"] == 1


def test_tagging_again_changes_nothing(tmp_path):
    root_file, _ = _scene(tmp_path)
    tagging.tag(root_file)
    first = {p.name: p.read_text() for p in root_file.parent.rglob("*.usda")}
    report = tagging.tag(root_file)
    assert {p.name: p.read_text() for p in root_file.parent.rglob("*.usda")} == first
    assert not report["unknown"]


def test_decided_materials_come_before_the_name_rules(tmp_path, monkeypatch):
    root_file, _ = _scene(tmp_path)
    table = tmp_path / "materials.json"
    table.write_text(json.dumps({"Oak/Mat2": ["bark", "none"], "Window": ["frosted_glass", "none"]}))
    monkeypatch.setattr(tagging, "DECIDED_FILE", table)
    tagging.tag(root_file)
    stage = Usd.Stage.Open(str(root_file))
    assert _base(stage, "/World/Trees/Oak_1/Looks/Mat2") == "bark"
    assert _base(stage, "/World/Looks/Window") == "frosted_glass"


@pytest.mark.parametrize(
    ("names", "want"),
    [
        (("spruceneedles_v1_mat",), ("leaf_grass", "none")),
        (("TreeBark_07",), ("bark", "none")),
        (("fallleaves",), ("dead_leaf_grass", "none")),
        (("_65_tgx26_580_metalPainted_mat",), ("steel", "paint")),
        (("wheel_tyre",), ("rubber", "none")),
        (("SkyMaterial",), False),
        (("Plastic_Cone",), ("plastic", "none")),
    ],
)
def test_names_say_what_a_material_is(names, want):
    assert tagging.made_of(*names) == want


@pytest.mark.parametrize(
    ("name", "want"),
    [
        ("Gravel", "rock"),
        ("Gravestones", "gravestone"),
        ("Graffitid_Toyota_Wagon_9", "vehicle"),
        ("Trees", "tree"),
        ("HeavyDutyTrafficCone_A02_71cm_PR_V_NVD", "traffic_cone"),
        ("Pegs", "survey_marker"),
        ("Curbs", "curb"),
    ],
)
def test_names_say_what_an_object_is(name, want):
    assert tagging.kind_of(name) == want


def test_old_tag_names_are_put_right_and_unknown_ones_refused():
    assert tags.valid("glass") == ("clear_glass", "none", ("none",))
    assert tags.valid("painted_wood") == ("wood", "paint", ("none",))
    assert tags.valid("plastic", "retroreflective") == ("plastic", "none", ("retroreflective",))
    with pytest.raises(ValueError):
        tags.valid("unobtainium")
