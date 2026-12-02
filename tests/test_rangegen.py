"""rangegen: the sensor ranges built, each a USD scene with what is where on record in it."""

import rangegen
from pxr import Usd, UsdGeom, UsdShade


def _labelled(stage, taxonomy):
    """Each prim labelled in `taxonomy` (UsdSemantics), by its label."""
    found = {}
    for prim in stage.Traverse(Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)):
        said = prim.GetAttribute(f"semantics:labels:{taxonomy}")
        if said and said.Get():
            found[said.Get()[0]] = prim
    return found


def _base(prim):
    material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    return material.GetPrim().GetAttribute("omni:simready:nonvisual:base").Get()


def test_the_ranges_are_built_with_a_sensor_mount_and_what_is_where(tmp_path):
    sphere, lane, *_ = rangegen.build(out=tmp_path)  # and the lab, the bench, the lab site
    assert sphere == tmp_path / "SensorSphere" / "SensorSphere.usda"
    for scene in (sphere, lane):
        stage = Usd.Stage.Open(str(scene))
        assert stage.GetPrimAtPath("/World/Frames/SensorMount").IsA(UsdGeom.Xform)
    assert sorted(p.name for p in sphere.parent.iterdir()) == ["SensorSphere.usda", "sphere.png"]
    assert "angle_sphere" in _labelled(Usd.Stage.Open(str(sphere)), "range")
    held = Usd.Stage.Open(str(lane))  # its prims live as long as it does
    targets = _labelled(held, "target")
    assert {"checkerboard", "retroreflective", "green_window", "wall"} <= set(targets)
    assert _base(targets["green_window"]) == "clear_glass"
    assert len(targets["wall"].GetAttribute("points").Get()) == 4
    assert targets["wall"].GetAttribute("visibility").Get() == "invisible"  # no sensor sees it


def test_the_green_window_is_forestgens_glass_written_beside_the_lane(tmp_path):
    (lane,) = rangegen.build(("lane",), out=tmp_path)
    assert (lane.parent / "StainedGlass.mdl").is_file() and (lane.parent / "window_glass.png").is_file()
    stage = Usd.Stage.Open(str(lane))
    material = UsdShade.Material(stage.GetPrimAtPath("/World/Looks/green_window"))
    assert material.GetSurfaceOutput("mdl").HasConnectedSource()
    assert material.GetPrim().GetAttribute("omni:simready:nonvisual:base").Get() == "clear_glass"


def test_the_lab_has_real_tags_and_codes_on_stands_and_glass_with_targets_behind(tmp_path):
    import cv2
    import numpy as np
    from PIL import Image

    (lab,) = rangegen.build(("lab",), out=tmp_path)
    stage = Usd.Stage.Open(str(lab))
    names = _labelled(stage, "target")
    assert {"apriltags", "charuco", "qr_codes", "colour_checker", "mirror", "T01"} <= set(names)
    assert _base(names["acrylic"]) == "plexiglass" and "clear_glass_tags" in names
    # the AprilTags are tag36h11 that OpenCV reads back, ids from 0
    picture = np.asarray(Image.open(lab.parent / "apriltags.png").convert("L"))
    family = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    _, ids, _ = cv2.aruco.ArucoDetector(family).detectMarkers(picture)
    assert sorted(ids.ravel()) == list(range(12))
    # every tag in the lab is on record once, with four corners
    tags = _labelled(stage, "apriltag")
    assert "tag36h11:0" in tags and all(len(p.GetAttribute("points").Get()) == 4 for p in tags.values())
    # and the QR codes say what they were made from (zxing reads them; OpenCV 5's reader does not)
    import zxingcpp

    texts = sorted(r.text for r in zxingcpp.read_barcodes(Image.open(lab.parent / "qr_codes.png")))
    assert texts == [f"strider lab {c}" for c in "ABCD"]
    assert stage.GetPrimAtPath("/World/Stands/apriltags_pole").IsValid()


def test_the_bench_s_cards_each_look_the_same_size_and_fit_the_narrowest_lidars(tmp_path):
    import math

    from rangegen import bench, sphere

    cards = bench.cards()
    assert len(cards) == len(bench.REFLECTANCES) * len(bench.ANGLES) * len(bench.DISTANCES)
    for t in cards:
        az, el = sphere.angles(__import__("numpy").array(t.at))
        assert abs(float(az)) < 26.4 and -3.0 < float(el) < 6.5  # in 53 by 12 degrees, raised
        assert t.at[2] - t.size[1] / 2 > -1.6 and t.at[2] + t.size[1] / 2 < 4.5 - 1.6  # in the room
        metres = math.dist((0, 0, 0), t.at)
        seen = t.size[0] * math.cos(math.radians(t.turn)) / metres  # turned: wider, the same seen
        assert seen == __import__("pytest").approx(2 * math.tan(math.radians(0.99)), rel=1e-6)
    assert {t.base for t in cards} == {"calibration_lambertian"}
    assert sorted({t.colour[0] for t in cards}) == [p / 100 for p in bench.REFLECTANCES]
    made = bench.write(tmp_path / "ReflectanceBench")
    from pxr import Usd

    stage = Usd.Stage.Open(str(made))
    said = stage.GetPrimAtPath("/World/Targets").GetAttribute("semantics:labels:range").Get()
    assert list(said) == ["reflectance_bench"]


def test_the_lab_site_is_a_bay_of_worksite_with_its_things_annotated(tmp_path):
    from pxr import Usd, UsdGeom
    from rangegen import labsite

    stage = Usd.Stage.Open(str(labsite.write(tmp_path / "LabSite")))
    said = {
        p.GetName(): list(p.GetAttribute("semantics:labels:class").Get())
        for p in Usd.PrimRange(stage.GetPrimAtPath("/World/Features"))
        if p.GetAttribute("semantics:labels:class")
    }
    classes = {c for v in said.values() for c in v}
    assert {"road", "dirt", "gravel", "sand", "topsoil", "rocks", "traffic_cone", "spade"} <= classes
    assert {"manhole", "scrap_metal", "road_marking"} <= classes
    bases = {
        look.GetAttribute("omni:simready:nonvisual:base").Get()
        for look in stage.GetPrimAtPath("/World/Features/Site/Looks").GetChildren()
    }
    assert {"dirt", "gravel", "asphalt", "stone", "steel", "wood", "plastic"} <= bases
    marks = [p.GetName() for p in stage.GetPrimAtPath("/World/Measurement_Points").GetChildren()]
    assert marks[0] == "M_01_heap_top" and marks[-1].endswith("Look_along_x_axis_to_pothole")
    # In its own bay, past the partition, the sensors' mount there with it.
    box = (
        UsdGeom.BBoxCache(0, ["default", "render"])
        .ComputeWorldBound(stage.GetPrimAtPath("/World/Features/Site"))
        .ComputeAlignedRange()
    )
    assert box.GetMin()[0] > labsite.lab.RIGHT + 0.2
    mount = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Frames/SensorMount"))
    assert mount.ComputeLocalToWorldTransform(0).ExtractTranslation()[0] > labsite.lab.RIGHT
    # The manhole stands proud of the road; the floor never shows in the pothole.
    assert labsite.PROUD == 0.25 and labsite.LIFT > labsite.HOLE_DEPTH
