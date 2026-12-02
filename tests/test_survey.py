import json

import numpy as np
from pxr import Usd

from envirogen.export import strider
from envirogen.site import Site


def test_survey_marks_are_built_on_the_final_ground_and_exported_as_points_of_interest(tmp_path):
    site = Site((30.0, 20.0), seed=2, cell=0.1)
    site.ground(cover="fill", relief=0.3, roughness=0.05)
    site.worked(passes=4)
    assert site.targets([(-8, -4), (8, 5)]) == ["GCP1", "GCP2"]
    assert site.pegs([(-10, 6), (-5, 6), (0, 6)]) == ["PEG1", "PEG2", "PEG3"]
    site.trig((9, -6), refs=3)
    site.location(39.74, -104.99, altitude=1609.0, geoid=-16.9)
    site.camera("look", (-12, -8, 1.7), (0, 0, 0))
    usd = site.build(tmp_path, blender=False, surround=0)
    truth = json.loads((usd.parent / "plan.json").read_text())
    # Each mark where it was built: on the ground's final surface (after its relief).
    for t in truth["targets"]:
        x, y, z = t["centre"]
        assert abs(z - float(site.hf.sample(np.array([[x, y]]))[0])) < 1e-3 and t["size_m"] == 0.6
    tops = [p["top"] for p in truth["pegs"]]
    assert all(abs(top[2] - float(site.hf.sample(np.array([top[:2]]))[0]) - 0.55) < 1e-3 for top in tops)
    trig = truth["trig"]
    assert trig["mast_top"][2] > trig["mark"][2] + 3 and len(trig["reference_marks"]) == 3
    # The scene says where it is.
    stage = Usd.Stage.Open(str(usd))
    site_prim = stage.GetPrimAtPath("/World/Site")
    assert "OmniWGS84ReferencePositionAPI" in site_prim.GetMetadata("apiSchemas").explicitItems
    assert stage.GetPrimAtPath("/World/Survey/Targets0").IsValid()
    # strider's ready-made folder: the area, the marks as points of interest, the cameras.
    said = json.loads(strider.write(usd).read_text())
    assert said["scene"] == f"../{usd.name}" and said["version"] == 1
    x0, y0, z0, x1, y1, z1 = said["bounds"]
    assert (x0, y0, x1, y1) == (-15.0, -10.0, 15.0, 10.0) and z0 < z1 <= z0 + 100
    ids = [p["id"] for p in said["pois"]]
    assert ids[:5] == ["GCP1", "GCP2", "PEG1", "PEG2", "PEG3"] and "TRIG" in ids and "TRIG_RM3" in ids
    gcp1 = said["pois"][0]
    assert gcp1["kind"] == "look" and gcp1["look_at"] == [round(v, 4) for v in truth["targets"][0]["centre"]]
    assert len(gcp1["stand"]) == 4 and next(p for p in said["pois"] if p["id"] == "TRIG")["must"]
    assert said["viewpoints"][0]["name"] == "look" and len(said["viewpoints"][0]["eye"]) == 3


def test_components_layer_a_trench_through_worked_ground_by_a_forest_edge(tmp_path):
    site = Site((40.0, 24.0), seed=3, cell=0.1)
    site.ground(cover="fill", relief=0.2, roughness=0.04)
    site.worked(passes=4)
    forest = site.forest(((6, -12), (20, 12)), density=0.02, understory=0.002, logs=0.01)
    assert forest["trees"] > 0 and forest["logs"] > 0
    before = site.hf.z.copy()
    rec = site.trench([(-18, -2), (0, -1), (4, 4)], depth=1.2, plates=(6.0,), pipe=0.08, weeks=3.0)
    assert rec["spoil"]["height"] > 0.3 and rec["spoil"]["volume_m3"] > 10
    on_line = np.array([[-10.0, -1.55]])  # on the trench's line: dug about its depth
    assert 0.9 < float(site.hf.sample(on_line, field=before - site.hf.z)[0]) < 1.4
    site.targets([(-14, 6)])
    usd = site.build(tmp_path, blender=False, surround=0)
    truth = json.loads((usd.parent / "plan.json").read_text())
    t = truth["trenches"][0]
    assert len(t["floor"]) == len(t["path"]) and t["pipe_invert"] and len(t["plates"]) == 1
    stage = Usd.Stage.Open(str(usd))
    for where in ("/World/Trench0/Plates", "/World/Trench0/Barriers", "/World/Trench0/Pipe"):
        assert any(str(p.GetPath()).startswith(where) for p in stage.Traverse()), where
    assert any("/World/Forest/Logs" in str(p.GetPath()) for p in stage.Traverse())
