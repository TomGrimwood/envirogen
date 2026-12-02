import numpy as np
from PIL import Image
from pxr import Gf, Usd, UsdGeom

from envirogen.tools import ab


def _scene(path, cams):
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.Xform.Define(stage, "/World")
    for name, x in cams.items():
        cam = UsdGeom.Camera.Define(stage, f"/World/Cameras/{name}")
        cam.AddTranslateOp().Set(Gf.Vec3d(x, 0, 1.6))
        cam.CreateFocalLengthAttr(28.0)
    stage.Save()
    return path


def test_b_is_seen_from_as_cameras_even_ones_it_has_not(tmp_path):
    a = _scene(tmp_path / "a.usda", {"near": 1.0, "history_scrape": 5.0})
    b = _scene(tmp_path / "b.usda", {"near": 9.0})
    made = ab.with_cameras(b, a, ["near", "history_scrape"], tmp_path / "b_seen.usda")
    stage = Usd.Stage.Open(str(made))
    assert not stage.GetPrimAtPath("/World/Cameras/near").IsActive()  # its own: off
    cache = UsdGeom.XformCache()
    for name, x in (("near", 1.0), ("history_scrape", 5.0)):
        cam = stage.GetPrimAtPath(f"/ABCameras/{name}")
        assert cam.IsValid() and UsdGeom.Camera(cam).GetFocalLengthAttr().Get() == 28.0
        assert cache.GetLocalToWorldTransform(cam).ExtractTranslation()[0] == x


def test_renders_gone_wrong_are_said_and_pairs_are_put_side_by_side(tmp_path):
    for side, colours in (
        ("A", {"v": (120, 100, 80), "w": (120, 100, 80)}),
        ("B", {"v": (230, 20, 25), "w": (90, 90, 90)}),
    ):
        (tmp_path / side).mkdir()
        for name, c in colours.items():
            im = np.full((72, 128, 3), c, np.uint8)
            if side == "A":
                im[::7] = 30  # something in view
            Image.fromarray(im).save(tmp_path / side / f"{name}.png")
    said = ab.problems(tmp_path / "A") + ab.problems(tmp_path / "B")
    assert any("v.png" in s and "red" in s for s in said) and any("w.png" in s and "flat" in s for s in said)
    assert not ab.problems(tmp_path / "A")
    files = ab.mosaic(tmp_path / "A", tmp_path / "B", ["v", "w"], tmp_path, labels=("before", "after"))
    assert files == [tmp_path / "ab.jpg"] and Image.open(files[0]).width == 2 * 760 + 8


def test_the_ground_blends_four_surfaces_a_tile_any_number_across_it():
    from envirogen.looks.ground import blend_losses, ground_groups

    shape = (40, 40)
    names = ["fill", "loose_fill", "dirt", "dry_grass", "dark_soil"]
    weights = {n: np.zeros(shape) for n in names}
    weights["fill"][:] = 0.9
    for k, n in enumerate(names[1:4]):  # stripes of three more, 5 m wide
        weights[n][:, k * 10 : k * 10 + 10] = 0.6
    weights["dark_soil"][10:30, 30:40] = 0.8  # and a fifth, away from them: five across the site
    dominant = np.argmax(np.stack([weights[n] for n in names]), axis=0)
    of_cell, groups = ground_groups(weights, dominant, names, cell=0.5)
    assert blend_losses(of_cell, groups, weights, cell=0.5) == []  # four or fewer in any one tile
    assert len(groups) > 1 and all(len(g[1]) <= 4 for g in groups)  # its own four, tile by tile
    # All five in the same place: the least of them is cut off there, and said.
    for n in names[1:]:
        weights[n][0:20, 0:20] = 0.5
    weights["dark_soil"][0:20, 0:20] = 0.4
    of_cell, groups = ground_groups(weights, dominant, names, cell=0.5)
    said = blend_losses(of_cell, groups, weights, cell=0.5)
    assert len(said) == 1 and said[0].startswith("dark_soil cut off") and "100 m²" in said[0]
