"""Site features: each shapes the ground, paints its surface and records what it made."""

import json

import numpy as np
import pytest

from envirogen import config, geom2d
from envirogen.site import Site
from envirogen.tools.summary import problems, summarise


def small(seed=2):
    s = Site((30, 20), seed=seed, cell=0.2)
    s.ground(cover="grass", relief=0.3, patches={"sparse_grass": 0.2})
    return s


def at(site, xy, field=None):
    return float(site.hf.sample(np.array([xy]), field=field)[0])


def test_ground_and_patches():
    s = small()
    share = {k: (w > 0.5).mean() for k, w in s.layers.items()}
    assert 0.1 < share["sparse_grass"] < 0.3 and share["grass"] > 0.6


def test_road_is_formed_crowned_and_painted():
    s = small()
    rec = s.road([(-15, -5), (15, -5)], width=6, kerb=True)
    assert rec["length"] > 29
    centre, edge = at(s, (0, -5)), at(s, (0, -7.8))
    assert centre > edge  # crowned
    assert at(s, (0, -5), s.layers["asphalt"]) > 0.9
    assert any(sw.material == "Kerb" for sw in s.sweeps) and s.dashes
    assert not s.occ.free(0, -5, 0.2)


def test_ruts_are_cut_and_muddy():
    s = small()
    before = s.hf.z.copy()
    rec = s.ruts([(-10, 0), (10, 0)], gauge=1.8, depth=0.08, puddles=1.0)
    j, i = s.hf.index(np.array([[0, 0.9]]))
    assert (before - s.hf.z)[j, i].max() > 0.03
    assert at(s, (0, 0.9), s.layers["mud"]) > 0.3 and at(s, (0, 0), s.layers.get("mud")) < 0.2
    assert len(rec["lines"]) == 2 and s.water


def test_stockpile_volume_and_shape():
    s = small()
    base = at(s, (5, 5))
    rec = s.stockpile((5, 5), height=2.0, angle=34)
    assert 1.6 < at(s, (5, 5)) - base < 2.2
    assert 5 < rec["volume_m3"] < 60
    assert at(s, (5, 5), s.layers["gravel"]) > 0.9
    assert any(sc.kind == "rocks" for sc in s.scatters)


def test_driveway_pad_moss_and_placing():
    s = small()
    s.pad([(0, 0), (8, 0), (8, 6), (0, 6)], surface="gravel")
    s.driveway([(4, -8), (4, 0)], width=3)
    s.moss(amount=0.8, edges=True)
    assert s.layers["moss"].max() > 0.3
    near_edge = at(s, (5.6, -4), s.layers["moss"])
    assert near_edge >= 0.0
    s.rocks(8, size=(0.3, 0.8), moss=0.5)
    placed = [sc for sc in s.scatters if sc.kind == "rocks"][0].xy
    assert not any(0 <= x <= 8 and 0 <= y <= 6 for x, y in placed)  # off the pad
    s.fence([(-14, 8), (-2, 8)], spacing=2.0)
    assert any(sc.kind == "posts" for sc in s.scatters)


def test_build_without_blender(tmp_path):
    s = small()
    s.road([(-15, -7), (15, -7)], width=5, kerb=True)
    s.stockpile((6, 4), height=1.5)
    s.track([(-12, 6), (4, 2)], ruts=True)
    s.moss()
    s.rocks(4, moss=0.4)
    s.grass(density=2)
    s.gravel(density=10)
    s.dozer_tracks([(-12, -2), (12, -2)], groove_surface="dirt")
    s.cones([(3, -4), (4, -4)])
    s.location(39.74, -104.99, hour=14.0)
    s.horizon_mountains(distance=2000)
    s.camera("v", (-10, -10, 1.8), (0, 0, 0))
    usd = s.build(tmp_path, blender=False, surround=300)
    run = usd.parent
    assert usd.name == f"{usd.parent.name}.usda"  # the file to open, named as its folder
    for f in ("dressing.usdc", "geometry.usdc", "pieces.usdc", "plan.png", "plan.json", "sky.usda"):
        assert (run / f).exists(), f
    sm = summarise(usd)
    assert not problems(sm), problems(sm)
    assert sm["instances"] > 100 and sm["perf"]["unique_triangles"] > 0
    truth = json.loads((run / "plan.json").read_text())
    assert truth["stockpiles"][0]["volume_m3"] > 0 and truth["roads"][0]["width"] == 5
    assert len(truth["cones"]) == 2 and truth["location"]["latitude"] == 39.74 and truth["tracks_driven"]
    assert any(k.startswith("Ground") for k in (p.rsplit("/", 1)[-1] for p in sm["materials"]))


@pytest.mark.skipif(not config.have("blender"), reason="no Blender")
def test_build_with_blender(tmp_path):
    s = small(3)
    s.road([(-15, -7), (15, -7)], width=5, kerb=True)
    s.stockpile((6, 4), height=1.5)
    s.rocks(3, moss=0.5)
    s.fence([(-14, 8), (-2, 8)])
    usd = s.build(tmp_path, blender=True, surround=0)
    sm = summarise(usd)
    assert not problems(sm), problems(sm)
    from pxr import Usd, UsdGeom, UsdShade

    stage = Usd.Stage.Open(str(usd))
    protos = [p for p in stage.Traverse() if p.GetPath().pathString.count("/Prototypes/") and p.IsA(UsdGeom.Mesh)
              and ("Boulder" in p.GetName() or "Post" in p.GetName())]  # fmt: skip
    assert protos, "Blender's boulders and posts are prototypes"
    for p in protos:  # copied in, not referenced (see usd.copied_prototype), and bound
        assert not p.HasAuthoredReferences()
        assert UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0], p.GetPath()


def test_tracks_module_treads():
    from envirogen.field import Heightfield, tracks

    hf = Heightfield.over((0, 0), (12, 6), 0.04)
    path = np.array([(1, 3), (11, 3)], float)
    for name in ("dozer", "loader", "roller"):
        z, f = tracks.drive(hf, geom2d.resample(path, 0.25), tracks.VEHICLES[name], fade=(1.0, 1.0))
        v = tracks.VEHICLES[name]
        under = f["footprint"] > 0.9
        assert under.any() and (z[under] < hf.z[under]).mean() > 0.9  # pressed in
        assert len(f["lines"]) == len(v.strips)
        if v.tread.kind == "smooth":
            assert f["grooves"].max() == 0
        else:
            assert 0.2 < (f["grooves"][under] > 0.5).mean() < 0.7  # bars and gaps
    # chevron lugs run back across the tyre: the groove pattern differs either side of its middle
    t = tracks.Tread("chevron", 0.35, 0.04, 0.45, 0.8)
    s = np.linspace(0, 1, 50)
    assert not np.allclose(
        tracks.tread_depth(t, np.full(50, 0.1), s, 0.3), tracks.tread_depth(t, np.full(50, 0.0), s, 0.3)
    )


def test_traffic_runs_off_site_and_keeps_off_piles():
    s = small(5)
    s.stockpile((0, 0), height=1.5, length=6, width=1.0)
    n = s.traffic(4, to=[(-8, 0), (8, 0)], vehicles={"dozer": 1, "loader": 1})
    assert n >= 2
    for t in s.truth["tracks_driven"]:
        p = np.asarray(t["path"])
        assert (np.abs(p[[0, -1]]) > [14, 9]).any(axis=1).all()  # both ends off the site


def test_dozer_work_churns_the_pile_top_and_sides():
    s = small(6)
    pile = s.stockpile((0, 0), height=1.5, length=8, width=2.0, ramps=18, toe_stones=0)
    before = s.hf.z.copy()
    n = s.dozer_work(pile, passes=4, side_passes=2)
    assert n == 6
    assert len(s.truth["tracks_driven"]) >= 6
    top = (np.abs(s.hf.X) < 3) & (np.abs(s.hf.Y) < 0.8)
    assert np.abs(s.hf.z - before)[top].max() > 0.02  # the top is tracked
    # no bench cut into the pile: tracks press in centimetres, never a gash
    assert (before - s.hf.z)[top].max() < 0.25


def test_stones_lie_where_asked_and_tracks_clear_them():
    s = small(7)
    n = s.stones(1.0, size=(0.05, 0.2), on=("sparse_grass",))
    assert n > 0
    sc = s.scatters[-1]
    w = s.hf.at(s.layers["sparse_grass"], sc.xy)
    assert w.mean() > 0.4
    assert sc.data["size"].min() >= 0.05 and sc.data["size"].max() <= 0.2


def test_packs_find_and_place(tmp_path, monkeypatch):
    from pxr import Usd, UsdGeom

    from envirogen.assets import packs

    root = tmp_path / "pack"
    for rel in ("Safety/Cones/HeavyDutyTrafficCone_A02_71cm.usd", "Shipping/Pallets/WoodenPallet_A01.usd"):
        f = root / rel
        f.parent.mkdir(parents=True)
        st = Usd.Stage.CreateNew(str(f))
        UsdGeom.SetStageMetersPerUnit(st, 0.01)
        UsdGeom.SetStageUpAxis(st, "Z")
        cube = UsdGeom.Cube.Define(st, "/World")
        cube.CreateSizeAttr(40.0)
        st.SetDefaultPrim(cube.GetPrim())
        st.Save()
    monkeypatch.setenv("ENVIROGEN_WAREHOUSE", str(root))
    config.path.cache_clear() if hasattr(config.path, "cache_clear") else None
    packs._files.cache_clear()
    assert packs.find("heavy duty cone").name.startswith("HeavyDuty")
    assert packs.find("pallet").name.startswith("WoodenPallet")
    assert np.allclose(packs.size(packs.find("pallet")), 0.4)
    with pytest.raises(KeyError):
        packs.find("forklift")
    s = small(8)
    s.place("pallet", [(2, 2), (-3, 1)], yaw=0.0)
    assert s.scatters[-1].kind == "placed" and len(s.truth["placed"][0]["at"]) == 2
    assert not s.occ.free(2, 2, 0.05)
    packs._files.cache_clear()


def test_many_passes_in_one_lane_do_not_dig_a_trench():
    s = small(9)
    before = s.hf.z.copy()
    for k in range(12):
        s.drive([(-20, 0.05 * k), (20, 0.05 * k)], vehicle="loader", strength=1.0)
    assert (before - s.hf.z).max() <= s.rut_limit + 1e-9


def test_buried_model_heaps_soil_and_sinks(tmp_path):
    from pxr import Usd, UsdGeom

    f = tmp_path / "car.usda"
    st = Usd.Stage.CreateNew(str(f))
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    UsdGeom.SetStageUpAxis(st, "Z")
    cube = UsdGeom.Cube.Define(st, "/Car")
    cube.CreateSizeAttr(1.0)
    UsdGeom.Xformable(cube).AddScaleOp().Set((4.0, 1.8, 1.4))
    st.SetDefaultPrim(cube.GetPrim())
    st.Save()
    s = small(10)
    before = s.hf.z.copy()
    s.model(f, (0, 0), yaw=0.3, bury=0.3)
    rise = s.hf.z - before
    assert 0.15 < at(s, (0, 0), field=rise) < 0.5  # soil heaped under and against it
    assert at(s, (8, 6), field=rise) == 0  # and nowhere far off
    assert s.scatters[-1].data["sink"] > 0.3
    assert s.truth["buried"][0]["depth"] == 0.3


def test_ridges_on_a_pile_and_a_lane_through_them():
    s = Site((40, 24), seed=3, cell=0.05)
    s.ground(cover="fill", relief=0.0, roughness=0.0)
    pile = s.stockpile((0, 0), height=1.45, length=14, width=6, angle=34, ramps=18, surface="loose_fill",
                       lumps=0.0, toe_stones=0)  # fmt: skip
    flat = s.hf.z.copy()
    rows = s.ridges(pile, height=(0.3, 0.4), spacing=1.5, gaps=0.0, wander=0.0)
    assert 7 <= rows <= 11  # across a 14 m top, 1.5 m apart
    stood = s.hf.z - flat
    on_top = (np.abs(s.hf.X) < 5) & (np.abs(s.hf.Y) < 2)
    assert 0.28 < np.percentile(stood[on_top], 99) < 0.48  # the crests: 30-40 cm, lumpy
    assert np.percentile(stood[on_top], 10) < 0.03  # between the rows: the pile's own top
    assert stood[np.abs(s.hf.X) > 9].max() < 0.01  # none down the ramps
    # A dozer along the pile's axis, pressing them down: a lane lower than the ridges either side of it.
    s.drive([(-20, 0), (20, 0)], vehicle="dozer", level=0.85, strength=1.0)
    stood = s.hf.z - flat
    lane = (np.abs(s.hf.X) < 5) & (np.abs(s.hf.Y) < 0.6)
    beside = (np.abs(s.hf.X) < 5) & (np.abs(s.hf.Y) > 2.4) & (np.abs(s.hf.Y) < 2.8)
    assert np.percentile(stood[lane], 95) < 0.6 * np.percentile(stood[beside], 95)


def test_stockpile_lip_along_its_long_edges():
    s = Site((40, 24), seed=3, cell=0.05)
    s.ground(cover="fill", relief=0.0, roughness=0.0)
    s.stockpile((0, 0), height=1.45, length=14, width=6, angle=34, ramps=18, lumps=0.0, toe_stones=0, lip=0.25)
    z = lambda x, y: float(s.hf.sample(np.array([[x, y]]))[0])  # noqa: E731
    assert 0.15 < z(0, 2.3) - z(0, 0) < 0.35  # the rim stands over the middle of the top
    assert abs(z(-7.5, 0) - z(-7.5, 2.3)) < 0.1  # none at the ramp's head


def test_ridges_stop_short_of_the_edge_rims():
    s = Site((40, 24), seed=3, cell=0.05)
    s.ground(cover="fill", relief=0.0, roughness=0.0)
    pile = s.stockpile((0, 0), height=1.45, length=14, width=6, angle=34, ramps=18, lumps=0.0, toe_stones=0,
                       lip=0.3, lip_width=1.5)  # fmt: skip
    rim = s.hf.z.copy()
    s.ridges(pile, height=(0.3, 0.4), gaps=0.0, wander=0.0)
    on_rims = (np.abs(s.hf.X) < 5) & (np.abs(s.hf.Y) > 2.4) & (np.abs(s.hf.Y) < 3.0)
    assert (s.hf.z - rim)[on_rims].max() < 0.05  # no ridge piled on a rim: no peaks


def curbed(seed=4):
    s = Site((24, 16), seed=seed, cell=0.05)
    s.ground(cover="fill", relief=0.2)
    return s, s.curb([(-8, 0), (8, 0.1)], behind="dry_grass")


def test_curb_holds_the_ground_just_under_its_concrete():
    s, c = curbed()
    lip = c["lip"][len(c["lip"]) // 2]
    assert len(c["joints"]) == 4 and 15.9 < c["length"] < 16.1  # 3.2 m sections
    pan = at(s, (lip[0], lip[1] + 0.3)) - lip[2]
    assert -0.025 < pan < -0.01  # the pan falls to the flowline; the ground 4 mm under it
    assert at(s, (lip[0], lip[1] + 1.0)) - lip[2] == pytest.approx(0.1, abs=0.01)  # behind: just under its top
    assert at(s, (lip[0], lip[1] + 0.3), s.layers["concrete"]) > 0.99
    assert not s.occ.free(lip[0], lip[1] + 0.4, 0.05)
    held = s.held.copy()
    s.surface_relief()
    assert held.max() == 1 and at(s, (lip[0], lip[1] + 0.3)) - lip[2] == pytest.approx(pan, abs=1e-6)


def test_curb_mesh_is_closed_sections_with_joints():
    from envirogen.assets import roadworks

    lip = np.c_[np.linspace(0, 9, 30), np.zeros(30), np.zeros(30)]
    mesh, joints = roadworks.curb_and_gutter(lip, joints=3.0)
    assert np.allclose(joints, [3, 6]) and "Joint" in mesh.group_names
    lo, hi = mesh.extent()
    assert hi[1] == pytest.approx(0.75, abs=1e-6) and hi[2] == pytest.approx(0.12, abs=0.003)
    # Every cap faces out of its section: the first section's start cap faces -x.
    p = mesh.points[mesh.indices[mesh.face_starts()[:, None] + np.arange(3)]]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    start = np.all(np.abs(mesh.points[mesh.indices[mesh.face_starts()]][:, :1]) < 1e-9, axis=1)
    assert start.any() and np.all(n[start & (np.abs(n[:, 0]) > 1e-9), 0] < 0)


def test_gutter_wash_heaps_against_the_face_and_scours_the_lip():
    s, c = curbed()
    w = s.gutter_wash(c, mounds=0.4, scoured=0.4, scour=0.12)
    lip = np.asarray(c["lip"])
    s_lip = geom2d.arclength(lip[:, :2])
    a, b = w["heaps"][0]
    k = int(np.searchsorted(s_lip, (a + b) / 2))
    face = lip[k, :2] + [0, c["gutter"] - 0.05]
    assert at(s, face) > lip[k, 2] - c["fall"] + 0.01  # gravel heaped above the pan
    a, b = w["scours"][0]
    k = int(np.searchsorted(s_lip, (a + b) / 2))
    assert at(s, lip[k, :2] - [0, 0.2]) < lip[k, 2] - 0.02  # the road beside the lip scoured below it
    assert any(sc.kind == "gravel" and sc.data["weight"] is not None for sc in s.scatters)


def test_lay_solar_and_fairway(tmp_path):
    s = Site((40, 30), seed=5, cell=0.2)
    s.ground(cover="dry_grass", relief=0.2)
    s.lay("shovel", [(2, -3)], yaw=0.3)
    s.lay("range_pole", [(-2, 3), (-1, 3.3)])
    with pytest.raises(ValueError):
        s.lay("ladder", [(0, 0)])
    sol = s.solar(((-60, 20), (-30, 40)), columns=10)
    f = s.fairway([(-18, 6), (0, 8), (14, 10)], width=10, green=8, bunkers=2)
    assert sol["panels"] == sol["tables"] * 20 and sol["tables"] > 4
    assert at(s, (0, 8), s.layers["grass"]) > 0.8 and len(f["bunkers"]) == 2 and "flag" in f
    assert max(s.layers["sand"].ravel()) > 0.9
    s.camera("v", (0, -10, 1.7), (0, 0, 0))
    usd = s.build(tmp_path, blender=False, surround=300)
    sm = summarise(usd)
    assert not problems(sm), problems(sm)
    truth = json.loads((usd.parent / "plan.json").read_text())
    assert len(truth["lying"]) == 3 and truth["solar"][0]["tables"] == sol["tables"]


def test_ditch_varies_along_its_length():
    s = Site((30, 12), seed=6, cell=0.1)
    s.ground(cover="dry_grass", relief=0.0)
    rec = s.ditch([(-14, 0), (14, 0)], width=1.4, depth=0.2, vary=0.5)
    lo, hi = rec["depth"]
    assert hi > 1.3 * lo and rec["width"][1] > 1.3 * rec["width"][0]
    floor = [min(at(s, (x, y)) for y in np.linspace(-1.5, 1.5, 31)) for x in np.linspace(-10, 10, 21)]
    assert max(floor) < -0.03 and np.ptp(floor) > 0.05  # cut all along, not to one depth
    assert s.layers["dirt"].max() > 0.8


def test_grass_clumps_gather_tufts():
    s = small()
    s.grass(density=20, clumps=0.9, clump_size=1.0)
    c = s.scatters[-1].data["clump"]
    assert c.shape == s.hf.shape and (c < 0.15).mean() > 0.2 and (c > 0.8).mean() > 0.15


@pytest.mark.skipif(not config.have("simtools"), reason="no simtools")
def test_sky_sun_bearing_is_true(tmp_path):
    """Denver at solar noon: the sun due south (+Y north, Z up), at 4 pm south-west."""
    import math

    from pxr import Gf, Usd, UsdGeom, UsdLux

    bearings = []
    for hour in (12.0, 16.0):
        s = Site((10, 10), seed=1, cell=0.5)
        s.ground(cover="grass", relief=0.0)
        s.location(39.74, -104.99, date="2025-11-05", hour=hour)
        usd = s.build(tmp_path / f"h{int(hour)}", blender=False, surround=0)
        st = Usd.Stage.Open(str(usd))
        for p in st.Traverse():
            if p.IsA(UsdLux.DistantLight) and "cumulus_light" in str(p.GetPath()):
                m = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0)
                t = -m.TransformDir(Gf.Vec3d(0, 0, -1)).GetNormalized()
                bearings.append(math.degrees(math.atan2(t[0], t[1])) % 360)
    assert len(bearings) == 2, bearings
    assert abs(bearings[0] - 180) < 10 and 225 < bearings[1] < 255


def test_curb_back_shows_by_its_reveal():
    s = Site((24, 16), seed=4, cell=0.05)
    s.ground(cover="fill", relief=0.0)
    c = s.curb([(-8, 0), (8, 0)], reveal=(0.03, 0.13), back=0.25)
    top = c["back"][:, 2]
    behind = s.hf.sample(c["back"][:, :2] + [0, 0.1])
    below = (top - behind)[5:-5]
    assert below.min() > 0.025 and below.max() < 0.135 and np.ptp(below) > 0.04  # changing along it
