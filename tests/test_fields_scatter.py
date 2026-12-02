import numpy as np

from envirogen import geom2d
from envirogen.field import Heightfield, ValueNoise, fbm2, ops, perlin3
from envirogen.scatter import Occupancy, WalkGrid, poisson_disk, spaced, throw
from envirogen.seeds import Seeds


def plane():
    return Heightfield.from_function((0, 0), (20, 10), 0.5, lambda x, y: 0.1 * x + 0.2 * y + 1)


def test_heightfield_sample_normal_on_a_plane():
    hf = plane()
    P = np.array([[3.3, 4.7], [10.0, 2.25]])
    assert np.allclose(hf.sample(P), 0.1 * P[:, 0] + 0.2 * P[:, 1] + 1)
    n = hf.normal(P)
    expect = np.array([-0.1, -0.2, 1]) / np.linalg.norm([-0.1, -0.2, 1])
    assert np.allclose(n, expect)
    assert hf.shape == (21, 41) and tuple(hf.hi) == (20, 10)
    m = hf.to_mesh()
    assert m.n_points == 21 * 41 and m.n_faces == 20 * 40


def test_noise_ranges_and_seeding():
    P = np.random.default_rng(0).uniform(-50, 50, (2000, 3))
    v = perlin3(P)
    assert v.min() > -1.5 and v.max() < 1.5 and v.std() > 0.1
    a, b = ValueNoise(1).fbm(P[:, 0], P[:, 1]), ValueNoise(2).fbm(P[:, 0], P[:, 1])
    assert not np.allclose(a, b) and np.abs(a).max() <= 1
    assert np.abs(fbm2(P[:, 0], P[:, 1], scale=10)).max() < 1.6


def test_seeds_are_named_and_stable():
    s = Seeds(3)
    assert s.rng("gravel").random() == Seeds(3).rng("gravel").random()
    assert s.rng("gravel").random() != s.rng("grass").random()
    assert s.int("x", 1) != s.int("x", 2)


def test_corridor_cut_depth_and_fields():
    hf = Heightfield.over((0, 0), (30, 10), 0.25)
    path = np.array([[2, 5], [28, 5]])
    z, f = ops.corridor(hf, path, ops.trapezoid(0.4, 1.5, 0.1), reach=1.0, mode="cut", level=0.0, ends="square")
    mid = hf.sample(np.array([[15, 5]]), field=z)[0]
    assert np.isclose(mid, -1.5)
    assert np.isclose(hf.sample(np.array([[15, 8]]), field=z)[0], 0.0)  # untouched beyond reach
    assert np.isclose(hf.sample(np.array([[15, 6]]), field=f["offset"])[0], 1.0)  # left of the line is +
    assert f["weight"].max() == 1.0


def test_corridor_set_road_meets_ground():
    hf = Heightfield.from_function((0, 0), (40, 20), 0.25, lambda x, y: 0.3 * (y - 10))
    z, _ = ops.corridor(hf, np.array([[0, 10], [40, 10]]), ops.road(2.0), reach=2.0, mode="set", level=0.0, batter=2.0,
                        ends="open")  # fmt: skip
    assert abs(hf.sample(np.array([[20, 10]]), field=z)[0]) < 1e-6
    assert np.isclose(hf.sample(np.array([[20, 18]]), field=z)[0], hf.sample(np.array([[20, 18]]))[0])


def test_thermal_erosion_relaxes_a_step():
    z = np.zeros((20, 20))
    z[:, 10:] = 2.0
    out = ops.thermal_erode(z, 0.1, talus_deg=40, iters=60)
    assert np.isclose(out.sum(), z.sum())
    assert np.abs(np.diff(out, axis=1)).max() < 2.0


def test_dominant_layers():
    idx, names = ops.dominant({"grass": np.array([0.9, 0.1, 0]), "mud": np.array([0.1, 0.8, 0])}, default="mud")
    assert names == ["grass", "mud"] and idx.tolist() == [0, 1, 1]


def test_occupancy_gap_and_clear_ways():
    occ = Occupancy(gap=1.0, cell=1.0)
    occ.add(0, 0, 0.5, crown=3.0)
    assert not occ.free(1.7, 0, 0.3)  # needs 0.5 + 0.3 + 1.0
    assert occ.free(1.7, 0, 0.3, gap=0.0)
    assert occ.free(2.0, 0, 0.4)
    occ.keep_clear((5, -10), (5, 10), 1.0)
    assert not occ.free(5.5, 3, 0.1)
    assert occ.data["crown"][0] == 3.0
    ok = occ.free_many(np.array([[1.7, 0], [3, 0], [5.2, 0]]), 0.3)
    assert ok.tolist() == [False, True, False]
    assert not occ.free_capsule((-3, 0.6), (3, 0.6), 0.1)


def test_throw_keeps_gaps():
    rng = np.random.default_rng(0)
    occ = Occupancy(gap=0.5)
    placed = throw(rng, occ, 200, sample=lambda r: r.uniform(0, 30, 2), radius=0.4)
    xy = np.array([(x, y) for x, y, _ in placed])
    d = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1)) + np.eye(len(xy)) * 99
    assert d.min() >= 1.3 - 1e-9 and len(placed) > 100


def test_poisson_and_spaced_respect_radius():
    rng = np.random.default_rng(2)
    P = poisson_disk(rng, (0, 0), (20, 20), 1.0)
    d = np.hypot(*(P[:, None] - P[None]).transpose(2, 0, 1)) + np.eye(len(P)) * 99
    assert d.min() >= 1.0 - 1e-9 and len(P) > 150
    Q = rng.uniform(0, 10, (500, 2))
    keep = spaced(Q, 1.0)
    K = Q[keep]
    d = np.hypot(*(K[:, None] - K[None]).transpose(2, 0, 1)) + np.eye(len(K)) * 99
    assert d.min() >= 1.0


def test_walkgrid_routes_round_a_wall():
    wg = WalkGrid((0, 0), (20, 20), cell=0.25)
    wg.block_capsule((10, 0), (10, 15), 0.3)
    path = wg.route((5, 5), (15, 5), body=0.3)
    assert path is not None
    assert path[:, 1].max() > 15  # went round the end
    wg.block_capsule((10, 15), (10, 20), 0.3)
    assert wg.route((5, 5), (15, 5), body=0.3) is None
    wg.clear_capsule((8, 5), (12, 5), 1.0)  # a crossing
    assert wg.route((5, 5), (15, 5), body=0.3) is not None


def test_geom2d():
    path = np.array([[0, 0], [10, 0], [10, 10]])
    assert geom2d.length(path) == 20
    r = geom2d.resample(path, 1.0)
    assert len(r) == 21 and np.allclose(r[-1], [10, 10])
    d, s = geom2d.polyline_dist(np.array([[5, 2], [12, 5]]), path, signed=True)
    assert np.allclose(d, [2, -2]) and np.allclose(s, [5, 15])
    zig = np.c_[np.linspace(0, 10, 50), 0.01 * np.sin(np.arange(50))]
    assert len(geom2d.simplify(zig, 0.05)) == 2
    assert geom2d.inside_polygon(np.array([[1, 1], [5, 5]]), np.array([[0, 0], [2, 0], [2, 2], [0, 2]])).tolist() == [
        True,
        False,
    ]


def test_mound_max_only_raises_under_itself():
    hf = Heightfield.over((0, 0), (20, 10), 0.25)
    hf.z[:, :8] = -1.0  # a ditch along one side, lower than the mound's base
    z, foot = ops.mound(hf, (14, 5), height=2.0, top=0.5, foot=3.0, mode="max")
    assert np.all(z[:, :8] == -1.0)  # the ditch is not filled
    assert np.isclose(z.max(), 2.0) and foot.max() == 1.0 and foot[0, 0] == 0.0
    vol = (z - hf.z).sum() * hf.cell**2
    assert 5 < vol < 30  # a 2 m pile 6 m across, not the whole site lifted


def test_polyline_dist_near_matches_exact_within_reach():
    rng = np.random.default_rng(3)
    t = np.linspace(0, 6, 40)
    path = np.c_[t * 5, np.sin(t) * 4]
    P = rng.uniform([-2, -6], [32, 6], (4000, 2))
    d_exact, s_exact = geom2d.polyline_dist(P, path, signed=True)
    d_fast, s_fast = geom2d.polyline_dist_near(P, path, 2.0, signed=True)
    near = np.abs(d_exact) < 2.0
    assert near.sum() > 200
    assert np.allclose(d_fast[near], d_exact[near], atol=2e-3)
    assert np.allclose(s_fast[near], s_exact[near], atol=0.05)
    assert (np.abs(d_fast[~near]) >= 2.0 - 1e-6).all()


def test_corridor_off_the_grid_changes_nothing():
    from envirogen.field import Heightfield, ops

    hf = Heightfield.over((0, 0), (10, 10), 0.1)
    z, f = ops.corridor(hf, np.array([[30.0, 30.0], [40.0, 35.0]]), lambda off: -0.2 + 0 * off, reach=1.0, mode="add")
    assert np.array_equal(z, hf.z) and not f["weight"].any()


def test_drive_along_a_point_changes_nothing():
    from envirogen.field import Heightfield, tracks

    hf = Heightfield.over((0, 0), (10, 10), 0.1)
    z, f = tracks.drive(hf, np.array([[5.0, 5.0]]), tracks.VEHICLES["dozer"])
    assert np.array_equal(z, hf.z) and not f["footprint"].any()
