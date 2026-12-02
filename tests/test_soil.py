import numpy as np

from envirogen.field.noise import cells2
from envirogen.site import Site


def _site():
    site = Site((12.0, 8.0), seed=3, cell=0.05)
    site.ground(cover="fill", relief=0.0, roughness=0.0)
    grass = (site.hf.X > 2.0).astype(float)
    site.paint("grass", grass)
    return site, grass > 0.5


def test_worked_soil_roughens_the_soil_by_centimetres_and_leaves_the_grass():
    site, grass = _site()
    before = site.hf.z.copy()
    assert site.worked(passes=6) == 6
    moved = site.hf.z - before
    soil = ~grass & (site.hf.X < 0.0)  # well inside the fill
    assert np.abs(moved[grass & (site.hf.X > 3.0)]).max() < 1e-9
    assert 0.004 < moved[soil].std() < 0.05  # rugged, not a heap
    assert np.abs(moved[soil]).max() < 0.2
    # Not flat at a hand's scale: neighbouring cells differ.
    assert np.abs(np.diff(site.hf.z[:, : site.hf.z.shape[1] // 3], axis=1)).mean() > 5e-4


def test_each_surfaces_relief_goes_into_the_heights_once():
    site, grass = _site()
    before = site.hf.z.copy()
    site.surface_relief()
    once = site.hf.z.copy()
    site.surface_relief()
    assert np.array_equal(once, site.hf.z)
    assert np.abs(once - before)[~grass].max() > 0.002  # fill has clods


def test_cells_are_zero_at_their_points_and_under_one_cell_between():
    x, y = np.meshgrid(np.linspace(0, 5, 200), np.linspace(0, 5, 200))
    d = cells2(x, y, scale=0.5, seed=1)
    assert d.min() < 0.05 and d.max() < 1.0


def test_the_grounds_history_is_each_thing_done_weathered_by_its_age():
    site = Site((40.0, 30.0), seed=5, cell=0.05)
    site.ground(cover="fill", relief=0.0, roughness=0.0)
    before = site.hf.z.copy()
    done = site.history(passes=2, filled=2.5, scrapes=2, dumps=2, puddles=2)  # per 1000 m², on 1200 m²
    assert [d["kind"] for d in done].count("filled") == 3 and len(done) == 11
    ages = [d["weeks_ago"] for d in done]
    assert ages == sorted(ages, reverse=True)  # oldest first, the newer printed over them
    moved = site.hf.z - before
    assert 0.002 < np.abs(moved).mean() and np.abs(moved).max() < 0.4
    assert site.truth["history"] == done
    # Filled holes and windrows are loose soil, darker (dirt) while freshly turned.
    assert (site.layers["loose_fill"] + site.layers["dirt"]).max() > 0.5


def test_weather_cuts_rills_down_a_slope_and_leaves_the_flat():
    site = Site((20.0, 10.0), seed=2, cell=0.05)
    site.ground(cover="fill", relief=0.0, roughness=0.0)
    slope = np.clip((site.hf.X - 0.0) * 0.7, 0, None)  # flat west of x=0, 35 degrees up to the east
    site.hf.z = slope.copy()
    site.weather()
    cut = slope - site.hf.z
    flat, steep = site.hf.X < -2, (site.hf.X > 2) & (site.hf.X < 8)
    assert np.abs(cut[flat]).max() < 1e-6
    assert 0.01 < cut[steep].max() < 0.1
    # Rills run down the slope (along x): along a rill the cut is alike, across them it changes.
    band = cut[:, (site.hf.X[0] > 3) & (site.hf.X[0] < 6)]
    assert np.abs(np.diff(band, axis=0)).mean() > 2 * np.abs(np.diff(band, axis=1)).mean()


def test_a_pile_was_pushed_up_from_the_ground_round_it_its_own_sides_left_alone():
    site = Site((60.0, 40.0), seed=4, cell=0.05)
    site.ground(cover="fill", relief=0.0, roughness=0.0)
    pile = site.stockpile((0.0, 0.0), height=1.5, length=12.0, width=3.0, surface="loose_fill", toe_stones=0)
    before = site.hf.z.copy()
    done = site.pushed_up(pile, pushes=8, weeks=6.0, lanes=(1, 1))
    assert len(done) == 8 and site.truth["pushed_up"] == done
    moved = site.hf.z - before
    near = np.hypot(site.hf.X, site.hf.Y)
    top = before > 0.5 * before.max()  # on the pile: as it was
    assert np.abs(moved[top]).max() < 0.01
    around = (near > 9) & (near < 18)  # the ground the soil came from: cut and tracked
    assert np.abs(moved[around]).mean() > 0.003
    assert all(d["weeks_ago"] > 4.5 for d in done)
