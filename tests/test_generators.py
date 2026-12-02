"""The generators in the workspace (generators/forestgen, generators/trenchgen): their commands start, and
every forest has its chapel with the Minion in the great east window, whatever the opening."""

import numpy as np
import pytest
from forestgen import glass, layout, sitework
from PIL import Image


@pytest.mark.parametrize("main", ["forestgen.cli", "trenchgen"])
def test_commands_start(main):
    module = __import__(main, fromlist=["main"])
    with pytest.raises(SystemExit) as stop:
        module.main(["--help"])
    assert stop.value.code == 0


@pytest.fixture(scope="module")
def clearing_forest():
    # a forest round a clearing: no ground as deep in as the chapel asks, so it goes the nearest it can
    return layout.plan(layout.Options(seed=1, forest="mixed", opening="clearing"))


def test_every_forest_has_its_chapel_and_the_minion_window(clearing_forest):
    site = clearing_forest
    assert site.church is not None
    glazed = [o.get("glass") for w in site.church.walls() for o in w["openings"]]
    assert "figure" in glazed  # the great east window over the altar


def test_the_minion_is_yellow(tmp_path):
    glass.holy_minion(1.2, 2.2, 1.6, 3, tmp_path / "figure.png")
    rgb = np.asarray(Image.open(tmp_path / "figure.png").convert("RGB"), float) / 255
    yellow = (rgb[..., 0] > 0.6) & (rgb[..., 1] > 0.45) & (rgb[..., 2] < 0.3)
    assert yellow.mean() > 0.03


def test_every_forest_has_its_adit_deep_underground(clearing_forest):
    site = clearing_forest
    a = site.adit
    assert a is not None and a.length() > 20 and abs(a.turn) > 0.9  # it bends: the daylight is lost
    s, fl = a.along(), a.floor_at()
    roof = fl + sitework.ADIT_H
    cover = site.height(a.centre[:, 0], a.centre[:, 1]) - roof
    assert cover[s > 1.5].min() > 1.5  # rock over it all the way in, not just at the mouth
    u, _ = a.axes()
    out = a.portal - u * 3.0  # the cutting's floor meets the tunnel's
    assert abs(float(site.height(*out)) - a.floor) < 0.15
    assert len(a.marks) >= 4 and sum(lit for *_, lit in a.bulbs) >= 3
    job = sitework.adit_job(a, site.height)
    assert len(job["holes"]) == 2 and job["shaft_top"] > roof[a.shaft_at] + 1.5


def test_the_adit_has_what_a_survey_of_it_needs(clearing_forest):
    a = clearing_forest.adit
    names = [n for n, *_ in a.control]
    assert names == ["CP1", "CP2"]
    _, x, y = a.control[1]
    assert float(clearing_forest.inside(x, y)) < 0  # CP2 out of the trees: GNSS
    assert len(a.settlement) >= 4 and len(a.rings) >= 3
    assert max(closed for _, closed in a.rings) >= 11  # one ring has squeezed: something to find
    assert a.spoil_volume > 10


def test_every_forest_has_an_ore_shed_over_its_stockpile(clearing_forest):
    sh = clearing_forest.shed
    assert sh is not None
    assert 500 < sh.pile_volume() < 4000
    assert float(sh.dirt_z.max()) < sitework.EAVE  # under the roof, clear of its trusses
    assert {"fill", "loose_fill", "dirt", "grass"} <= set(sh.dirt_layers)  # worked ground, blending into grass
    job = sitework.shed_job(sh)
    assert len(job["holes"]) == 1 and len(job["columns"]) == 12


def test_every_forest_has_its_hut_at_the_edge_of_the_trees(clearing_forest):
    h = clearing_forest.hut
    assert h is not None
    assert 0.5 < float(clearing_forest.inside0(*h.centre)) < 4.5  # just inside the tree line
    ahead = h.centre + h.front * 6.0
    assert float(clearing_forest.inside0(*ahead)) < float(clearing_forest.inside0(*h.centre))  # facing out of the trees
    assert {key for *_, key in h.windows} == {"hut_front", "hut_end"}
    job = sitework.hut_job(h)
    assert job["door"][0] == "front" and len(job["windows"]) == 2


def test_snow_drifts_in_the_lee_and_is_scoured_off_the_open():
    from types import SimpleNamespace

    from forestgen import drift

    hut = sitework.Hut(np.zeros(2), np.array([0.0, -1.0]), 0.0, [], (), 1)
    site = SimpleNamespace(height=lambda x, y: 0 * np.asarray(x, float), trees=[], hut=hut, shed=None, church=None,
                           ruin=None, stockpile=None)  # fmt: skip
    xs = np.arange(-30, 40, 0.25)
    gx, gy = np.meshgrid(xs, xs)
    d = drift.simulate(site, gx, gy, np.full(gx.shape, 0.3), 180.0)  # from the south, blowing north

    def at(x, y):
        return float(d[int((y + 30) / 0.25), int((x + 30) / 0.25)])

    assert at(0, 3.5) > 2 * at(-20, 3.5)  # drifted deep behind the hut
    assert at(0, -2.8) > at(-20, -2.8)  # banked at its windward wall
    assert at(-20, 10) < 0.3  # open ground scoured
    assert at(0, 3.5) > at(0, 9) > at(0, 20) - 0.02  # the drift tails off downwind
