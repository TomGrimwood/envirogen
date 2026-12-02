"""envirogen.tools.photomatch: a photo's pixels cast back through a matched camera."""

import numpy as np
from pxr import Gf, Usd

from envirogen.tools.photomatch import Match
from envirogen.usd.camera import pointed


def _pixel(match, point):
    """Where `point` (heights above the floor) shows in the photo."""
    frustum = match.frustum
    m = frustum.ComputeViewMatrix() * frustum.ComputeProjectionMatrix()
    p = m.Transform(Gf.Vec3d(point[0], point[1], point[2] + match.floor))
    w, h = match.size
    return ((p[0] + 1) / 2 * w, (1 - p[1]) / 2 * h)


def test_a_pixel_cast_back_lands_where_the_point_it_shows_is(tmp_path):
    stage = Usd.Stage.CreateNew(str(tmp_path / "s.usda"))
    pointed(stage, "/World/Cameras/Photo", (0, 0, 0), left=13.3, up=1.0, focal=26.0, aperture=34.61, aspect=4 / 3)
    stage.Save()
    m = Match(tmp_path / "s.usda", "/World/Cameras/Photo", (4032, 3024), floor=-1.55)
    on_table, on_wall, tall = (0.5, 3.0, 0.8), (-0.3, 4.6, 2.1), (0.7, 3.4, 1.25)
    assert np.allclose(m.on_level(_pixel(m, on_table), 0.8), on_table[:2], atol=1e-6)
    assert np.allclose(m.on_wall(_pixel(m, on_wall), y=4.6), (on_wall[0], on_wall[2]), atol=1e-6)
    assert np.isclose(m.height_over(_pixel(m, tall), tall[:2]), 1.25, atol=1e-6)
    sloping = np.array([0.4, 6.0, 3.3])  # on a ceiling rising 0.1 a metre, 2.7 up at y 0
    assert np.allclose(m.on_plane(_pixel(m, sloping), (0, 0, 2.7), (0, -0.1, 1)), sloping, atol=1e-6)
