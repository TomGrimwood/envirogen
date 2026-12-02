"""Things in a scene's background made from simple solids (envirogen.assets.parts): a ground-mounted
solar table and a golf green's flagstick; each part in a material group (LOOKS) for
write_mesh(materials=...)."""

from __future__ import annotations

import math

import numpy as np

from ..meshdata import MeshData
from .parts import Parts

#: Materials for the groups: (colour, roughness, lidar tag, coating).
LOOKS = {
    "SolarGlass": ((0.025, 0.035, 0.07), 0.12, "clear_glass", "none"),
    "SolarFrame": ((0.72, 0.73, 0.75), 0.35, "aluminum", "none"),
    "SolarSteel": ((0.55, 0.56, 0.57), 0.5, "steel", "none"),
    "FlagPole": ((0.92, 0.9, 0.82), 0.4, "plastic", "none"),
    "Flag": ((0.85, 0.08, 0.05), 0.7, "fabric", "none"),
    "Cup": ((0.9, 0.9, 0.9), 0.5, "plastic", "none"),
    "Hole": ((0.02, 0.02, 0.02), 0.9, "plastic", "none"),
}


def solar_table(*, columns: int = 12, rows: int = 2, panel=(1.0, 2.0), tilt: float = math.radians(30),
                low: float = 0.6, gap: float = 0.02) -> MeshData:  # fmt: skip
    """A fixed-tilt ground-mounted solar table standing on z=0, centred on the origin, facing -y (south
    when y is north): `columns` x `rows` panels in portrait (`panel` width, height), tilted `tilt`
    radians, the low edge `low` m up; aluminium-framed dark glass on rails, on steel posts front and
    back every third panel."""
    p = Parts(texel=1.0)
    pw, ph = panel
    depth = rows * ph + (rows - 1) * gap  # up the slope
    length = columns * pw + (columns - 1) * gap
    c, s = math.cos(tilt), math.sin(tilt)
    # The panel plane: x along the row, `up` the slope (rising to +y), `n` its normal (out of the glass).
    up = np.array([0.0, c, s])
    n = np.array([0.0, -s, c])
    rot = np.c_[[1.0, 0, 0], up, n]
    base = np.array([0.0, -depth * c / 2, low])  # the low edge's middle
    for r in range(rows):
        for k in range(columns):
            centre = base + up * (r * (ph + gap) + ph / 2) + np.array([-length / 2 + k * (pw + gap) + pw / 2, 0, 0])
            p.box(centre, (pw, ph, 0.035), rot=rot, group="SolarFrame")
            p.box(centre + n * 0.0185, (pw - 0.03, ph - 0.03, 0.002), rot=rot, group="SolarGlass")
    for f in (0.2, 0.8):  # rails under the panels
        p.box(base + up * depth * f - n * 0.04, (length, 0.05, 0.05), rot=rot, group="SolarSteel")
    for x in np.linspace(-length / 2 + pw, length / 2 - pw, max(2, columns // 3)):
        for f in (0.2, 0.8):
            top = base + up * depth * f - n * 0.07 + [x, 0, 0]
            p.box((x, top[1], top[2] / 2 - 0.25), (0.08, 0.08, top[2] + 0.5), group="SolarSteel")
    return p.mesh()


def golf_flag(*, height: float = 2.13, flag=(0.5, 0.36)) -> MeshData:
    """A golf green's flagstick standing on z=0 in its cup: a pin `height` m tall (7 ft), a `flag`
    (length, height) hanging a little off it near the top, the cup's white rim flush with the turf."""
    p = Parts(texel=0.5)
    p.cylinder((0, 0, -0.1), (0, 0, height), 0.0065, sides=10, group="FlagPole")
    L, H = flag
    # The flag droops and ripples a little: four panels, each turned off the last.
    x = np.linspace(0, L, 5)
    y = 0.03 * np.sin(x / L * 2.5 * np.pi)
    zt = height - 0.02 - 0.06 * (x / L) ** 2
    for k in range(4):
        a, b = np.array([x[k], y[k]]), np.array([x[k + 1], y[k + 1]])
        mid = (a + b) / 2
        yaw = math.atan2(b[1] - a[1], b[0] - a[0])
        zc = (zt[k] + zt[k + 1]) / 2 - H / 2
        p.box((mid[0], mid[1], zc), (float(np.linalg.norm(b - a)) + 0.002, 0.004, H), yaw=yaw, group="Flag")
    p.cylinder((0, 0, -0.005), (0, 0, 0.004), 0.056, sides=20, caps=True, group="Cup")
    p.cylinder((0, 0, -0.004), (0, 0, 0.0045), 0.05, sides=20, caps=True, group="Hole")
    return p.mesh()
