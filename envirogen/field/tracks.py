"""Vehicle tracks pressed into the ground: what a machine leaves where it has driven.

A `Vehicle` is its contact strips (tracks or tyres: their offsets from the path's centre line and
their width) and the tread they print (`Tread`: grouser bars, chevron lugs, blocks, or a smooth
drum), how far it sinks in and how far it bridges unevenness. `drive` presses one along a path into a
height grid; `envirogen.site.Site.drive` and `Site.traffic` put it to work on a site (painting the
grooves, clearing stones, recording where it went).

    from envirogen.field import tracks
    z, marks = tracks.drive(hf, path, tracks.VEHICLES["loader"], strength=0.6)

The tread needs a grid fine enough to show it: about 4 cells per pitch (5 cm cells for a dozer's
22 cm grousers; chevron lugs of a loader's tyres show at 5-8 cm; a ute's blocks need 2 cm).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .. import geom2d
from . import ops
from .grid import Heightfield
from .noise import smoothstep


@dataclass(frozen=True)
class Tread:
    """The pattern a track or tyre prints: `kind` "grouser" (bars straight across), "chevron" (lugs in
    a V, as a loader's or truck's tyres), "blocks" (a ute's tyre), "smooth" (a roller's drum)."""

    kind: str = "grouser"
    pitch: float = 0.22  # metres from one bar or lug to the next
    depth: float = 0.05  # how deep each groove is
    duty: float = 0.4  # the share of the pitch a groove takes
    angle: float = 0.8  # chevron: how far (in pitches) a lug runs back across the tyre's half width


@dataclass(frozen=True)
class Vehicle:
    name: str
    strips: tuple[float, ...]  # centre offsets of its tracks or tyres from the path (m, + left)
    width: float  # each strip's width
    tread: Tread = field(default_factory=Tread)
    press: float = 0.03  # how far it sinks in
    berm: float = 0.015  # soil squeezed up either side of each strip
    bridge: float = 1.5  # metres of unevenness it rides over (its tracks' or wheelbase's length)


VEHICLES: dict[str, Vehicle] = {
    v.name: v
    for v in [
        Vehicle("dozer", (-1.0, 1.0), 0.6, Tread("grouser", 0.22, 0.05, 0.4), 0.03, 0.015, 1.5),
        Vehicle("excavator", (-1.25, 1.25), 0.6, Tread("grouser", 0.19, 0.035, 0.35), 0.03, 0.015, 1.8),
        Vehicle("loader", (-1.1, 1.1), 0.62, Tread("chevron", 0.35, 0.04, 0.45, 0.8), 0.03, 0.02, 1.4),
        Vehicle("truck", (-0.95, -0.62, 0.62, 0.95), 0.3, Tread("chevron", 0.2, 0.018, 0.4, 0.6), 0.015, 0.008, 2.5),
        Vehicle("ute", (-0.8, 0.8), 0.26, Tread("blocks", 0.06, 0.008, 0.45), 0.01, 0.005, 1.0),
        Vehicle("roller", (0.0,), 2.1, Tread("smooth", 1.0, 0.0, 0.0), 0.012, 0.01, 2.0),
    ]
}


def tread_depth(tread: Tread, across: np.ndarray, along: np.ndarray, half: float) -> np.ndarray:
    """How deep the tread's grooves are at points `across` the strip (m from its centre) and `along`
    the path (m): 0 between grooves, tread.depth in them."""
    if tread.kind == "smooth" or tread.depth <= 0:
        return np.zeros(np.shape(across))
    if tread.kind == "chevron":  # lugs swept back from the middle of the tyre, as a V
        phase_in = along / tread.pitch + tread.angle * np.abs(across) / max(half, 1e-6)
    elif tread.kind == "blocks":  # staggered blocks: a groove across every pitch, and one down the middle
        phase_in = along / tread.pitch + 0.5 * (across > 0)
    else:  # grouser bars straight across
        phase_in = along / tread.pitch
    phase = np.abs((phase_in % 1.0) - 0.5) * 2  # 0 mid-groove .. 1 between grooves
    groove = smoothstep(tread.duty + 0.15, tread.duty - 0.05, phase)
    if tread.kind == "blocks":
        groove = np.maximum(groove, smoothstep(0.03, 0.01, np.abs(across)))
    return tread.depth * groove


def drive(
    hf: Heightfield, path: np.ndarray, vehicle: Vehicle, *, strength: float = 1.0, fade=(0.6, 0.6)
) -> tuple[np.ndarray, dict]:
    """The ground with `vehicle` driven along `path` ([n, 2], already smooth): each strip pressing down
    the humps it bridged (tilting with the ground across, as a machine does), sunk `press`, its tread
    printed, soil squeezed up beside it; `strength` scales it
    all (older, fainter passes); `fade` (start, end) m over which it comes and goes. Returns the new
    heights and fields over the grid: "footprint" (0..1 under the strips), "grooves" (0..1 in the
    tread's grooves), and "lines" (each strip's centre line)."""
    path = np.asarray(path, float)[:, :2]
    if len(path) < 2:  # no run at all (a path smoothed down to a point): the ground as it was
        return hf.z.copy(), {"footprint": hf.like(), "grooves": hf.like(), "lines": []}
    v = vehicle
    half = v.width / 2
    press, berm = v.press * strength, v.berm * strength
    tread = Tread(v.tread.kind, v.tread.pitch, v.tread.depth * strength, v.tread.duty, v.tread.angle)
    work = Heightfield(hf.lo, hf.cell, hf.z.copy())  # its own heights, changed in place strip by strip
    footprint = hf.like()
    grooves = hf.like()
    lines = []
    for offset in v.strips:
        line = geom2d.offset(path, offset) if offset else path
        ground = geom2d.resample(np.c_[line, work.sample(line)], 0.1)
        g_s = geom2d.arclength(ground[:, :2])
        k = max(int(v.bridge / 0.1), 1)
        g_z = np.convolve(np.pad(ground[:, 2], k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), "valid")
        # Riding over what it bridges: humps under its length are pressed down, hollows stay (it does
        # not fill them); across, it tilts with the ground, so crossing a slope leaves no bench.
        bridge = np.clip(g_z - ground[:, 2], -0.15, 0.0)

        def profile(off, s, tread=tread):
            a = np.abs(off)
            inside = np.where(a <= half, -press - tread_depth(tread, off, s, half), 0.0)
            ridge = berm * np.sin(np.pi * np.clip((a - half) / 0.15, 0, 1)) * (a > half)
            return inside + ridge

        f = ops.corridor_cells(work, line, profile, reach=half + 0.12, mode="add",
                               level=lambda q, g_s=g_s, b=bridge: np.interp(q, g_s, b), ends="taper",
                               taper=tuple(fade))  # fmt: skip
        jj, ii = f["cells"]  # only near the line: elsewhere nothing is under it
        work.z[jj, ii] = f["z"]
        off, along = f["offset"], f["along"]
        under = f["weight"] * (np.abs(off) <= half)
        footprint[jj, ii] = np.maximum(footprint[jj, ii], under)
        if tread.depth > 0:
            depth = tread_depth(tread, off, np.maximum(along, 0), half)
            grooves[jj, ii] = np.maximum(grooves[jj, ii], under * np.clip(depth / tread.depth, 0, 1) * (along >= 0))
        lines.append(line)
    return work.z, {"footprint": footprint, "grooves": grooves, "lines": lines}
