"""rangegen: test ranges for sensor rigs, as USD scenes, what is where on record in each.

    uv run rangegen build                 # <scenes>/SensorSphere/ and <scenes>/FiringRange/
    uv run rangegen build sphere          # one of them

- `sphere`: a sphere checkered in degrees round /World/Frames/SensorMount, lit from its centre:
  a camera's field of view and lens, a lidar's pattern, read off it.
- `lane`: a firing range ahead of it: calibration posters, lidar surfaces of RTX's measured
  materials, poles every 10°, forestgen's green window glass and plain glass before a wall,
  distance boards.
- `lab`: an optics lab round the sensor, its sides each a study: calibration charts, AprilTags,
  a ChArUco board, QR codes, resolution charts on stands, glass panes in frames, lidar panels,
  survey targets on the walls.
- `bench`: a reflectance bench: grey cards of 5 to 91 % at 0 to 75 degrees, 2 to 20 m ahead,
  as datasheets test a lidar's range against reflectance.

Each folder holds `<Name>.usda` and its pictures, nothing else. What a checker needs (strider's
`sensorrange`) is in the scene as standard USD (`truth`): hidden quads labelled with
UsdSemantics for each target's face and each AprilTag, the angle sphere labelled. A rig goes on
`/World/Frames/SensorMount` (x right, y ahead, z up).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from envirogen import config

from . import bench, lab, labsite, lane, sphere

#: Each range: its builder and the scene's name.
RANGES = {
    "sphere": (sphere.write, "SensorSphere"),
    "lane": (lane.write, "FiringRange"),
    "lab": (lab.write, "OpticsLab"),
    "bench": (bench.write, "ReflectanceBench"),
    "labsite": (labsite.write, "LabSite"),
}


def build(which: tuple[str, ...] = tuple(RANGES), out: str | Path | None = None) -> list[Path]:
    """The ranges `which` built into `out` (envirogen's scenes location unless RANGEGEN_OUT),
    each in `<Name>/`, remade in place. Returns their scene files."""
    root = Path(out or os.environ.get("RANGEGEN_OUT") or config.path("scenes"))
    made = []
    for key in which:
        write, name = RANGES[key]
        made.append(write(root / name, name))
    return made


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rangegen", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    making = sub.add_parser("build", help="build the ranges (all, or those named)")
    making.add_argument("ranges", nargs="*", help=f"any of {', '.join(RANGES)}; none: all")
    args = parser.parse_args(argv)
    unknown = [r for r in args.ranges if r not in RANGES]
    if unknown:
        parser.error(f"no range {', '.join(unknown)}: one of {', '.join(RANGES)}")
    for file in build(tuple(args.ranges) or tuple(RANGES)):
        print(file)
    return 0
