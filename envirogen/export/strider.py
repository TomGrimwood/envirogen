"""A build's facts in strider's ready-made folder, for strider to read as if it had worked them out.

    from envirogen.export import strider
    strider.write(scene_usda)                # <scene folder>/strider/walks.json, from a Site build
    strider.write_walks(scene_usda, fields)  # the same file from any generator's own fields

strider (a separate tool that walks scenes with sensors on) reads a `strider/` folder beside a
scene file as ready-made: its `walks.json` (strider's `scenery.environment` format, version 1) says
the scene, the area worth walking (`bounds`), points of interest (`pois`: places worth going to and
what to look at there) and viewpoints. This writes that from the build's own truth (`plan.json`):
the site's extent and ground heights, its survey marks (targets, pegs, a trig and its reference
marks) as points of interest at their exact positions, its cameras as viewpoints. Walks are
strider's to plan; where the scene is on Earth is in the scene itself (`/World/Site`).

One way, files only: envirogen imports none of strider and runs none of it, and strider knows
nothing of envirogen. This module is the only place the format is written.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

#: strider's ready-made folder, beside the scene file.
FOLDER = "strider"
FILE = "walks.json"
VERSION = 1
#: The most strider walks over, metres a side and high.
MAX_SIDE, MAX_HIGH = 400.0, 100.0
#: Above the highest ground, the walk area's top: a person, a pole, a stockpile walked over.
HEADROOM = 8.0
#: How far from a mark a surveyor stands to measure it, metres; and how much each kind is worth.
STAND = 0.6
VALUE = {"target": 1.5, "peg": 1.0, "trig": 2.0, "reference_mark": 1.2}


def write(scene: str | Path) -> Path:
    """`walks.json` in `strider/` beside `scene` (a build's file), from the build's `plan.json`.
    Returns the file."""
    scene = Path(scene)
    truth = json.loads((scene.parent / "plan.json").read_text())
    data = {
        "bounds": bounds(truth),
        "pois": pois(truth),
        "viewpoints": [
            {"name": name, "eye": c["eye"], "target": c["target"], "focal": float(c.get("focal", 24.0))}
            for name, c in truth.get("cameras", {}).items()
        ],
        "extra": {"generator": "envirogen", "seed": truth.get("seed")},
    }
    return write_walks(scene, data)


def write_walks(scene: str | Path, fields: dict) -> Path:
    """`walks.json` in `strider/` beside `scene` with `fields` (strider's: bounds, pois, viewpoints,
    zones, gnss_layer, geo, extra, ...), the scene, units and version filled in; paths in `fields`
    are relative to that folder ("../gnss.usda"). Returns the file."""
    scene = Path(scene)
    folder = scene.parent / FOLDER
    folder.mkdir(exist_ok=True)
    data = {"version": VERSION, "scene": f"../{scene.name}", "up_axis": "Z", "meters_per_unit": 1.0, **fields}
    file = folder / FILE
    file.write_text(json.dumps(data, indent=1) + "\n")
    return file


def bounds(truth: dict) -> list[float]:
    """The area worth walking: the site's extent (at most `MAX_SIDE` m a side, about its middle),
    from a metre under its lowest ground to `HEADROOM` over its highest (at most `MAX_HIGH`)."""
    site = truth["site"]
    (x0, y0), (x1, y1) = site["lo"], site["hi"]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hx, hy = min((x1 - x0) / 2, MAX_SIDE / 2), min((y1 - y0) / 2, MAX_SIDE / 2)
    low, high = site["ground"]
    z0 = low - 1.0
    z1 = min(high + HEADROOM, z0 + MAX_HIGH)
    return [round(v, 3) for v in (cx - hx, cy - hy, z0, cx + hx, cy + hy, z1)]


def _look(name: str, kind: str, mark, ground_z: float, must: bool = False) -> dict:
    """A place to stand round `mark` (x, y, z) and look at it: four spots `STAND` m off it, on the
    ground."""
    x, y = mark[0], mark[1]
    stand = [
        [round(x + STAND * math.cos(a), 3), round(y + STAND * math.sin(a), 3), round(ground_z, 3)]
        for a in (math.pi, 1.5 * math.pi, 0.0, 0.5 * math.pi)
    ]
    return {"id": name, "kind": "look", "stand": stand, "path": [], "look_at": [round(v, 4) for v in mark],
            "value": VALUE[kind], "must": must, "stop": None}  # fmt: skip


def pois(truth: dict) -> list[dict]:
    """The survey marks as points of interest, at their exact positions as built."""
    found = []
    for t in truth.get("targets", []):
        if "centre" in t:
            found.append(_look(t["name"], "target", t["centre"], t["centre"][2]))
    for p in truth.get("pegs", []):
        if "top" in p:
            found.append(_look(p["name"], "peg", p["top"], p["top"][2] - 0.55))
    trig = truth.get("trig")
    if trig and "mark" in trig:
        found.append(_look(trig["name"], "trig", trig["mark"], trig["mark"][2] - 1.22, must=True))
        for r in trig["reference_marks"]:
            if "mark" in r:
                found.append(_look(r["name"], "reference_mark", r["mark"], r["mark"][2] - 0.035))
    return found
