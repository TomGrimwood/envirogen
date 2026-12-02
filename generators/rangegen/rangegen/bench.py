"""The reflectance bench: grey cards round the sensors, as datasheets test a lidar.

The rig sits on `Frames/SensorMount` (+Y ahead, +Z up), 1.6 m over the floor of an office room
like the optics lab's (`ROOM`: metre lines on the floor, painted walls, a tiled ceiling in its
steel grid, panel lights), long and high enough for cards 20 m away. Ahead, four sectors side by
side, nearest on the left, one for each of `DISTANCES`: in each, a card for every reflectance
(`REFLECTANCES`, across) at every incidence angle (`ANGLES`, down: the card turned that far from
facing the sensors), floating where it is, on no stand. Every card fills its place as the
sensors see it (`CELL`, `FILL`): turned, it is that much wider (1 / cos of its angle), so a card
at 75 degrees is as big to a lidar as one facing it, and only how it is turned differs. So what
a lidar gets back from each says how its returns and intensity go with reflectance, angle and
range. The bench fits in 53 by 12 degrees, `RAISED` above level: inside the narrowest lidars'
fields of view (the VL53L9's 54 degrees across, the Reaper's 26 up and down), its furthest
cards clear of the floor and the ceiling. Each card has a spotlight of its own at the sensors,
its cone just covering it, bright as its distance squared over the cosine of its turn: every
card lit alike to a camera (a lidar does not see light).

Each card is RTX's calibration target material, `calibration_lambertian` (material ID 47: a
Lambertian reflector scaled by one factor), its visible diffuse colour the grey of its
reflectance. RTX's lidar reads that colour only with `/app/sensors/nv/lidar/
enableRtxReflectanceInformation` set as Isaac Sim starts (NVIDIA's `omni.sensors.nv.materials`
2.4.0 docs, "Settings"); without it every card is the same default (measured: intensity then
flat across 3 to 85 %; with it, 0.00025 a percent, straight). Each card is named
`grey<percent>_<angle>deg_<metres>m`, on record (`truth`) with its face's corners.
"""

from __future__ import annotations

import math
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

from . import lab, lane, sphere, truth
from .lane import Target

#: What the bench varies: reflectance (%), incidence (degrees), distance (metres).
REFLECTANCES = (5, 10, 20, 50, 80, 91)
#: The cards' material to a lidar: RTX's calibration target.
BASE = "calibration_lambertian"
ANGLES = (0, 30, 60, 75)
DISTANCES = (2, 5, 10, 20)
#: Each card's place seen from the sensors (degrees across, up), and the share of it the card
#: fills; the sectors' width; how far above level the bench's middle is (degrees).
CELL, FILL, RAISED = (2.2, 3.0), 0.9, 1.8
SECTOR = CELL[0] * len(REFLECTANCES)
#: The room: 26 m across, from 5 m behind the sensors to 24 m ahead, its ceiling 4.5 m up.
ROOM = lab.Room(
    -13.0,
    13.0,
    -5.0,
    24.0,
    4.5,
    tuple(-10.8 + 3.6 * k for k in range(7)),
    tuple(-2.8 + 3.6 * k for k in range(8)),
)


def name(percent: int, angle: int, metres: int) -> str:
    return f"grey{percent:02d}_{angle:02d}deg_{metres:02d}m"


def cards() -> list[Target]:
    """Every card: its place, size and turn, its grey (its reflectance)."""
    found = []
    for s, metres in enumerate(DISTANCES):
        middle = SECTOR * (len(DISTANCES) - 1) / 2 - s * SECTOR  # left (positive) to right
        for i, percent in enumerate(REFLECTANCES):
            az = middle + (i - (len(REFLECTANCES) - 1) / 2) * CELL[0]
            for j, angle in enumerate(ANGLES):
                el = RAISED + ((len(ANGLES) - 1) / 2 - j) * CELL[1]
                a, e = math.radians(az), math.radians(el)
                at = (
                    -math.sin(a) * math.cos(e) * metres,
                    math.cos(a) * math.cos(e) * metres,
                    math.sin(e) * metres,
                )
                wide = 2 * metres * math.tan(math.radians(CELL[0] * FILL / 2))
                wide /= math.cos(math.radians(angle))  # as wide seen as one facing it
                high = 2 * metres * math.tan(math.radians(CELL[1] * FILL / 2))
                v = percent / 100
                found.append(
                    Target(
                        name(percent, angle, metres),
                        at,
                        (wide, high),
                        (v, v, v),
                        base=BASE,
                        turn=float(angle),
                        rough=0.9,  # matte, as a reflectance card is
                        thick=0.003,
                    )
                )
    return found


def write(folder: str | Path, name: str = "ReflectanceBench") -> Path:
    """The bench in `folder`: `<name>.usda` (each card on record, `truth`; the bench marked) and
    its room's floor picture. Returns the scene's file."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.usda").unlink(missing_ok=True)  # remade in place
    stage = Usd.Stage.CreateNew(str(folder / f"{name}.usda"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    stage.GetRootLayer().documentation = (
        "A sensor test range: grey cards of known reflectance at known angles and distances "
        "ahead of /World/Frames/SensorMount in an office room (rangegen), each on record in "
        "/World/Truth."
    )
    UsdGeom.Scope.Define(stage, "/World/Frames")
    UsdGeom.Xform.Define(stage, sphere.FRAME)
    lab._room(stage, folder, ROOM)
    # The view a camera shows the bench from: just behind and over the sensors, where every
    # sector looks the same size, as the cards are made to.
    lab.overview(stage, (0.0, -1.2, 0.6), (0.0, 12.0, 0.15))
    truth.bench(UsdGeom.Xform.Define(stage, "/World/Targets").GetPrim())
    made = cards()
    _lights(stage, made)
    for t in made:
        lane._target(stage, t, None)
        truth.target(stage, t, lane.corners(t))
    stage.Save()
    return folder / f"{name}.usda"


#: Every card's light: how much falls on the middle of its face, from a little ball this big
#: (metres) just over the sensors (unseen by cameras), its cone this much wider than the card's
#: half height seen from there.
CARD_LUX, SPOT_RADIUS, SPOT_AT, SPOT_CONE = 2500.0, 0.02, (0.0, 0.0, 0.25), 1.0


def _lights(stage: Usd.Stage, made: list[Target]) -> None:
    """A spotlight for every card, at `SPOT_AT`, aimed at it, its cone just its card: as bright
    as the card is far squared over the cosine of its turn, so each gets `CARD_LUX`."""
    for t in made:
        aim = Gf.Vec3d(*t.at) - Gf.Vec3d(*SPOT_AT)
        far = aim.GetLength()
        light = UsdLux.SphereLight.Define(stage, f"/World/CardLights/{t.name}")
        light.CreateRadiusAttr(SPOT_RADIUS)
        # A ball's radiance for `CARD_LUX` at `far`, the card turned `t.turn` from it.
        light.CreateIntensityAttr(
            CARD_LUX * far**2 / (math.pi * SPOT_RADIUS**2 * math.cos(math.radians(t.turn)))
        )
        light.CreateEnableColorTemperatureAttr(True)
        light.CreateColorTemperatureAttr(5000.0)
        light.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
        shaping = UsdLux.ShapingAPI.Apply(light.GetPrim())
        shaping.CreateShapingConeAngleAttr(SPOT_CONE * math.degrees(math.atan2(t.size[1] / 2, far)))
        shaping.CreateShapingConeSoftnessAttr(0.0)
        # Its -Z (the way it shines) along the aim.
        turn = Gf.Rotation(Gf.Vec3d(0, 0, -1), aim.GetNormalized())
        xform = UsdGeom.Xformable(light)
        xform.AddTranslateOp().Set(Gf.Vec3d(*SPOT_AT))
        xform.AddOrientOp().Set(Gf.Quatf(turn.GetQuat()))
