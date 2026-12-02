"""The optics lab's props, all in the one view ahead: hung from the ceiling above the 6 m charts,
a fan of AprilTag posters turned 0 to 80 degrees from facing the rig, an octagonal prism with
an AprilTag on every side, and a matte ball (how tags and returns fall off with angle);
standing at 5 m on survey poles, Leica's vPole (a white ball spotted red), a survey prism on
its yellow target plate and a 360-degree survey prism (corner cubes, retroreflective to a
lidar); at the back, partly hidden, a mobile
whiteboard written on in marker with sticky notes. Blender makes the solid parts
(`blend/lab_props.py`); faces' pictures and every tag are laid on here, so where each tag is
stays exact."""

from __future__ import annotations

import math
from pathlib import Path

from envirogen.tools.blender import BlenderJob
from pxr import Gf

from . import charts, lane
from .lane import Target

SCRIPT = Path(__file__).resolve().parent / "blend" / "lab_props.py"
#: The whiteboard: its face's middle (x, y from the sensor; height above the floor), its size.
WHITEBOARD, BOARD = (-1.2, 14.0, 1.5), (2.4, 1.2)
#: Its sticky notes: where on it (metres from its middle, across and up), turned, curled, said.
NOTES = (
    (0.62, -0.28, 4.0, 0.012, ("ask NV", "re: echoes"), (250, 236, 120)),
    (0.82, -0.3, -3.0, 0.02, ("lab B", "Thu 2pm"), (250, 190, 205)),
    (-0.95, 0.42, 2.0, 0.008, ("R12i", "rev C"), (170, 225, 250)),
)
#: Hung things: the fan's posters (y, height above the floor, x and degrees turned of each).
FAN_Y, FAN_HIGH, FAN = (
    4.5,
    2.6,
    tuple((0.42 * k, 25.0 * k) for k in range(-3, 4)),
)  # face-on in the middle, turned more either way
#: The prism's axis (x, y), its bottom's height above the floor, its sides' distance from the
#: axis, its height.
OCTAGON, PRISM_LOW, APOTHEM, PRISM = (-2.6, 4.6), 2.05, 0.2, 0.5
#: The ball: its middle (x, y, height above the floor), its radius.
BALL, RADIUS = (2.6, 4.6, 2.35), 0.22
#: Leica's vPole's ball (x, y, height above the floor), its radius; the survey prism's middle
#: on its plate; the 360-degree prism's windows' middle.
VPOLE, VPOLE_R = (-1.7, 5.0, 2.2), 0.1
SURVEY_PRISM, PRISM360 = (1.7, 5.0, 2.2), (0.9, 5.4, 2.0)


def write(lab) -> None:
    """The props into `lab` (`rangegen.lab._Lab`): Blender's solid parts as a layer of the lab
    (`props.usdc`), their materials, the pictures on them and their tags on record."""
    from .lab import CEILING, FLOOR, PANELS, _box

    stage, folder = lab.stage, lab.folder
    ceiling = FLOOR + CEILING
    looks = {}

    def look(
        part: str, colour=(0.8, 0.8, 0.8), base="plastic", coating="none", rough=None, picture=None, **more
    ):
        t = Target(part, (0.0, 1.0, 0.0), (1, 1), colour, base=base, coating=coating, rough=rough, **more)
        lane._material(stage, f"/World/Looks/{part}", t, picture)
        looks[part] = f"/World/Looks/{part}"

    charts.whiteboard().save(folder / "whiteboard.png")
    charts.dotted_ball().save(folder / "vpole_ball.png")
    look("WhiteboardFace", base="steel", coating="paint_clearcoat", rough=0.08, picture="whiteboard.png")
    look("WhiteboardBack", (0.35, 0.36, 0.37))
    for part in ("WhiteboardFrame", "WhiteboardTray"):
        look(part, (0.78, 0.79, 0.8), "aluminum", rough=0.3)
    look("WhiteboardStand", (0.62, 0.63, 0.64), "steel", "paint", rough=0.4)
    look("Castors", (0.05, 0.05, 0.05), "rubber")
    look("MarkerBodies", (0.92, 0.92, 0.9), rough=0.35)
    for colour, rgb in (
        ("black", (0.05, 0.05, 0.06)),
        ("blue", (0.05, 0.15, 0.6)),
        ("red", (0.7, 0.06, 0.06)),
    ):
        look(f"MarkerCap_{colour}", rgb, rough=0.35)
    look("EraserBack", (0.15, 0.15, 0.17))
    look("EraserFelt", (0.25, 0.25, 0.26), "fabric")
    look("OctagonPrism", (0.86, 0.86, 0.84), rough=0.5)
    look("Sphere", (0.85, 0.85, 0.83), rough=0.9)
    for part in ("Cables_ball", "Cables_octagon"):
        look(part, (0.6, 0.6, 0.62), "steel", rough=0.3)
    look("VPoleBall", base="plastic", rough=0.35, picture="vpole_ball.png")
    for part in ("VPoleCross", "VPoleGrip"):
        look(part, (0.04, 0.04, 0.045), rough=0.45)
    look("VPoleStud", (0.7, 0.7, 0.72), "steel", rough=0.25)
    charts.prism_plate().save(folder / "prism_plate.png")
    look("SurveyPrismPlateFace", base="plastic", rough=0.5, picture="prism_plate.png")
    look("SurveyPrismPlate", (0.95, 0.75, 0.05), "plastic", rough=0.5)
    for part in ("SurveyPrismRing", "SurveyPrismYoke", "SurveyPrismStem"):
        look(part, (0.03, 0.03, 0.035), rough=0.4)
    look("Prism360Caps", (0.95, 0.75, 0.05), "plastic", rough=0.45)
    look("Prism360Body", (0.2, 0.21, 0.22), "plastic", rough=0.5)
    look("RetroPanel", (0.95, 0.95, 0.96), "mirror", attributes=("retroreflective",), rough=0.0)
    look("RetroPanelBack", (0.9, 0.9, 0.85), "plastic", rough=0.5)
    for prism in ("SurveyPrism", "Prism360"):  # a clear front, three silvered faces behind it
        look(
            f"{prism}Front",
            (0.9, 0.93, 0.95),
            "clear_glass",
            attributes=("retroreflective",),
            rough=0.0,
            opacity=0.08,
        )
        look(f"{prism}Mirror", (0.95, 0.95, 0.96), "mirror", attributes=("retroreflective",), rough=0.0)
    for pole in ("VPoleSurvey", "SurveyPrism", "Prism360"):
        look(f"{pole}Pole", (0.12, 0.12, 0.13), "carbon_fiber", rough=0.35)
        look(f"{pole}Point", (0.7, 0.7, 0.72), "steel", rough=0.25)
    notes = []
    for k, (x, z, tilt, curl, lines, colour) in enumerate(NOTES):
        charts.sticky_note(lines, colour, seed=k).save(folder / f"note_{k}.png")
        look(f"Note_{k}", base="paper", picture=f"note_{k}.png")
        notes.append({"x": x, "z": z, "tilt": tilt, "curl": curl, "size": 0.076})
    bx, by, bz = WHITEBOARD
    toward = lane.azimuth(bx, by)  # turned to face the sensor
    prism_yaw = lane.azimuth(*OCTAGON)
    job = BlenderJob(folder / "blender")
    job.meta.update(
        whiteboards=[
            {"at": (bx, by, FLOOR + bz), "yaw": toward, "size": BOARD, "floor": -bz, "notes": notes}
        ],
        octagons=[
            {
                "at": (*OCTAGON, FLOOR + PRISM_LOW),
                "yaw": prism_yaw,
                "apothem": APOTHEM,
                "height": PRISM,
                "ceiling": ceiling,
            }
        ],
        spheres=[{"at": (BALL[0], BALL[1], FLOOR + BALL[2]), "radius": RADIUS, "ceiling": ceiling}],
        vpoles=[{"at": (VPOLE[0], VPOLE[1], FLOOR + VPOLE[2]), "radius": VPOLE_R, "floor": FLOOR}],
        prisms=[
            {
                "at": (SURVEY_PRISM[0], SURVEY_PRISM[1], FLOOR + SURVEY_PRISM[2]),
                "yaw": lane.azimuth(*SURVEY_PRISM[:2]),
                "floor": FLOOR,
            }
        ],
        prisms360=[{"at": (PRISM360[0], PRISM360[1], FLOOR + PRISM360[2]), "floor": FLOOR}],
        retro_panels=[
            {"at": t.at, "yaw": lane.azimuth(*t.at[:2]), "size": t.size, "cell": 0.02}
            for t in PANELS
            if "retroreflective" in t.attributes
        ],
    )
    eggs(lab, job, look)
    light_studies(lab, job, look)
    job.materials.update(looks)
    layer = job.run(SCRIPT, folder / "props.usdc")
    stage.GetRootLayer().subLayerPaths.append(f"./{Path(layer).name}")
    # The whiteboard's face on record.
    a = math.radians(toward)
    face = Gf.Vec3d(bx, by, FLOOR + bz) + Gf.Vec3d(math.sin(a), -math.cos(a), 0) * 0.0112
    w, h = BOARD[0] / 2, BOARD[1] / 2
    corners = [
        tuple(face + Gf.Vec3d(math.cos(a) * dx, math.sin(a) * dx, dz))
        for dx, dz in ((-w, -h), (w, -h), (w, h), (-w, h))
    ]
    lab.face(
        Target("whiteboard", (bx, by, FLOOR + bz), BOARD, base="steel", coating="paint_clearcoat"), corners
    )
    # An AprilTag on every side of the prism.
    for k in range(8):
        facing = math.radians(prism_yaw + 45 * k)
        at = (
            OCTAGON[0] + math.sin(facing) * APOTHEM,
            OCTAGON[1] - math.cos(facing) * APOTHEM,
            FLOOR + PRISM_LOW + PRISM / 2,
        )
        picture, placed = charts.apriltag(80 + k, 300)
        size = (0.15, 0.15 * picture.height / picture.width)
        turn = prism_yaw + 45 * k - lane.azimuth(*at[:2])
        lab.chart(
            Target(f"octagon_{k}", at, size, picture="tag", base="paper", thick=0.002, turn=turn),
            (picture, placed),
            stand=False,
        )
    # The fan, each poster hung on two cables.
    cable = Target("cable", (0.0, 1.0, 0.0), (1, 1), (0.6, 0.6, 0.62), base="steel")
    for k, (x, turn) in enumerate(FAN):
        picture, placed = charts.apriltag(90 + k)
        size = (0.35, 0.35 * picture.height / picture.width)
        poster = Target(
            f"turned_{'l' if turn > 0 else 'r' if turn < 0 else ''}{abs(turn):.0f}",
            (x, FAN_Y, FLOOR + FAN_HIGH),
            size,
            picture="tag",
            base="paper",
            turn=turn,
        )
        lab.chart(poster, (picture, placed), stand=False)
        b = math.radians(lane.azimuth(x, FAN_Y) + turn)
        top = FLOOR + FAN_HIGH + size[1] / 2
        for side in (-0.14, 0.14):
            cx, cy = x + math.cos(b) * side, FAN_Y + math.sin(b) * side
            _box(
                stage,
                f"/World/Cables/fan_{k}_{'lr'[side > 0]}",
                (cx, cy, (top + ceiling) / 2),
                (0.003, 0.003, ceiling - top),
                cable,
            )


#: The easter eggs: the desk's middle (x, y; facing the sensor), the clock's middle on the back
#: wall (x, height above the floor) and radius, the door's middle on the front wall (x), the
#: colour bars' middle on the right wall (y, height), the tag hidden under the desk.
DESK, CLOCK, CLOCK_R, DOOR, BARS, HIDDEN = (-10.5, 12.0), (-1.2, 2.55), 0.16, 5.0, (-7.5, 2.05), 404


def eggs(lab, job, look) -> None:
    """A desk with a mug, a duck and a plant; a clock reading 4:20 over the whiteboard; a door
    under an exit sign; SMPTE colour bars on the right wall; AprilTag 404 on the floor under the
    desk. Blender's parts go into `job`, their looks through `look`."""
    from .lab import AHEAD, BEHIND, FLOOR, RIGHT

    stage, folder = lab.stage, lab.folder
    look("Desk", (0.55, 0.42, 0.3), "wood", "clearcoat", rough=0.35)
    look("Mug", (0.92, 0.92, 0.9), "ceramic_glass", rough=0.2)
    look("Coffee", (0.12, 0.06, 0.03), "water", rough=0.05)
    look("Duck", (0.98, 0.82, 0.08), "rubber", rough=0.4)
    look("DuckBeak", (0.95, 0.45, 0.05), "rubber", rough=0.4)
    look("DuckEyes", (0.02, 0.02, 0.02), "plastic", rough=0.1)
    look("PlantPot", (0.62, 0.33, 0.2), "ceramic_glass", rough=0.6)
    look("PlantLeaves", (0.15, 0.42, 0.12), "leaf_grass", rough=0.5)
    look("ClockRim", (0.08, 0.08, 0.09), "plastic", rough=0.3)
    look("ClockBack", (0.9, 0.9, 0.88), "plastic", rough=0.5)
    look("Door", (0.62, 0.6, 0.56), "wood", "paint", rough=0.4)
    look("DoorFrame", (0.4, 0.4, 0.42), "steel", "paint", rough=0.4)
    look("DoorHandle", (0.75, 0.76, 0.78), "aluminum", rough=0.25)
    look("ExitBox", (0.9, 0.9, 0.9), "plastic", rough=0.4)
    dx, dy = DESK
    job.meta.update(
        desks=[{"at": (dx, dy, FLOOR), "yaw": lane.azimuth(dx, dy), "top": 0.75}],
        clocks=[{"at": (CLOCK[0], AHEAD, FLOOR + CLOCK[1]), "yaw": 0.0, "radius": CLOCK_R}],
        doors=[{"at": (DOOR, BEHIND, FLOOR), "yaw": 180.0}],
    )
    # Faces laid on: the clock's, the exit sign's (lit: a sign shines), the colour bars.
    charts.clock_face(4, 20).save(folder / "clock.png")
    lane._plane(
        stage,
        "/World/Eggs/ClockFace",
        (CLOCK[0], AHEAD - 0.004, FLOOR + CLOCK[1]),
        (2 * CLOCK_R, 2 * CLOCK_R),
        "clock.png",
        "plastic",
    )
    charts.exit_sign().save(folder / "exit.png")
    lane._plane(
        stage,
        "/World/Eggs/ExitFace",
        (DOOR, BEHIND + 0.082, FLOOR + 2.3),
        (0.4, 0.15),
        "exit.png",
        "plastic",
        yaw=180.0,
    )
    _glow(stage, "/World/Looks/ExitFace", "./exit.png")
    charts.smpte_bars().save(folder / "smpte_bars.png")
    lane._plane(
        stage,
        "/World/Eggs/ColourBars",
        (RIGHT - 0.006, BARS[0], FLOOR + BARS[1]),
        (1.6, 0.9),
        "smpte_bars.png",
        "paper",
        yaw=-90.0,
    )
    lab.face(
        Target("colour_bars", (RIGHT - 0.006, BARS[0], FLOOR + BARS[1]), (1.6, 0.9), base="paper"),
        _wall(RIGHT - 0.006, BARS[0], FLOOR + BARS[1], (1.6, 0.9), (-1.0, 0.0)),
    )
    picture, placed = charts.apriltag(HIDDEN, 200)
    side = 0.12
    hx, hy, hz = dx, dy, FLOOR + 0.002
    picture.save(folder / "hidden_tag.png")
    lane._plane(
        stage,
        "/World/Eggs/HiddenTag",
        (hx, hy, hz),
        (side, side * picture.height / picture.width),
        "hidden_tag.png",
        "paper",
        flat=True,
    )
    h = side * picture.height / picture.width / 2
    lab.face(
        Target("hidden_tag", (hx, hy, hz), (side, 2 * h), base="paper"),
        [
            (hx - side / 2, hy - h, hz),
            (hx + side / 2, hy - h, hz),
            (hx + side / 2, hy + h, hz),
            (hx - side / 2, hy + h, hz),
        ],
        picture,
        placed,
    )


def _glow(stage, path: str, texture: str) -> None:
    """Material `path` lit by its own picture, as a sign is."""
    from pxr import Sdf, UsdShade

    surface = UsdShade.Shader(stage.GetPrimAtPath(f"{path}/Surface"))
    reader = UsdShade.Shader(stage.GetPrimAtPath(f"{path}/Texture"))
    surface.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        reader.ConnectableAPI(), "rgb"
    )
    _ = texture


def _wall(x: float, y: float, z: float, size: tuple[float, float], facing: tuple[float, float]) -> list:
    """The corners of a picture on a wall (bottom left, bottom right, top right, top left as seen
    facing it), its middle at x, y, z, facing `facing`."""
    right = (-facing[1], facing[0])
    w, h = size[0] / 2, size[1] / 2
    return [
        (x - right[0] * w, y - right[1] * w, z - h),
        (x + right[0] * w, y + right[1] * w, z - h),
        (x + right[0] * w, y + right[1] * w, z + h),
        (x - right[0] * w, y - right[1] * w, z + h),
    ]


#: The right region's light studies: the probe balls' middle (degrees left of ahead, metres
#: out, height above the floor) and radius; the corner reflector's (degrees, metres) and edge;
#: the bare flare point's (degrees, metres, height above the floor).
PROBES, PROBE_R = (-92.0, 8.0, 1.5), 0.12
REFLECTOR, REFLECTOR_EDGE = (-75.0, 9.0), 0.6
FLARE = (-98.0, 11.0, 2.2)


def _polar(degrees: float, out: float) -> tuple[float, float]:
    a = math.radians(degrees)
    return (-out * math.sin(a), out * math.cos(a))


def light_studies(lab, job, look) -> None:
    """A chrome ball and an 18% grey ball on a stand; a trihedral corner reflector on the floor;
    a bare bright point for flare and ghosts, seen as a small lamp."""
    from pxr import Gf, Sdf, UsdGeom, UsdLux

    from .lab import FLOOR

    look("ChromeBall", (0.97, 0.97, 0.97), "steel", rough=0.0)
    look("GreyBall", (0.46, 0.46, 0.46), "plastic", rough=0.9)  # 18% grey, in sRGB
    look("ProbeStand", (0.05, 0.05, 0.05), "steel", "paint", rough=0.4)
    look("CornerReflector", (0.85, 0.86, 0.88), "aluminum", rough=0.05)
    px, py = _polar(*PROBES[:2])
    rx, ry = _polar(*REFLECTOR)
    job.meta.update(
        probes=[{"at": (px, py, FLOOR + PROBES[2]), "radius": PROBE_R, "floor": FLOOR}],
        reflectors=[
            {
                "at": (rx, ry, FLOOR + REFLECTOR_EDGE * 0.6),
                "yaw": lane.azimuth(rx, ry),
                "size": REFLECTOR_EDGE,
                "up": 15.0,
            }
        ],
    )
    fx, fy = _polar(*FLARE[:2])
    light = UsdLux.SphereLight.Define(lab.stage, "/World/Lights/Flare")
    light.CreateRadiusAttr(0.01)
    light.CreateIntensityAttr(5e6)
    light.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(True)
    UsdGeom.Xformable(light).AddTranslateOp().Set(Gf.Vec3d(fx, fy, FLOOR + FLARE[2]))
