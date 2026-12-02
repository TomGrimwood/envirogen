"""The optics lab: a closed room lit as an office is, from recessed panels in a suspended
ceiling, the sensors in its middle and charts on stands all round them at known places, so a
rig of any arrangement sees some whichever way its sensors face.

The rig sits on `Frames/SensorMount` `HEIGHT` above the floor, looking along +Y. Ahead, in
rows by distance and height so nothing hides what is behind it: at 3 m a colour checker,
AprilTags (tag36h11), a ChArUco board and QR codes; a board of AprilTags turned 40° off at
4.5 m; at 6 m a resolution chart, a Siemens star, more AprilTags and a checkerboard; at 9 m
panes of glass in aluminium frames (forestgen's green window glass, clear, frosted, acrylic),
each 40 cm in front of a board of AprilTags; a glass display cube on a plinth at 10.5 m with a
tagged block inside; at 13 m lidar panels (white paper, cardboard, black rubber, aluminium,
mirror, retroreflective). To either side and behind (`AROUND`), rows of charts at 4 and 8 m:
AprilGrids, AprilTag boards, circle grids, checkerboards, ChArUco boards, colour checkers,
slanted edges. AprilTags and survey targets along every wall, a degree band round them, rings
and rays on the floor. And a desk with a mug, a duck and a plant, a clock, an exit.
Every surface carries what RTX's lidar reads (`omni:simready:nonvisual:*`). Where each target's
face and each AprilTag's corners are is on record in the scene itself (`truth`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

from . import charts, lane, posters, stations, study, truth
from .lane import FRAME, Target

HEIGHT = 1.6
#: The room, from the sensor: x across, y along, the ceiling's height above the floor.
LEFT, RIGHT, BEHIND, AHEAD, CEILING = -13.0, 13.0, -13.0, 15.0, 3.0
FLOOR = -HEIGHT
#: The degree bands' middle, above the floor (metres): clear of the wall targets.
BAND = 2.35
#: The ceiling's lights: recessed 60 cm panels on a 2.4 by 2.4 m grid, office white.
LIGHTS_ACROSS = tuple(-10.8 + 3.6 * k for k in range(7))
LIGHTS_ALONG = tuple(-10.8 + 3.6 * k for k in range(8))


@dataclass(frozen=True)
class Room:
    """An office room round the sensor (metres from it: x across, y along), its ceiling's height
    above the floor, and where its ceiling lights are (x, y)."""

    left: float
    right: float
    behind: float
    ahead: float
    ceiling: float
    lights_across: tuple[float, ...]
    lights_along: tuple[float, ...]


#: The lab's room.
LAB = Room(LEFT, RIGHT, BEHIND, AHEAD, CEILING, LIGHTS_ACROSS, LIGHTS_ALONG)
LIGHT_SIZE, LIGHT, KELVIN = 0.6, 9000.0, 4800.0
#: Walls and ceiling: off-white paint, white ceiling tiles.
WALL, TILE = (0.78, 0.77, 0.74), (0.86, 0.86, 0.85)
#: The suspended ceiling's grid: T-bars every 60 cm, 24 mm wide, 6 mm below the tiles, painted
#: steel a shade greyer than the tiles.
GRID_STEP, GRID_WIDTH, GRID_DEPTH, GRID = 0.6, 0.024, 0.006, (0.74, 0.74, 0.72)

#: The charts on stands: what is drawn on each, where its middle is (x, y, z), metres across,
#: and degrees turned further than facing the sensors.
STANDS = {
    "colour_checker": (charts.colour_checker, (-2.55, 4.2, -0.8), 0.9, 0.0),
    "apriltags": (lambda: charts.apriltags(4, 3, 200, 0), (-0.83, 4.2, -0.8), 1.2, 0.0),
    "charuco": (charts.charuco, (0.98, 4.2, -0.8), 1.05, 0.0),
    "qr_codes": (charts.qr_codes, (2.55, 4.2, -0.8), 0.75, 0.0),
    "apriltags_turned": (lambda: charts.apriltags(3, 2, 200, 12), (-3.9, 6.0, -0.8), 1.2, 40.0),
    "resolution": (charts.resolution, (-3.6, 7.6, 0.45), 2.1, 0.0),
    "siemens_star": (posters.siemens_star, (-1.2, 7.6, 0.45), 1.2, 0.0),
    "apriltags_far": (lambda: charts.apriltags(4, 3, 200, 18), (0.9, 7.6, 0.45), 1.5, 0.0),
    "checkerboard": (posters.checkerboard, (3.15, 7.6, 0.45), 1.35, 0.0),
}
#: Glass at 9 m, floor to 2.2 m, each in an aluminium frame, a board of AprilTags 40 cm behind.
PANES = (
    Target("green_window", (-4.4, 9.0, FLOOR + 1.1), (1.4, 2.2), (0.7, 0.8, 0.66), base="clear_glass", opacity=0.5, look="forest_glass", thick=0.01),
    Target("clear_glass", (-2.8, 9.0, FLOOR + 1.1), (1.4, 2.2), (0.9, 0.95, 1.0), base="clear_glass", attributes=("visually_transparent",), opacity=0.12, thick=0.01),
    Target("frosted_glass", (2.8, 9.0, FLOOR + 1.1), (1.4, 2.2), (0.9, 0.9, 0.95), base="frosted_glass", attributes=("visually_transparent",), opacity=0.55, thick=0.01),
    Target("acrylic", (4.4, 9.0, FLOOR + 1.1), (1.4, 2.2), (0.92, 0.95, 0.97), base="plexiglass", attributes=("visually_transparent",), opacity=0.15, thick=0.01),
)  # fmt: skip
#: The glass display cube: its middle, its size; on a plinth; a tagged block inside.
CUBE, CUBE_SIZE, PLINTH = (0.0, 10.5, FLOOR + 1.15), 0.7, 0.8
#: Lidar panels at 13 m, 0.6 m square, a metre off the floor, three either side of the cube.
PANELS = tuple(
    Target(
        name,
        ((-2.3, -1.6, -0.9, 0.9, 1.6, 2.3)[k], 13.0, FLOOR + 1.0),
        (0.6, 0.6),
        colour,
        base=base,
        attributes=attributes,
    )
    for k, (name, colour, base, attributes) in enumerate(
        (
            ("white_paper", (0.88, 0.88, 0.86), "paper", ("none",)),
            ("cardboard", (0.55, 0.45, 0.33), "cardboard", ("none",)),
            ("black_rubber", (0.04, 0.04, 0.04), "rubber", ("none",)),
            ("aluminium", (0.8, 0.8, 0.82), "aluminum", ("none",)),
            ("mirror", (0.95, 0.95, 0.95), "mirror", ("none",)),
            ("retroreflective", (0.9, 0.9, 0.85), "mirror", ("retroreflective",)),
        )
    )
)


class _Lab:
    """The stage being written and its folder; what is where put on record in it (`truth`)."""

    def __init__(self, stage: Usd.Stage, folder: Path) -> None:
        self.stage, self.folder = stage, folder

    def chart(
        self, t: Target, drawn: Image.Image | tuple[Image.Image, charts.Placed], stand: bool = True
    ) -> None:
        """Target `t` with picture `drawn` (and the tags on it) on its face, on a stand."""
        picture, placed = drawn if isinstance(drawn, tuple) else (drawn, [])
        picture.save(self.folder / f"{t.name}.png")
        lane._target(self.stage, t, f"{t.name}.png")
        if stand:
            _stand(self.stage, t)
        self.face(t, lane.corners(t), picture, placed)

    def face(
        self, t: Target, corners: list, picture: Image.Image | None = None, placed: charts.Placed = ()
    ) -> None:
        """Target `t` on record with its face's `corners`, and each tag `placed` on its `picture`
        with its corners (as OpenCV gives them: top left, top right, bottom right, bottom left)."""
        truth.target(self.stage, t, corners)
        if not placed or picture is None:
            return
        bottom_left, _, top_right, top_left = (Gf.Vec3d(*c) for c in corners)
        across, down = top_right - top_left, bottom_left - top_left

        def at(u: float, v: float) -> list[float]:
            p = top_left + across * (u / picture.width) + down * (v / picture.height)
            return [round(p[0], 5), round(p[1], 5), round(p[2], 5)]

        for number, x, y, size in placed:
            box = [at(x, y), at(x + size, y), at(x + size, y + size), at(x, y + size)]
            truth.tag(self.stage, number, box)


def wall_chart(lab: _Lab, name: str, picture: Image.Image, at, width: float, facing) -> None:
    """Chart `name` showing `picture`, `width` across, hung flat (no stand) with its back on `at`
    (x, y, z from the sensor: a wall, a frame) and its face looking along `facing` (across the
    floor); on record."""
    nx, ny = facing
    size = (width, width * picture.height / picture.width)
    centre = (at[0] + nx * 0.012, at[1] + ny * 0.012, at[2])  # its middle: half its thickness out from `at`
    turn = math.degrees(math.atan2(nx, -ny)) - lane.azimuth(centre[0], centre[1])
    lab.chart(Target(name, centre, size, picture=name, base="paper", thick=0.02, turn=turn), picture, stand=False)


def write(folder: str | Path, name: str = "OpticsLab", room: Room = LAB) -> Path:
    """The lab in `folder`: `<name>.usda` (what is where on record in it, `truth`) and its
    pictures, in `room` (its own, or one bigger round it). Returns the file."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.usda").unlink(missing_ok=True)  # remade in place
    stage = Usd.Stage.CreateNew(str(folder / f"{name}.usda"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    stage.GetRootLayer().documentation = (
        "An optics lab round /World/Frames/SensorMount (rangegen). /World/Truth says what is where."
    )
    UsdGeom.Scope.Define(stage, "/World/Frames")
    UsdGeom.Xform.Define(stage, FRAME)
    _room(stage, folder, room)
    overview(stage, (LEFT + 1.0, BEHIND + 1.0, FLOOR + CEILING - 0.3), (0.0, 5.0, -0.6))
    lab = _Lab(stage, folder)
    for chart, (draw, at, width, turn) in STANDS.items():
        drawn = draw()
        picture = drawn[0] if isinstance(drawn, tuple) else drawn
        width = real_width(chart, picture, width)
        size = (width, width * picture.height / picture.width)
        lab.chart(Target(chart, at, size, picture=chart, base="paper", turn=turn), drawn)
        backing = Target(
            f"{chart}_back",
            at,
            (size[0] + 0.05, size[1] + 0.05),
            (0.12, 0.12, 0.13),
            base="aluminum",
            coating="paint",
            thick=0.015,
            turn=turn,
        )
        _behind_by(stage, backing, 0.012)
    for k, t in enumerate(PANES):
        lane._target(stage, t, None)
        _frame(stage, t)
        lab.face(t, lane.corners(t))
        x, y, _ = t.at
        drawn = charts.apriltag(30 + k)  # one big tag: can the camera read it through the glass?
        size = (0.6, 0.6 * drawn[0].height / drawn[0].width)
        board = Target(
            f"{t.name}_tags", (x * (y + 0.4) / y, y + 0.4, -0.3), size, picture="tags", base="paper"
        )
        lab.chart(board, drawn)
    _cube(lab)
    for t in PANELS:
        if "retroreflective" not in t.attributes:  # that one Blender makes, of microprisms
            lane._target(stage, t, None)
        _stand(stage, t)
        lab.face(t, lane.corners(t))
    _around(lab)
    _walls(lab)
    _bands(lab)
    stations.write(lab)
    stage.Save()
    return folder / f"{name}.usda"


def _room(stage: Usd.Stage, folder: Path, room: Room | None = None) -> None:
    """Room `room` (the lab's when None): the floor (metre lines), off-white walls, a ceiling
    of white tiles in a steel grid (two materials), its lights."""
    room = room or LAB
    charts.floor(room.left, room.right, room.behind, room.ahead).save(folder / "floor.png")
    lane._plane(
        stage,
        "/World/Room/Floor",
        ((room.left + room.right) / 2, (room.ahead + room.behind) / 2, FLOOR),
        (room.right - room.left, room.ahead - room.behind),
        "floor.png",
        "vinyl",
        flat=True,
    )
    top = FLOOR + room.ceiling
    tiles = lane._quad(
        stage,
        "/World/Room/Ceiling",
        ((room.left + room.right) / 2, (room.ahead + room.behind) / 2, top),
        (room.right - room.left, room.ahead - room.behind),
        flat=True,
        down=True,  # into the room
    )
    tile = Target(
        "Ceiling",
        ((room.left + room.right) / 2, (room.ahead + room.behind) / 2, top),
        (room.right - room.left, room.ahead - room.behind),
        TILE,
        base="concrete",  # painted mineral fibre: as RTX's lidar reads a painted ceiling tile
        coating="paint",
        rough=0.05,  # glossy tiles: they mirror the lab, as an office's do
    )
    UsdShade.MaterialBindingAPI.Apply(tiles.GetPrim()).Bind(
        lane._material(stage, "/World/Looks/Ceiling", tile, None)
    )
    _ceiling_grid(stage, top, room)
    for wall, centre, size in (
        (
            "Left",
            (room.left - 0.1, (room.ahead + room.behind) / 2, (FLOOR + top) / 2),
            (0.2, room.ahead - room.behind, room.ceiling + 0.4),
        ),
        (
            "Right",
            (room.right + 0.1, (room.ahead + room.behind) / 2, (FLOOR + top) / 2),
            (0.2, room.ahead - room.behind, room.ceiling + 0.4),
        ),
        (
            "Back",
            ((room.left + room.right) / 2, room.ahead + 0.1, (FLOOR + top) / 2),
            (room.right - room.left + 0.4, 0.2, room.ceiling + 0.4),
        ),
        (
            "Front",
            ((room.left + room.right) / 2, room.behind - 0.1, (FLOOR + top) / 2),
            (room.right - room.left + 0.4, 0.2, room.ceiling + 0.4),
        ),
        (
            "Slab",
            ((room.left + room.right) / 2, (room.ahead + room.behind) / 2, top + 0.3),
            (room.right - room.left + 0.4, room.ahead - room.behind + 0.4, 0.2),
        ),
    ):
        _box(
            stage,
            f"/World/Room/{wall}",
            centre,
            size,
            Target(wall, centre, (1, 1), WALL_COLOURS.get(wall, WALL), base="concrete", coating="paint"),
        )
    for x in room.lights_across:
        for y in room.lights_along:
            path = f"/World/Lights/L{x:+.1f}_{y:+.1f}".replace("+", "p").replace("-", "m").replace(".", "_")
            light = UsdLux.RectLight.Define(stage, path)
            light.CreateWidthAttr(LIGHT_SIZE)
            light.CreateHeightAttr(LIGHT_SIZE)
            light.CreateIntensityAttr(LIGHT)
            light.CreateEnableColorTemperatureAttr(True)
            light.CreateColorTemperatureAttr(KELVIN)
            # seen as a lit panel in the ceiling, as an office's lights are
            light.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(True)
            UsdGeom.Xformable(light).AddTranslateOp().Set(Gf.Vec3d(x, y, top - 0.005))


def _ceiling_grid(stage: Usd.Stage, top: float, room: Room) -> None:
    """The suspended ceiling's T-bars (`GRID_*`) as one mesh of thin boxes just under the
    tiles, across and along the room, in painted steel."""
    points: list[Gf.Vec3f] = []
    counts: list[int] = []
    indices: list[int] = []

    def bar(x0: float, y0: float, x1: float, y1: float) -> None:
        z0, z1 = top - GRID_DEPTH, top - 0.0005  # just under the tiles: never the same face
        base = len(points)
        points.extend(
            Gf.Vec3f(x, y, z) for z in (z0, z1) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
        )
        for face in ((0, 1, 2, 3), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)):
            counts.append(4)
            indices.extend(base + i for i in face)

    half = GRID_WIDTH / 2
    across = int((room.right - room.left) / GRID_STEP)
    along = int((room.ahead - room.behind) / GRID_STEP)
    for k in range(1, across):
        x = room.left + k * GRID_STEP
        bar(x - half, room.behind, x + half, room.ahead)
    for k in range(1, along):
        y = room.behind + k * GRID_STEP
        bar(room.left, y - half, room.right, y + half)
    mesh = UsdGeom.Mesh.Define(stage, "/World/Room/CeilingGrid")
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    steel = Target("CeilingGrid", (0.0, 0.0, top), (1, 1), GRID, base="steel", coating="paint", rough=0.35)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(
        lane._material(stage, "/World/Looks/CeilingGrid", steel, None)
    )


#: Where a range's corner view is (an Xform a camera put on it looks from: USD's camera axes,
#: looking along its -Z, its +Y up).
OVERVIEW = "/World/Frames/Overview"


def overview(stage: Usd.Stage, at: tuple[float, float, float], aim: tuple[float, float, float]) -> None:
    """The range's corner view (`OVERVIEW`): from `at`, looking at `aim`, level (its up as near
    the room's up as it can be)."""
    f = Gf.Vec3d(*aim) - Gf.Vec3d(*at)
    f.Normalize()
    right = Gf.Cross(f, Gf.Vec3d(0, 0, 1))
    right.Normalize()
    up = Gf.Cross(right, f)
    m = Gf.Matrix4d(1.0)
    for row, axis in enumerate((right, up, -f)):
        m.SetRow(row, Gf.Vec4d(axis[0], axis[1], axis[2], 0.0))
    m.SetRow(3, Gf.Vec4d(*at, 1.0))
    UsdGeom.Xform.Define(stage, OVERVIEW).MakeMatrixXform().Set(m)  # anew, over any before


#: The walls, seen from the sensor: name, from (x, y) to (x, y) left to right, the way its
#: face turns (degrees: its face looks along -Y turned so), the way it faces (across the floor).
WALLS = (
    ("left", (LEFT, BEHIND), (LEFT, AHEAD), 90.0, (1.0, 0.0)),
    ("back", (LEFT, AHEAD), (RIGHT, AHEAD), 0.0, (0.0, -1.0)),
    ("right", (RIGHT, AHEAD), (RIGHT, BEHIND), -90.0, (-1.0, 0.0)),
    ("front", (RIGHT, BEHIND), (LEFT, BEHIND), 180.0, (0.0, 1.0)),
)
#: How far apart things on the walls are (metres), and the first wall tag's id.
WALL_STEP, WALL_TAGS = 3.0, 300


def _walls(lab: _Lab) -> None:
    """Along every wall at the sensor's height, every `WALL_STEP` metres: survey targets and
    AprilTags in turn."""
    number, tag = 1, WALL_TAGS
    for name, start, end, yaw, facing in WALLS:
        length = math.dist(start, end)
        steps = int(length // WALL_STEP)
        for k in range(1, steps):
            u = k * WALL_STEP / length
            x = start[0] + (end[0] - start[0]) * u + facing[0] * 0.006
            y = start[1] + (end[1] - start[1]) * u + facing[1] * 0.006
            if (k + len(name)) % 2:
                t = Target(f"T{number:02d}", (x, y, 0.0), (0.3, 0.39), picture="survey", base="paper")
                picture, placed = charts.survey_target(number), []
                number += 1
            else:
                picture, placed = charts.apriltag(tag)
                t = Target(
                    f"tag_{tag}",
                    (x, y, 0.0),
                    (0.4, 0.4 * picture.height / picture.width),
                    picture="tag",
                    base="paper",
                )
                tag += 1
            picture.save(lab.folder / f"{t.name}.png")
            lane._plane(lab.stage, f"/World/Walls/{t.name}", t.at, t.size, f"{t.name}.png", "paper", yaw=yaw)
            lab.face(t, _wall_corners(t, facing), picture, placed)


def _bands(lab: _Lab) -> None:
    """A degree band (`charts.degree_band`) along every wall, `BAND` above the floor: which way
    each part of the room is from the sensor."""
    z = FLOOR + BAND
    for name, start, end, yaw, facing in WALLS:
        picture = charts.degree_band(start, end)
        picture.save(lab.folder / f"band_{name}.png")
        inset = 0.004  # just off the wall, into the room
        at = ((start[0] + end[0]) / 2 + facing[0] * inset, (start[1] + end[1]) / 2 + facing[1] * inset, z)
        lane._plane(
            lab.stage,
            f"/World/Walls/band_{name}",
            at,
            (math.dist(start, end), 0.14),
            f"band_{name}.png",
            "paper",
            yaw=yaw,
        )


#: The charts round the sensor besides those ahead, each region its own kind of study (and its
#: own wall colour, `WALL_COLOURS`): (chart, metres across, degrees left of ahead, metres out,
#: height of its middle from the sensor's, degrees turned further than facing the sensor,
#: degrees leant back). Left: geometry and calibration. Behind: image quality. Right: light and
#: reflection (with the probe balls, the corner reflector and the flare point, `stations`).
AROUND = (
    ("aprilgrid", 1.44, 68, 5.0, -0.5, 35, 15),
    ("circles", 0.96, 84, 4.0, -0.8, -25, -20),
    ("checkerboard", 1.44, 97, 6.3, -0.2, 40, -10),
    ("charuco", 1.6, 112, 5.3, -0.6, -35, 25),
    ("aprilgrid", 1.92, 79, 10.1, 0.4, -20, 10),
    ("dot_grid", 2.4, 99, 12.0, 0.5, 15, 0),
    ("apriltags", 1.76, 118, 9.5, 0.2, 45, -15),
    ("dead_leaves", 1.28, 148, 5.0, -0.5, 20, 10),
    ("zone_plate", 1.28, 164, 4.4, -0.7, -15, -15),
    ("oecf", 1.28, 179, 5.7, -0.4, 10, 20),
    ("it8", 1.6, 195, 5.0, -0.6, -30, 5),
    ("siemens_star", 1.44, 211, 4.8, -0.6, 25, -10),
    ("aprilgrid", 1.92, 171, 10.7, 0.5, 30, -5),
    ("slanted_edge", 1.44, 191, 10.1, 0.3, -40, 15),
    ("focus_ruler", 0.25, 157, 7.6, -0.75, 0, 50),
    ("ronchi", 1.28, -70, 5.0, -0.5, -20, 10),
    ("colour_checker", 1.12, -84, 4.4, -0.7, 30, -15),
    ("apriltags", 1.76, -101, 6.3, -0.2, -40, 20),
    ("circles", 1.28, -116, 5.7, -0.5, 25, -10),
    ("resolution", 2.24, -80, 11.4, 0.5, 20, 5),
    ("charuco", 1.76, -110, 10.7, 0.3, -30, -20),
)


def real_width(chart: str, picture: Image.Image, width: float) -> float:
    """A chart's width in metres: a standard one's real size (a ColorChecker Classic, Kalibr's
    AprilGrid), else `width` (a print made to any size)."""
    if chart == "colour_checker":
        return charts.COLOUR_CHECKER[0]
    if chart == "aprilgrid":
        return charts.aprilgrid_width(picture)
    return width


#: The first id of the tags on `AROUND`'s charts.
AROUND_TAGS = 100
#: Each wall's paint: the region it closes known at a glance.
WALL_COLOURS = {
    "Back": (0.8, 0.79, 0.76),  # ahead: off-white
    "Left": (0.6, 0.72, 0.86),  # pale blue
    "Right": (0.93, 0.87, 0.58),  # pastel yellow
    "Front": (0.64, 0.75, 0.6),  # behind: sage green
}


def _around(lab: _Lab) -> None:
    """`AROUND`'s charts, on stands, each with its backing."""
    tag = AROUND_TAGS
    for k, (chart, width, degrees, out, z, turn, tilt) in enumerate(AROUND):
        drawn: Image.Image | tuple[Image.Image, charts.Placed]
        if chart == "aprilgrid":
            drawn = charts.aprilgrid(6, 6, 160, tag)
            tag += 36
        elif chart == "apriltags":
            drawn = charts.apriltags(4, 3, 200, tag)
            tag += 12
        else:
            drawn = {
                "circles": lambda: charts.circle_grid(),
                "checkerboard": posters.checkerboard,
                "charuco": charts.charuco,
                "slanted_edge": posters.slanted_edge,
                "colour_checker": charts.colour_checker,
                "siemens_star": posters.siemens_star,
                "resolution": charts.resolution,
                "dead_leaves": study.dead_leaves,
                "zone_plate": study.zone_plate,
                "oecf": study.oecf,
                "it8": study.it8,
                "dot_grid": study.dot_grid,
                "ronchi": study.ronchi,
                "focus_ruler": study.focus_ruler,
            }[chart]()
        picture = drawn[0] if isinstance(drawn, tuple) else drawn
        width = real_width(chart, picture, width)
        size = (width, width * picture.height / picture.width)
        half = size[1] / 2 * math.cos(math.radians(tilt))
        z = min(
            max(z, FLOOR + 0.35 + half), FLOOR + CEILING - 0.25 - half
        )  # off the floor, under the ceiling
        a = math.radians(degrees)
        at = (-out * math.sin(a), out * math.cos(a), z)
        t = Target(f"{chart}_{k:02d}", at, size, picture=chart, base="paper", turn=turn, tilt=tilt)
        lab.chart(t, drawn)
        backing = Target(
            f"{t.name}_back",
            at,
            (size[0] + 0.05, size[1] + 0.05),
            (0.12, 0.12, 0.13),
            base="aluminum",
            coating="paint",
            thick=0.015,
            turn=turn,
            tilt=tilt,
        )
        _behind_by(lab.stage, backing, 0.012)


def _cube(lab: _Lab) -> None:
    """A glass display cube on a white plinth, a block inside with an AprilTag on its front."""
    x, y, z = CUBE
    s = CUBE_SIZE
    plinth = Target(
        "plinth", (x, y, FLOOR + PLINTH / 2), (s, s), (0.85, 0.85, 0.83), base="wood", coating="paint"
    )
    _box(lab.stage, "/World/Cube/Plinth", plinth.at, (s, s, PLINTH), plinth)
    for side, centre, size in (
        ("front", (x, y - s / 2, z), (s, 0.01, s)),
        ("back", (x, y + s / 2, z), (s, 0.01, s)),
        ("left", (x - s / 2, y, z), (0.01, s, s)),
        ("right", (x + s / 2, y, z), (0.01, s, s)),
        ("top", (x, y, z + s / 2), (s, s, 0.01)),
    ):
        pane = Target(
            f"cube_{side}",
            centre,
            (s, s),
            (0.9, 0.95, 1.0),
            base="clear_glass",
            attributes=("visually_transparent",),
            opacity=0.12,
        )
        _box(lab.stage, f"/World/Cube/{side}", centre, size, pane)
    lab.face(
        Target(
            "glass_cube", (x, y - s / 2, z), (s, s), base="clear_glass", attributes=("visually_transparent",)
        ),
        lane.corners(Target("c", (x, y - s / 2, z), (s, s))),
    )
    block = Target(
        "cube_block", (x, y, FLOOR + PLINTH + 0.25), (0.5, 0.5), (0.3, 0.3, 0.32), base="plastic", thick=0.5
    )
    lane._target(lab.stage, block, None)
    picture, placed = charts.apriltag(36, 300)
    face = Target(
        "cube_tag",
        (x, y - 0.255, FLOOR + PLINTH + 0.25),
        (0.46, 0.46 * picture.height / picture.width),
        picture="tag",
        base="paper",
        thick=0.004,
    )
    lab.chart(face, (picture, placed), stand=False)


def _behind_by(stage: Usd.Stage, t: Target, metres: float) -> None:
    """Target `t` set `metres` behind where it says, back from its face (a chart's backing)."""
    n = lane.facing(t)
    at = (t.at[0] - n[0] * metres, t.at[1] - n[1] * metres, t.at[2])
    lane._target(stage, Target(**{**t.__dict__, "at": at}), None)


def _stand(stage: Usd.Stage, t: Target) -> None:
    """A black stand under target `t`: a pole from the floor to its bottom, on a foot."""
    x, y, z = t.at
    bottom = z - t.size[1] / 2 * math.cos(math.radians(t.tilt))  # a leaning board's foot
    n = lane.facing(t)
    back = (x - n[0] * 0.04, y - n[1] * 0.04)  # behind its face
    dark = Target(f"{t.name}_stand", t.at, (1, 1), (0.05, 0.05, 0.05), base="steel", coating="paint")
    _box(
        stage,
        f"/World/Stands/{t.name}_pole",
        (*back, (FLOOR + bottom) / 2),
        (0.035, 0.035, bottom - FLOOR),
        dark,
    )
    _box(stage, f"/World/Stands/{t.name}_foot", (*back, FLOOR + 0.01), (0.45, 0.45, 0.02), dark)


def _frame(stage: Usd.Stage, t: Target) -> None:
    """An aluminium frame round pane `t`: four bars 4 cm square."""
    x, y, z = t.at
    w, h = t.size
    metal = Target(f"{t.name}_frame", t.at, (1, 1), (0.75, 0.76, 0.78), base="aluminum")
    for side, centre, size in (
        ("left", (x - w / 2 - 0.02, y, z), (0.04, 0.04, h + 0.08)),
        ("right", (x + w / 2 + 0.02, y, z), (0.04, 0.04, h + 0.08)),
        ("top", (x, y, z + h / 2 + 0.02), (w + 0.08, 0.04, 0.04)),
        ("bottom", (x, y, z - h / 2 - 0.02), (w + 0.08, 0.04, 0.04)),
    ):
        _box(stage, f"/World/Frames_{t.name}/{side}", centre, size, metal, yaw=lane.azimuth(x, y))


def _box(stage: Usd.Stage, path: str, centre, size, look: Target, yaw: float = 0.0) -> None:
    """A box `size` (x, y, z metres) with its middle at `centre`, turned `yaw` about `look`'s
    middle (frames turn with their pane), in `look`'s colour and lidar material."""
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xform = UsdGeom.Xformable(cube)
    if yaw:
        cx, cy = look.at[0], look.at[1]
        xform.AddTranslateOp(opSuffix="pivot").Set(Gf.Vec3d(cx, cy, 0.0))
        xform.AddRotateZOp().Set(yaw)
        xform.AddTranslateOp().Set(Gf.Vec3d(centre[0] - cx, centre[1] - cy, centre[2]))
    else:
        xform.AddTranslateOp().Set(Gf.Vec3d(*centre))
    xform.AddScaleOp().Set(Gf.Vec3f(*size))
    name = path.strip("/").replace("/", "_")
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(
        lane._material(stage, f"/World/Looks/{name}", look, None)
    )


def _wall_corners(t: Target, facing: tuple[float, float]) -> list[tuple[float, float, float]]:
    """The corners of wall target `t`'s face (bottom left, bottom right, top right, top left, as
    seen facing it), facing `facing` (a unit vector across the floor)."""
    x, y, z = t.at
    right = (-facing[1], facing[0])  # seen facing it, its right
    w, h = t.size[0] / 2, t.size[1] / 2
    return [
        (x - right[0] * w, y - right[1] * w, z - h),
        (x + right[0] * w, y + right[1] * w, z - h),
        (x + right[0] * w, y + right[1] * w, z + h),
        (x - right[0] * w, y - right[1] * w, z + h),
    ]
