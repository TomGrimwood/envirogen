"""The optics lab's props, made in Blender: a mobile whiteboard (its face for the marker
picture, an aluminium frame, a tray with markers and an eraser, a stand on castors), sticky
notes on it curling off its face, an octagonal prism and a ball hung from the ceiling, Leica's
vPole (a white ball spotted red, on a cross and a grip) and a 360-degree survey prism, each on a
survey pole.

    blender -b --factory-startup -P rangegen/blend/lab_props.py -- JOB_DIR OUT.usdc

`job.json` (from `rangegen.lab`) says where each goes. Writes OUT.usdc: Z up, metres, under
/World/Props, material-free meshes named by part; `rangegen.lab` binds their materials.
"""

from __future__ import annotations

import math
import random

import bmesh
import bpy
from envirogen.tools import blender_side as bs
from mathutils import Matrix, Vector

job = bs.Job.from_argv()
props = job.meta
bpy.ops.wm.read_factory_settings(use_empty=True)
COLLECTION = bpy.context.scene.collection


def place(ob, at, yaw: float = 0.0) -> None:
    """`ob` (made about its own origin) moved to `at` and turned `yaw` degrees about Z."""
    ob.matrix_world = (
        Matrix.Translation(Vector(at)) @ Matrix.Rotation(math.radians(yaw), 4, "Z") @ ob.matrix_world
    )


def box(name, size, at=(0, 0, 0), bevel: float = 0.0):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=at)
    ob = bpy.context.object
    ob.name = name
    ob.scale = size
    bpy.ops.object.transform_apply(scale=True, location=False)
    if bevel:
        mod = ob.modifiers.new("bevel", "BEVEL")
        mod.width, mod.segments = bevel, 3
        mod.limit_method = "ANGLE"
    return ob


def tube(name, a, b, radius, vertices: int = 24):
    a, b = Vector(a), Vector(b)
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=vertices, radius=radius, depth=(b - a).length, location=(a + b) / 2
    )
    ob = bpy.context.object
    ob.name = name
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(b - a)
    bpy.ops.object.shade_smooth()
    return ob


def join(name, parts):
    """`parts` made one object `name`, their modifiers applied."""
    for ob in parts:
        bpy.context.view_layer.objects.active = ob
        for mod in list(ob.modifiers):
            bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.ops.object.select_all(action="DESELECT")
    for ob in parts:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.join()
    ob = bpy.context.object
    ob.name = ob.data.name = name
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return ob


def plane(name, width, height, cuts: int = 0):
    """A rectangle `width` by `height` in local X and Z, facing -Y, UVs over it whole."""
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=cuts + 1, y_subdivisions=cuts + 1, size=1.0)
    ob = bpy.context.object
    ob.name = ob.data.name = name
    ob.scale = (width, height, 1)
    ob.rotation_euler = (math.radians(90), 0, 0)  # its +Z (normal) to -Y
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    return ob


def whiteboard(spec) -> None:
    """A mobile whiteboard, its face's middle at spec["at"], facing spec["yaw"]."""
    w, h = spec["size"]
    floor = spec["floor"]  # the floor, from the face's middle
    made = []
    face = plane("WhiteboardFace", w, h)
    face.location.y = -0.0112
    made.append(face)
    made.append(join("WhiteboardBack", [box("core", (w, 0.02, h))]))
    bars = []
    for x, z, sx, sz in (
        (0, h / 2 + 0.012, w + 0.05, 0.026),
        (0, -h / 2 - 0.012, w + 0.05, 0.026),
        (w / 2 + 0.012, 0, 0.026, h),
        (-w / 2 - 0.012, 0, 0.026, h),
    ):
        bars.append(box("bar", (sx, 0.034, sz), (x, -0.002, z), bevel=0.006))
    made.append(join("WhiteboardFrame", bars))
    tray = [box("tray", (w * 0.5, 0.075, 0.012), (0, -0.05, -h / 2 - 0.03), bevel=0.003)]
    tray.append(box("lip", (w * 0.5, 0.008, 0.03), (0, -0.085, -h / 2 - 0.02), bevel=0.002))
    made.append(join("WhiteboardTray", tray))
    bodies, caps = [], {}
    for k, colour in enumerate(("black", "blue", "red")):
        x = -0.35 + 0.06 * k
        bodies.append(
            tube("marker", (x - 0.06, -0.05, -h / 2 - 0.013), (x + 0.06, -0.05, -h / 2 - 0.013), 0.0095)
        )
        caps[colour] = tube(
            f"cap_{colour}", (x + 0.06, -0.05, -h / 2 - 0.013), (x + 0.1, -0.05, -h / 2 - 0.013), 0.0105
        )
    made.append(join("MarkerBodies", bodies))
    for colour, cap in caps.items():
        made.append(join(f"MarkerCap_{colour}", [cap]))
    made.append(
        join("EraserBack", [box("eraser", (0.15, 0.05, 0.03), (0.25, -0.05, -h / 2 - 0.002), bevel=0.006)])
    )
    made.append(join("EraserFelt", [box("felt", (0.148, 0.048, 0.008), (0.25, -0.05, -h / 2 - 0.02))]))
    legs = []
    for x in (-w / 2 - 0.05, w / 2 + 0.05):
        legs.append(tube("post", (x, 0.01, floor + 0.09), (x, 0.01, h / 2 + 0.05), 0.018))
        legs.append(tube("foot", (x, -0.3, floor + 0.09), (x, 0.32, floor + 0.09), 0.02))
        legs.append(
            tube("clamp", (x, 0.01, h / 2 - 0.1), (x - math.copysign(0.05, x), 0.01, h / 2 - 0.1), 0.012)
        )
        legs.append(
            tube("clamp", (x, 0.01, -h / 2 + 0.1), (x - math.copysign(0.05, x), 0.01, -h / 2 + 0.1), 0.012)
        )
    made.append(join("WhiteboardStand", legs))
    wheels = []
    for x in (-w / 2 - 0.05, w / 2 + 0.05):
        for y in (-0.27, 0.29):
            wheels.append(tube("wheel", (x - 0.012, y, floor + 0.035), (x + 0.012, y, floor + 0.035), 0.035))
            wheels.append(box("fork", (0.03, 0.04, 0.05), (x, y, floor + 0.065), bevel=0.004))
    made.append(join("Castors", wheels))
    for k, note in enumerate(spec["notes"]):
        made.append(sticky(f"Note_{k}", note))
    for ob in made:
        place(ob, spec["at"], spec["yaw"])


def sticky(name, note):
    """A sticky note on the board's face: glued along its top, its lower part curling off."""
    s = note["size"]
    ob = plane(name, s, s, cuts=10)
    for v in ob.data.vertices:
        below = (s / 2 - v.co.z) / s  # 0 at its glued top, 1 at its bottom
        v.co.y -= note["curl"] * below**2.2
    ob.rotation_euler = (0, math.radians(note["tilt"]), 0)
    ob.location = (note["x"], -0.0115, note["z"])
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    ob.data.polygons.foreach_set("use_smooth", [True] * len(ob.data.polygons))
    return ob


def octagon(spec) -> None:
    """A prism of eight sides, `apothem` from its axis to each side's middle, `height` tall, its
    first side facing spec["yaw"]; edges rounded a little; hung from the ceiling on a cable."""
    a, height = spec["apothem"], spec["height"]
    r = a / math.cos(math.pi / 8)
    bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=r, depth=height, location=(0, 0, height / 2))
    ob = bpy.context.object
    ob.name = ob.data.name = "OctagonPrism"
    ob.rotation_euler.z = math.radians(-90 + 22.5)  # a side's middle at -Y
    bpy.ops.object.transform_apply(rotation=True)
    mod = ob.modifiers.new("bevel", "BEVEL")
    mod.width, mod.segments, mod.limit_method = 0.006, 3, "ANGLE"
    bpy.ops.object.modifier_apply(modifier="bevel")
    place(ob, spec["at"], spec["yaw"])
    x, y, z = spec["at"]
    join("Cables_octagon", [tube("cable", (x, y, z + height), (x, y, spec["ceiling"]), 0.0015, 8)])


def sphere(spec) -> None:
    """A ball hung from the ceiling on a cable."""
    radius, at = spec["radius"], Vector(spec["at"])
    bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=48, radius=radius, location=at)
    ball = bpy.context.object
    ball.name = ball.data.name = "Sphere"
    bpy.ops.object.shade_smooth()
    join(
        "Cables_ball", [tube("cable", (at.x, at.y, at.z + radius), (at.x, at.y, spec["ceiling"]), 0.0015, 8)]
    )


def survey_pole(name, foot, top) -> None:
    """A survey pole from `foot` up to `top`: carbon, a steel point, a bubble level's housing,
    held up by a bipod's two legs."""
    foot, top = Vector(foot), Vector(top)
    parts = [tube("pole", foot + Vector((0, 0, 0.04)), top, 0.0125)]
    parts.append(tube("grip", foot + Vector((0, 0, 1.05)), foot + Vector((0, 0, 1.25)), 0.015))
    parts.append(tube("level", foot + Vector((0.02, 0, 1.3)), foot + Vector((0.02, 0, 1.36)), 0.012))
    for angle in (0.0, 2.2):  # bipod legs, splayed back from the pole
        out = Vector((math.cos(angle) * 0.55, 0.45 + math.sin(angle) * 0.2, 0.0))
        parts.append(tube("leg", foot + Vector((0, 0, 1.0)), foot + out, 0.009))
    join(f"{name}Pole", parts)
    join(f"{name}Point", [tube("point", foot, foot + Vector((0, 0, 0.045)), 0.006, 12)])


def vpole(spec) -> None:
    """Leica's vPole target: a white ball spotted red on a four-armed black cross, over a
    knurled grip, a threaded stud on top; on a survey pole."""
    at, r = Vector(spec["at"]), spec["radius"]  # the ball's middle
    survey_pole("VPoleSurvey", (at.x, at.y, spec["floor"]), at - Vector((0, 0, r + 0.13)))
    bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=48, radius=r, location=at)
    ball = bpy.context.object
    ball.name = ball.data.name = "VPoleBall"
    bpy.ops.object.shade_smooth()
    base = at - Vector((0, 0, r + 0.012))
    arms = [tube("hub", base - Vector((0, 0, 0.008)), base + Vector((0, 0, 0.012)), 0.035, 32)]
    for k in range(4):
        a = math.radians(45 + 90 * k)
        reach = Vector((math.cos(a), math.sin(a), 0)) * r * 1.45
        arms.append(box("arm", (r * 1.45, 0.045, 0.018), base + reach / 2, bevel=0.006))
        arms[-1].rotation_euler.z = a
    join("VPoleCross", arms)
    join("VPoleGrip", [tube("grip", base - Vector((0, 0, 0.13)), base - Vector((0, 0, 0.008)), 0.016, 32)])
    join(
        "VPoleStud",
        [tube("stud", at + Vector((0, 0, r - 0.004)), at + Vector((0, 0, r + 0.022)), 0.0079, 16)],
    )


def corner_cube(name, radius: float, sides: int = 48):
    """A round corner-cube prism facing -Y, its front on y = 0, built exactly: three mirror faces
    at right angles meeting at a corner behind its middle, each cut by the round opening
    `radius` wide and by the front, as polygons (no booleans); and its front, a disc. The
    corner is deep enough (`radius` times 1.45) that the opening lies within all three faces.
    Returns (mirrors, front); the mirrors face in, towards the front."""
    depth = radius * 1.45
    n = Vector((1, 1, 1)).normalized()  # the corner's axis, out of its opening
    turn = n.rotation_difference(Vector((0, -1, 0))).to_matrix()
    bm = bmesh.new()
    for i in range(3):
        e1 = Vector([1.0 if k == (i + 1) % 3 else 0.0 for k in range(3)])
        e2 = Vector([1.0 if k == (i + 2) % 3 else 0.0 for k in range(3)])
        outline = [Vector((0, 0, 0))]
        for k in range(sides + 1):
            a = math.pi / 2 * k / sides
            d = e1 * math.cos(a) + e2 * math.sin(a)
            across = (d - n * d.dot(n)).length
            t = min(radius / across if across > 1e-9 else 1e9, depth / d.dot(n))
            outline.append(d * t)
        face = bm.faces.new([bm.verts.new(turn @ (p - n * depth)) for p in outline])  # front on y = 0
        inward = turn @ Vector([1.0 if k == i else 0.0 for k in range(3)])
        face.normal_update()
        if face.normal.dot(inward) < 0:
            face.normal_flip()
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    mirrors = bpy.data.objects.new(name, mesh)
    COLLECTION.objects.link(mirrors)
    bpy.ops.mesh.primitive_circle_add(vertices=64, radius=radius, fill_type="NGON", location=(0, 0, 0))
    front = bpy.context.object
    front.rotation_euler.x = math.radians(90)  # facing -Y
    bpy.ops.object.transform_apply(rotation=True)
    front.name = front.data.name = f"{name}Front"
    return mirrors, front


def ring(name, radius: float, wall: float, front: float, back: float, vertices: int = 64):
    """A ring facing -Y, `wall` thick inside `radius`, from y = `front` to `back`: its outer and
    inner walls and its two ends, as faces (no booleans)."""
    bm = bmesh.new()
    loops = {}
    for r in (radius, radius - wall):
        for y in (front, back):
            loops[r, y] = [
                bm.verts.new(
                    (r * math.cos(2 * math.pi * k / vertices), y, r * math.sin(2 * math.pi * k / vertices))
                )
                for k in range(vertices)
            ]
    inner = radius - wall
    for a, b in (
        ((radius, front), (radius, back)),
        ((inner, back), (inner, front)),
        ((inner, front), (radius, front)),
        ((radius, back), (inner, back)),
    ):
        for k in range(vertices):
            m = (k + 1) % vertices
            bm.faces.new((loops[a][k], loops[a][m], loops[b][m], loops[b][k]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    ob = bpy.data.objects.new(name, mesh)
    COLLECTION.objects.link(ob)
    return ob


def rounded_face(name, width: float, height: float, corner: float, y: float):
    """A rectangle with rounded corners in X and Z, facing -Y at `y`, its texture coordinates
    across it whole."""
    bm = bmesh.new()
    pts = []
    for cx, cz, start in (
        (width / 2 - corner, height / 2 - corner, 0),
        (-width / 2 + corner, height / 2 - corner, 90),
        (-width / 2 + corner, -height / 2 + corner, 180),
        (width / 2 - corner, -height / 2 + corner, 270),
    ):
        for k in range(9):
            a = math.radians(start + 90 * k / 8)
            pts.append((cx + corner * math.cos(a), cz + corner * math.sin(a)))
    face = bm.faces.new([bm.verts.new((x, y, z)) for x, z in reversed(pts)])
    uv = bm.loops.layers.uv.new("st")
    for loop in face.loops:
        loop[uv].uv = (loop.vert.co.x / width + 0.5, loop.vert.co.z / height + 0.5)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    ob = bpy.data.objects.new(name, mesh)
    COLLECTION.objects.link(ob)
    return ob


def retro_panel(spec) -> None:
    """Retroreflective sheeting as it is made: a sheet of microprisms, each a corner cube (three
    mirror faces at right angles meeting behind a triangle of the front), in rows of triangles
    pointing up and down, behind it a backing board; facing spec["yaw"]. Light comes back off it
    the way it came by three mirror bounces, not by any trick of its material."""
    at, (w, h), a, spread = Vector(spec["at"]), spec["size"], spec["cell"], spec.get("spread", 0.03)
    depth = a / math.sqrt(6)  # how far behind its triangle a cube's corner is, faces square
    rng = random.Random(7)
    row = a * math.sqrt(3) / 2
    bm = bmesh.new()
    for j in range(int(h / row)):
        z0 = -h / 2 + j * row
        for i in range(-1, int(w / (a / 2))):
            x0 = -w / 2 + i * a / 2
            up = (i + j) % 2 == 0
            tri = (
                [(x0, z0), (x0 + a, z0), (x0 + a / 2, z0 + row)]
                if up
                else [(x0, z0 + row), (x0 + a / 2, z0), (x0 + a, z0 + row)]
            )
            if min(p[0] for p in tri) < -w / 2 - 1e-9 or max(p[0] for p in tri) > w / 2 + 1e-9:
                continue
            middle = (sum(p[0] for p in tri) / 3, sum(p[1] for p in tri) / 3)
            # each a little off square, as sheeting is made, so what comes back spreads a degree
            # or so and reaches an eye beside the light, not only the light itself
            corner = bm.verts.new((middle[0], depth * (1 + rng.uniform(-spread, spread)), middle[1]))
            front = [bm.verts.new((x, 0.0, z)) for x, z in tri]
            for k in range(3):
                bm.faces.new((front[k], front[(k + 1) % 3], corner))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for f in bm.faces:  # each mirror faces out, towards -Y
        if f.normal.y > 0:
            f.normal_flip()
    mesh = bpy.data.meshes.new("RetroPanel")
    bm.to_mesh(mesh)
    ob = bpy.data.objects.new("RetroPanel", mesh)
    COLLECTION.objects.link(ob)
    back = join(
        "RetroPanelBack", [box("back", (w + 0.03, 0.012, h + 0.03), (0, depth + 0.007, 0), bevel=0.003)]
    )
    for o in (ob, back):
        place(o, at, spec["yaw"])


def hex_shell(name, apothem: float, height: float, hole: float, steps: int = 32):
    """Six upright sides `apothem` from the Z axis, `height` tall, the first facing -Y, each with
    a round window `hole` wide in its middle: each side the ring of faces between its window's
    circle and its edge, as faces (no booleans)."""
    half = apothem / math.sqrt(3)  # half a side's width
    bm = bmesh.new()
    for k in range(6):
        a = math.radians(60 * k)
        out = Vector((math.sin(a), -math.cos(a), 0))
        across = Vector((math.cos(a), math.sin(a), 0))
        middle = out * apothem
        rim, edge = [], []
        for q in range(steps):
            t = 2 * math.pi * q / steps
            d = (math.cos(t), math.sin(t))
            reach = min(
                half / abs(d[0]) if abs(d[0]) > 1e-9 else 1e9,
                height / 2 / abs(d[1]) if abs(d[1]) > 1e-9 else 1e9,
            )
            rim.append(bm.verts.new(middle + across * d[0] * hole + Vector((0, 0, d[1] * hole))))
            edge.append(bm.verts.new(middle + across * d[0] * reach + Vector((0, 0, d[1] * reach))))
        for q in range(steps):
            m = (q + 1) % steps
            face = bm.faces.new((rim[q], rim[m], edge[m], edge[q]))
            face.normal_update()
            if face.normal.dot(out) < 0:
                face.normal_flip()
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    ob = bpy.data.objects.new(name, mesh)
    COLLECTION.objects.link(ob)
    return ob


def survey_prism(spec) -> None:
    """A survey prism on its target plate: a round corner cube in a black ring and yoke, a
    yellow plate behind (its face drawn by `rangegen.charts.prism_plate`), a knurled stem
    below; on a survey pole, the plate facing spec["yaw"]."""
    at = Vector(spec["at"])  # the prism's middle
    w, h = 0.19, 0.15
    mirror, front = corner_cube("SurveyPrismMirror", 0.031)
    front.name = front.data.name = "SurveyPrismFront"
    made = [mirror, front]
    # the corner cube runs 4.5 cm deep: its ring holds it, and all else stands behind it
    made.append(join("SurveyPrismRing", [ring("ring", 0.039, 0.006, -0.006, 0.05)]))
    made.append(join("SurveyPrismYoke", [box("yoke", (0.115, 0.012, 0.105), (0, 0.058, -0.004), bevel=0.01)]))
    made.append(join("SurveyPrismPlate", [box("plate", (w, 0.004, h), (0, 0.068, 0), bevel=0.012)]))
    made.append(rounded_face("SurveyPrismPlateFace", w - 0.002, h - 0.002, 0.011, 0.0655))
    made.append(join("SurveyPrismStem", [tube("stem", (0, 0.058, -0.055), (0, 0.058, -0.15), 0.012, 24)]))
    for ob in made:
        place(ob, at, spec["yaw"])
    survey_pole("SurveyPrism", (at.x, at.y, spec["floor"]), at - Vector((0, 0, 0.15)))


def prism360(spec) -> None:
    """A 360-degree survey prism: six round corner cubes looking out all round from a dark
    housing, a yellow cap flaring out above it and a yellow ring below; on a survey pole."""
    at = Vector(spec["at"])  # the windows' middle
    mirrors, fronts = [], []
    for k in range(6):
        for ob in corner_cube("cube", 0.019):
            ob.location.y -= 0.042  # its front 4.2 cm out from the axis
            bpy.ops.object.select_all(action="DESELECT")
            ob.select_set(True)
            bpy.context.view_layer.objects.active = ob
            bpy.ops.object.transform_apply(location=True)
            ob.rotation_euler.z = math.radians(60 * k)
            (fronts if "Front" in ob.name else mirrors).append(ob)
    made = [join("Prism360Mirror", mirrors), join("Prism360Front", fronts)]
    body = hex_shell("body", 0.043, 0.05, 0.0195)
    made.append(join("Prism360Body", [body]))
    bpy.ops.mesh.primitive_cone_add(
        vertices=6, radius1=0.05, radius2=0.062, depth=0.03, location=(0, 0, 0.04)
    )
    top = bpy.context.object
    bpy.ops.mesh.primitive_cone_add(
        vertices=6, radius1=0.062, radius2=0.054, depth=0.012, location=(0, 0, 0.061)
    )
    lid = bpy.context.object
    bpy.ops.mesh.primitive_cylinder_add(vertices=6, radius=0.05, depth=0.016, location=(0, 0, -0.033))
    foot = bpy.context.object
    for ob in (top, lid, foot):
        mod = ob.modifiers.new("bevel", "BEVEL")
        mod.width, mod.segments, mod.limit_method = 0.004, 3, "ANGLE"
    made.append(join("Prism360Caps", [top, lid, foot]))
    for ob in made:
        place(ob, at, spec.get("yaw", 0.0))
    survey_pole("Prism360", (at.x, at.y, spec["floor"]), at - Vector((0, 0, 0.041)))


def desk(spec) -> None:
    """An office desk facing spec["yaw"] (its front, where one sits, away from it), and on it a
    mug of coffee, a rubber duck and a potted plant."""
    w, d, top = 1.4, 0.7, spec["top"]  # top: its top's height from the floor
    parts = [box("top", (w, d, 0.03), (0, 0, top - 0.015), bevel=0.004)]
    for x in (-w / 2 + 0.04, w / 2 - 0.04):
        for y in (-d / 2 + 0.04, d / 2 - 0.04):
            parts.append(box("leg", (0.04, 0.04, top - 0.03), (x, y, (top - 0.03) / 2)))
    parts.append(box("modesty", (w - 0.1, 0.015, 0.4), (0, d / 2 - 0.06, top - 0.25)))
    made = [join("Desk", parts)]
    mug = [tube("mug", (0.35, -0.1, top), (0.35, -0.1, top + 0.1), 0.04, 32)]
    bpy.ops.mesh.primitive_torus_add(
        major_radius=0.03,
        minor_radius=0.008,
        location=(0.395, -0.1, top + 0.05),
        rotation=(math.radians(90), 0, 0),
    )
    mug.append(bpy.context.object)
    made.append(join("Mug", mug))
    made.append(
        join("Coffee", [tube("coffee", (0.35, -0.1, top + 0.088), (0.35, -0.1, top + 0.092), 0.036, 32)])
    )
    duck = []
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.05, location=(-0.1, -0.15, top + 0.045))
    body = bpy.context.object
    body.scale = (1.3, 1.0, 0.85)
    duck.append(body)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.032, location=(-0.06, -0.15, top + 0.105))
    duck.append(bpy.context.object)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.012, location=(-0.17, -0.15, top + 0.07))
    tail = bpy.context.object
    tail.scale = (1.2, 1.0, 1.4)
    duck.append(tail)
    for ob in duck:
        bpy.context.view_layer.objects.active = ob
        bpy.ops.object.shade_smooth()
    made.append(join("Duck", duck))
    bpy.ops.mesh.primitive_cone_add(
        vertices=16,
        radius1=0.014,
        radius2=0.002,
        depth=0.03,
        location=(-0.017, -0.15, top + 0.1),
        rotation=(0, math.radians(-90), 0),
    )
    made.append(join("DuckBeak", [bpy.context.object]))
    eyes = []
    for dy in (-0.015, 0.015):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.005, location=(-0.035, -0.15 + dy, top + 0.115))
        eyes.append(bpy.context.object)
    made.append(join("DuckEyes", eyes))
    bpy.ops.mesh.primitive_cone_add(
        vertices=24, radius1=0.06, radius2=0.08, depth=0.14, location=(-0.5, 0.15, top + 0.07)
    )
    made.append(join("PlantPot", [bpy.context.object]))
    leaves = []
    rng = random.Random(3)
    for k in range(9):
        bpy.ops.mesh.primitive_ico_sphere_add(
            subdivisions=2,
            radius=0.05,
            location=(
                -0.5 + rng.uniform(-0.05, 0.05),
                0.15 + rng.uniform(-0.05, 0.05),
                top + 0.17 + rng.uniform(0, 0.15),
            ),
        )
        leaf = bpy.context.object
        leaf.scale = (1.0, 0.45, 1.6)
        leaf.rotation_euler = (rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), rng.uniform(0, math.pi))
        leaves.append(leaf)
    made.append(join("PlantLeaves", leaves))
    for ob in made:
        place(ob, spec["at"], spec["yaw"])


def clock(spec) -> None:
    """A wall clock: a dark rim round its face, facing spec["yaw"] (its face a picture laid on)."""
    r = spec["radius"]
    rim = ring("rim", r + 0.015, 0.02, -0.03, 0.0, 64)
    back = tube("back", (0, -0.002, 0), (0, 0.0, 0), r, 64)
    for ob in (join("ClockRim", [rim]), join("ClockBack", [back])):
        place(ob, spec["at"], spec["yaw"])


def door(spec) -> None:
    """A door in a wall facing spec["yaw"], its handle, and over it an exit sign's box (its face
    a picture laid on)."""
    made = [join("Door", [box("door", (0.9, 0.04, 2.05), (0, -0.02, 1.025))])]
    made.append(
        join(
            "DoorFrame",
            [
                box("frame", (1.02, 0.03, 0.06), (0, -0.015, 2.08)),
                box("frame", (0.06, 0.03, 2.1), (-0.48, -0.015, 1.05)),
                box("frame", (0.06, 0.03, 2.1), (0.48, -0.015, 1.05)),
            ],
        )
    )
    made.append(
        join(
            "DoorHandle",
            [
                tube("handle", (0.35, -0.04, 1.0), (0.35, -0.09, 1.0), 0.01, 16),
                tube("grip", (0.35, -0.09, 1.0), (0.25, -0.09, 1.0), 0.01, 16),
            ],
        )
    )
    made.append(join("ExitBox", [box("exit", (0.42, 0.08, 0.17), (0, -0.04, 2.3), bevel=0.005)]))
    for ob in made:
        place(ob, spec["at"], spec["yaw"])


def probe_balls(spec) -> None:
    """A lighting reference pair, as a film crew shoots one: a chrome ball and an 18% grey ball
    side by side on a bar atop a stand."""
    at, r = Vector(spec["at"]), spec["radius"]
    made = []
    for name, dx in (("ChromeBall", -1.4), ("GreyBall", 1.4)):
        bpy.ops.mesh.primitive_uv_sphere_add(
            segments=96, ring_count=48, radius=r, location=at + Vector((dx * r, 0, 0))
        )
        ball = bpy.context.object
        bpy.ops.object.shade_smooth()
        made.append(join(name, [ball]))
    bar = [tube("bar", at + Vector((-1.4 * r, 0, -r)), at + Vector((1.4 * r, 0, -r)), 0.008, 16)]
    for dx in (-1.4, 1.4):
        bar.append(tube("cup", at + Vector((dx * r, 0, -r)), at + Vector((dx * r, 0, -r * 0.8)), 0.012, 16))
    bar.append(tube("pole", Vector((at.x, at.y, spec["floor"])), at + Vector((0, 0, -r)), 0.012, 16))
    bar.append(
        tube(
            "foot", Vector((at.x, at.y, spec["floor"])), Vector((at.x, at.y, spec["floor"] + 0.015)), 0.16, 48
        )
    )
    join("ProbeStand", bar)


def corner_reflector(spec) -> None:
    """A trihedral corner reflector, as radar and lidar crews set out: three square plates at
    right angles, their open corner turned to look back at the sensor (spec["yaw"]) and up a
    little (its axis 35 degrees up, as one sits on the ground)."""
    a = spec["size"]
    n = Vector((1, 1, 1)).normalized()
    want = Vector((math.sin(math.radians(spec["yaw"])), -math.cos(math.radians(spec["yaw"])), 0.0))
    want = (
        want * math.cos(math.radians(spec.get("up", 10.0)))
        + Vector((0, 0, math.sin(math.radians(spec.get("up", 10.0)))))
    ).normalized()
    turn = n.rotation_difference(want).to_matrix()
    bm = bmesh.new()
    for i in range(3):
        e1 = Vector([1.0 if k == (i + 1) % 3 else 0.0 for k in range(3)]) * a
        e2 = Vector([1.0 if k == (i + 2) % 3 else 0.0 for k in range(3)]) * a
        face = bm.faces.new([bm.verts.new(turn @ p) for p in (Vector(), e1, e1 + e2, e2)])
        face.normal_update()
        if face.normal.dot(turn @ Vector([1.0 if k == i else 0.0 for k in range(3)])) < 0:
            face.normal_flip()
    mesh = bpy.data.meshes.new("CornerReflector")
    bm.to_mesh(mesh)
    ob = bpy.data.objects.new("CornerReflector", mesh)
    COLLECTION.objects.link(ob)
    ob.location = Vector(spec["at"])
    mod = ob.modifiers.new("plate", "SOLIDIFY")
    mod.thickness = 0.004


for spec in props.get("probes", []):
    probe_balls(spec)
for spec in props.get("reflectors", []):
    corner_reflector(spec)
for spec in props.get("desks", []):
    desk(spec)
for spec in props.get("clocks", []):
    clock(spec)
for spec in props.get("doors", []):
    door(spec)
for spec in props.get("whiteboards", []):
    whiteboard(spec)
for spec in props.get("octagons", []):
    octagon(spec)
for spec in props.get("spheres", []):
    sphere(spec)
for spec in props.get("vpoles", []):
    vpole(spec)
for spec in props.get("prisms", []):
    survey_prism(spec)
for spec in props.get("retro_panels", []):
    retro_panel(spec)
for spec in props.get("prisms360", []):
    prism360(spec)
job.export(root="/World/Props")
