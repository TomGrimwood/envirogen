"""envirogen.assets.labkit and the solids it added to Parts."""

import math

import numpy as np
from pxr import Usd, UsdGeom, UsdShade

from envirogen.assets import labkit
from envirogen.assets.parts import Parts
from envirogen.looks import Looks
from envirogen.usd.mesh import write_mesh


def _signed_area(poly) -> float:
    x, y = np.asarray(poly).T
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _outward(mesh) -> bool:
    """Every face of a closed solid round the origin looks away from its middle."""
    pts, start = mesh.points, 0
    middle = pts.mean(0)
    for n in mesh.counts:
        f = pts[mesh.indices[start : start + n]]
        start += n
        normal = np.cross(f[1] - f[0], f[2] - f[1])
        if normal @ (f.mean(0) - middle) <= 0:
            return False
    return True


def test_a_tslot_profile_is_vention_s_45_mm_square_a_slot_in_each_face_its_end_in_convex_pieces():
    prof = labkit.tslot_profile()
    assert len(prof) == 40 and np.allclose(prof.min(0), -0.0225) and np.allclose(prof.max(0), 0.0225)
    assert 0 < _signed_area(prof) < 0.045**2 * 0.9  # anticlockwise, and well short of the square: the slots
    for piece in labkit.tslot_end():
        assert _signed_area(piece) > 0 and np.all(np.abs(piece) <= 0.0225 + 1e-12)
        edges = np.diff(np.vstack([piece, piece[:1]]), axis=0)
        turns = edges[:, 0] * np.roll(edges[:, 1], -1) - edges[:, 1] * np.roll(edges[:, 0], -1)
        assert np.all(turns >= -1e-12)  # convex: each a sound face


def test_an_extruded_bar_and_a_sphere_face_outwards_and_are_the_size_asked():
    p = Parts()
    labkit.extrusion(p, (0, 0, -0.5), (0, 0, 0.5))
    m = p.mesh()
    assert np.allclose(m.points.min(0), (-0.0225, -0.0225, -0.5)) and np.allclose(
        m.points.max(0), (0.0225, 0.0225, 0.5)
    )
    assert set(p.names) == {labkit.ALUMINIUM}
    q = Parts()
    q.sphere((0, 0, 0), 0.5)
    assert np.allclose(np.linalg.norm(q.mesh().points, axis=1), 0.5) and _outward(q.mesh())
    r = Parts()
    r.extrude((0, 0, -0.5), (0, 0, 0.5), [(-0.1, -0.1), (0.1, -0.1), (0.1, 0.1), (-0.1, 0.1)])
    assert _outward(r.mesh())


def test_a_tslot_frame_stands_on_the_floor_its_size_with_shelves():
    p = Parts()
    labkit.tslot_frame(p, (1.0, 2.0, 0.0), (0.5, 0.4, 0.8), shelves=(0.3,), top=labkit.ALUMINIUM)
    lo, hi = p.mesh().points.min(0), p.mesh().points.max(0)
    assert np.allclose(lo, (0.75, 1.8, 0.0), atol=0.03) and np.allclose(hi[:2], (1.25, 2.2), atol=0.03)
    assert np.isclose(hi[2], 0.818) and labkit.BLACK in p.names


def test_every_group_the_kit_uses_has_a_material_tagged_for_lidar():
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    p = Parts()
    labkit.linear_rail(p, (0, 0, 0.6), (3, 0, 0.6), blocks=3)
    labkit.globe_light(p, (0, 0, 3))
    labkit.ceiling_sign(p, (1, 0, 3), down=True)
    labkit.notice_board(p, (2, 1))
    made = labkit.materials(Looks(stage, "/World/Looks"), p.names)
    assert set(p.names) <= set(made)
    mesh = write_mesh(stage, "/World/Kit", p.mesh(), materials=made)
    for sub in UsdGeom.Subset.GetAllGeomSubsets(mesh):
        material = UsdShade.MaterialBindingAPI(sub.GetPrim()).GetDirectBinding().GetMaterial()
        assert material.GetPrim().GetAttribute("omni:simready:nonvisual:base").Get()


def test_a_ceiling_sign_looking_down_has_its_picture_the_right_way_round_from_below():
    p = Parts()
    labkit.ceiling_sign(p, (0, 0, 3), width=0.4, height=0.2, down=True)
    m = p.mesh()
    face = np.flatnonzero(np.asarray(m.groups) == p.names.index(labkit.SIGN))[0]
    start = int(np.sum(m.counts[:face]))
    q = m.points[m.indices[start : start + 4]]
    assert np.allclose(q[:, 2], q[0, 2]) and q[0, 2] < 3  # flat, under the ceiling
    assert np.cross(q[1] - q[0], q[2] - q[1])[2] < 0  # it looks down
    # from below, looking up with the picture's top towards +y, its left (st u = 0) is at +x
    assert q[0][0] > q[1][0] and q[3][1] > q[0][1]


def test_a_cable_let_fall_off_a_bench_lies_on_it_hangs_down_its_side_and_lies_on_the_floor():
    bench = {"centre": (0, 0, 0.4), "size": (1.0, 0.6, 0.8)}
    start = labkit.drape((0.2, 0.0, 0.81), (0.9, 0.8, 0.0), slack=0.5, seed=1)
    (line,) = labkit.settle([start], colliders=[bench], cache=False)
    assert np.allclose(line[0], start["points"][0]) and np.allclose(line[-1], start["points"][-1])  # held at its ends
    on_top = (np.abs(line[:, 0]) < 0.5) & (np.abs(line[:, 1]) < 0.3)
    assert np.all(line[on_top, 2] > 0.8)  # nothing through the bench
    assert (line[:, 2] < 0.01).sum() > 10  # some of it on the floor
    links = np.linalg.norm(np.diff(line, axis=0), axis=1) / np.linalg.norm(np.diff(start["points"], axis=0), axis=1)
    assert links.max() < 1.5 and np.median(links) < 1.05  # it does not stretch


def test_a_heap_falls_into_a_tangle_on_the_floor_its_cables_on_each_other_not_through():
    cables = labkit.heap((0, 0, 0), size=0.3, strands=3, seed=2)
    lines = labkit.settle(cables, cache=False)
    allpts = np.concatenate(lines)
    assert allpts[:, 2].min() >= 0.0045 - 1e-6 and allpts[:, 2].max() < 0.1  # lying, heaped a little
    a, b = lines[0], lines[1]
    gaps = np.linalg.norm(a[:, None] - b[None], axis=2)
    assert gaps.min() > 0.0045  # they lie on one another, not through


def test_the_clutter_pieces_are_where_they_were_asked():
    p = Parts()
    labkit.monitor(p, (1, 2, 0.9))
    labkit.ladder(p, (3, 0, 0), (3, 0.8, 2.5))
    labkit.curtain(p, (-1, 5), (1, 5), top=3.0, bottom=2.0)
    labkit.pillow_block(p, (0, 3, 0))
    m = p.mesh()
    assert np.isclose(m.points[:, 2].max(), 3.0) and m.points[:, 2].min() >= -1e-9
    assert {labkit.SCREEN, labkit.FABRIC, labkit.ALUMINIUM, "BluePaint"} <= set(p.names)


def test_a_portal_stands_on_its_base_its_crossbar_s_top_its_height_above_it():
    p = Parts()
    labkit.portal(p, (1.0, 2.0), span=0.5, height=0.45, yaw=0.3, base=0.8)
    m = p.mesh()
    assert np.isclose(m.points[:, 2].min(), 0.805) and np.isclose(m.points[:, 2].max(), 0.8 + 0.45)


def test_a_room_s_shell_is_outside_it():
    shell = labkit.room(left=-1, right=1, front=0, back=4, height=3)
    floor, ceiling = shell["Floor"].mesh().points, shell["Ceiling"].mesh().points
    assert np.isclose(floor[:, 2].max(), 0.0) and np.isclose(ceiling[:, 2].min(), 3.0)
    walls = shell["Walls"].mesh().points
    assert np.isclose(walls[:, 0].min(), -1.2) and np.isclose(walls[:, 1].max(), 4.2)


def test_a_sloping_ceiling_s_underside_is_on_its_slope():
    c = labkit.Ceiling(front=(0.0, 2.8), back=(4.0, 3.2))
    assert np.isclose(c.slope, 0.1) and np.isclose(c.at(2.0), 3.0)
    under = labkit.room(left=-1, right=1, front=0, back=4, height=c)["Ceiling"].mesh().points
    above = under[:, 2] - (2.8 + 0.1 * under[:, 1])  # each corner's height over the slope
    assert above.min() > -1e-6 and (np.abs(above) < 1e-6).sum() >= 4  # its underside on it, nothing below
    walls = labkit.room(left=-1, right=1, front=0, back=4, height=c)["Walls"].mesh().points
    assert walls[:, 2].max() >= 3.2


def test_a_hung_strip_sags_to_its_lowest_between_its_ends():
    line = labkit.sag((0, 10, 3.5), (0, 2, 1.0), low=0.8)
    assert np.allclose(line[0], (0, 10, 3.5)) and np.allclose(line[-1], (0, 2, 1.0))
    assert np.isclose(line[:, 2].min(), 0.8, atol=0.01) and 2 < line[np.argmin(line[:, 2]), 1] < 6
    p = Parts()
    labkit.hung_strip(p, (0, 10, 3.5), (0, 2, 1.0), width=0.4, low=0.8, group="Paper")
    pts = p.mesh().points
    assert np.isclose(pts[:, 0].min(), -0.2) and np.isclose(pts[:, 0].max(), 0.2)


def test_a_board_leant_back_has_its_top_over_where_it_leans():
    p = Parts()
    labkit.notice_board(p, (0, 0), width=1.0, height=1.5, yaw=math.radians(90), lean=math.radians(10), feet=False)
    pts = p.mesh().points
    assert np.isclose(pts[:, 2].min(), 0.0, atol=0.03) and pts[:, 2].max() < 1.5  # on the floor, shorter for leaning
    top = pts[pts[:, 2] > 1.4]
    assert top[:, 0].mean() < -0.2  # turned 90 degrees, its top tipped over towards -x
    assert np.isclose(np.ptp(pts[:, 1]), 1.0, atol=0.01)  # its width along y


def test_a_prism_stands_on_its_footprint_its_faces_outward():
    p = Parts()
    p.prism([(0, 0), (2, 0), (2, 3), (0.5, 3)], 0.0, 2.0, group="Wall")
    m = p.mesh()
    pts = m.points
    assert np.isclose(pts[:, 2].min(), 0.0) and np.isclose(pts[:, 2].max(), 2.0)
    starts = np.r_[0, np.cumsum(m.counts)[:-1]]
    centre = pts.mean(axis=0)
    for s_, n in zip(starts, m.counts, strict=True):  # every face's normal points away from the middle
        q = pts[m.indices[s_ : s_ + n]]
        normal = np.cross(q[1] - q[0], q[2] - q[0])
        assert normal @ (q.mean(axis=0) - centre) > 0


def test_clutter_keeps_clear_of_what_stands_there():
    p = Parts()
    keyboard = ((-0.3, -0.1, 0.9), (0.3, 0.1, 0.94))  # across the middle of the bench top
    labkit.clutter(p, (0, 0, 0.9), (1.0, 0.6), count=12, largest=0.12, seed=3, avoid=[keyboard], groups=[("Box", 1)])
    pts = p.mesh().points
    for k in range(0, len(pts), 24):  # each box's 24 corners: none reaches into the keyboard
        q = pts[k : k + 24]
        lo, hi = q.min(axis=0), q.max(axis=0)
        assert hi[0] <= -0.3 or lo[0] >= 0.3 or hi[1] <= -0.1 or lo[1] >= 0.1


def test_a_slot_board_s_slots_are_holes_through_it_each_taller_than_the_last():
    p = Parts()
    labkit.slot_board(p, (0, 0, 1.0), normal=(0, -1, 0), width=0.3, height=0.6, slots=5, smallest=0.01, largest=0.05,
                      group="Board")  # fmt: skip
    m = p.mesh()
    starts = np.r_[0, np.cumsum(m.counts)[:-1]]
    faces = [m.points[m.indices[s : s + n]] for s, n, g in zip(starts, m.counts, m.groups, strict=True)
             if p.names[g] == "Board"]  # fmt: skip
    edge = np.concatenate(faces)
    assert np.isclose(edge[:, 0].min(), -0.15) and np.isclose(edge[:, 2].max(), 1.3)

    def board_at(z: float) -> bool:  # is there board at the middle of its width, at height z?
        return any(f[:, 0].min() <= 0 <= f[:, 0].max() and f[:, 2].min() <= z <= f[:, 2].max() for f in faces)

    runs, run = [], 0  # the gaps down the middle, from the bottom up
    for z in np.linspace(0.705, 1.295, 400):
        if not board_at(z):
            run += 1
        elif run:
            runs.append(run)
            run = 0
    assert len(runs) == 5 and runs == sorted(runs, reverse=True)  # each slot smaller than the one below
