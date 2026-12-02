"""Built things from simple solids, in numpy: boxes, tubes, cylinders, swept profiles, ribbons and
signs, each face in a named group that becomes a GeomSubset with its own material.

Covers forestgen's `features.Boxes` (bridge, fence, ruin, pegs) and the plain-geometry half of
trenchgen's bmesh `props.Parts` (road plates, barriers, ladders, posts). UVs are in metres divided by
`texel` (metres per texture repeat), so textures keep their scale whatever the size.

    p = Parts(texel=1.0)
    p.box((0, 0, 0.5), (0.1, 0.1, 1.0), group="Timber")
    p.cylinder((1, 0, 0), (1, 0, 1.2), 0.04, group="Steel", sides=10)
    p.ribbon(points, width=0.075, group="Tape")
    write_mesh(stage, "/World/Fence", p.mesh(), materials={"Timber": wood, "Steel": steel})
"""

from __future__ import annotations

import math

import numpy as np

from ..meshdata import MeshData


def rot_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def frame(direction) -> np.ndarray:
    """A 3x3 rotation whose x is `direction` (plan or 3D), y to its left (horizontal), z up-ish."""
    u = np.asarray(direction, float)
    u = np.r_[u, 0.0] if len(u) == 2 else u
    u = u / np.linalg.norm(u)
    side = np.cross([0, 0, 1.0], u)
    if np.linalg.norm(side) < 1e-6:
        side = np.array([0, 1.0, 0])
    side /= np.linalg.norm(side)
    return np.c_[u, side, np.cross(u, side)]


class Parts:
    def __init__(self, texel: float = 1.0):
        self.texel = float(texel)
        self._pts: list[np.ndarray] = []
        self._st: list[np.ndarray] = []
        self._counts: list[np.ndarray] = []
        self._idx: list[np.ndarray] = []
        self._groups: list[np.ndarray] = []
        self.names: list[str] = []
        self.n_points = 0

    def _group(self, name: str) -> int:
        if name not in self.names:
            self.names.append(name)
        return self.names.index(name)

    def prism(self, footprint, bottom: float, top: float, *, group: str = "default") -> None:
        """An upright solid on a convex `footprint` ([k, 2]: x, y, anticlockwise from above) from
        height `bottom` to `top`: a pillar or a wall whose sides need not be square to anything."""
        f = np.asarray(footprint, float)
        k = len(f)
        lo, hi = np.c_[f, np.full(k, bottom)], np.c_[f, np.full(k, top)]
        for j in range(k):  # its sides, each facing out
            a, b = j, (j + 1) % k
            self.quad([lo[a], lo[b], hi[b], hi[a]], group=group)
        st = f / self.texel
        self.add(hi, st, [k], list(range(k)), group)  # its top, facing up
        self.add(lo, st, [k], list(range(k))[::-1], group)  # its underside, facing down

    def add(self, pts, st, counts, idx, group: str = "default") -> None:
        """Faces in local numbering (0-based within this call)."""
        pts = np.asarray(pts, float).reshape(-1, 3)
        counts = np.asarray(counts, np.int32)
        self._pts.append(pts)
        self._st.append(np.asarray(st, float).reshape(-1, 2))
        self._counts.append(counts)
        self._idx.append(np.asarray(idx, np.int32) + self.n_points)
        self._groups.append(np.full(len(counts), self._group(group), np.int32))
        self.n_points += len(pts)

    def add_mesh(self, mesh: MeshData, group: str = "default") -> None:
        st = (
            mesh.st if mesh.st is not None and mesh.interpolation(mesh.st) == "vertex" else np.zeros((mesh.n_points, 2))
        )
        self.add(mesh.points, st, mesh.counts, mesh.indices, group)

    def mesh(self) -> MeshData:
        if not self._pts:
            return MeshData(np.zeros((0, 3)), [], [])
        return MeshData(np.concatenate(self._pts), np.concatenate(self._counts), np.concatenate(self._idx),
                        np.concatenate(self._st), None, np.concatenate(self._groups), list(self.names))  # fmt: skip

    def __bool__(self) -> bool:
        return bool(self._pts)

    # --------------------------------------------------------------------------- solids

    def box(self, centre, size, yaw: float = 0.0, *, rot: np.ndarray | None = None, group: str = "default") -> None:
        """A box of `size` (x, y, z) about `centre`, turned `yaw` radians about Z, or by a 3x3 `rot`.
        Each face its own four points, UVs planar on the face."""
        sx, sy, sz = np.asarray(size, float) / 2
        corners = np.array([[x, y, z] for z in (-sz, sz) for y in (-sy, sy) for x in (-sx, sx)])
        R = rot if rot is not None else rot_z(yaw)
        p = corners @ R.T + np.asarray(centre, float)
        faces = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
        pts, st = [], []
        for f in faces:
            q = p[list(f)]
            l1, l2 = np.linalg.norm(q[1] - q[0]) / self.texel, np.linalg.norm(q[3] - q[0]) / self.texel
            pts.append(q)
            st.append([(0, 0), (l1, 0), (l1, l2), (0, l2)])
        self.add(np.concatenate(pts), np.concatenate(st), [4] * 6, np.arange(24), group)

    def box_between(self, a, b, width: float, height: float, *, group: str = "default") -> None:
        """A beam from a to b (centre line), `width` across and `height` deep."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        L = float(np.linalg.norm(b - a))
        if L < 1e-9:
            return
        self.box((a + b) / 2, (L, width, height), rot=frame(b - a), group=group)

    def cylinder(self, a, b, radius: float | tuple[float, float], *, sides: int = 12, caps: bool = True,
                 group: str = "default") -> None:  # fmt: skip
        """A round bar or post from a to b (radius, or (radius at a, radius at b) for a taper)."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        r0, r1 = (radius, radius) if np.isscalar(radius) else radius
        L = float(np.linalg.norm(b - a))
        if L < 1e-9:
            return
        R = frame(b - a)
        ang = np.linspace(0, 2 * np.pi, sides + 1)
        ring = np.cos(ang)[:, None] * R[:, 1] + np.sin(ang)[:, None] * R[:, 2]
        pts = np.r_[a + r0 * ring, b + r1 * ring]
        circ = 2 * np.pi * max(r0, r1) / self.texel
        st = np.r_[
            np.c_[ang / (2 * np.pi) * circ, np.zeros(sides + 1)],
            np.c_[ang / (2 * np.pi) * circ, np.full(sides + 1, L / self.texel)],
        ]
        n = sides + 1
        idx = np.array([[k, k + 1, n + k + 1, n + k] for k in range(sides)]).ravel()
        self.add(pts, st, [4] * sides, idx, group)
        if caps:
            for c, r, flip in ((a, r0, True), (b, r1, False)):
                rim = c + r * ring[:-1]
                cap_st = (ring[:-1] @ np.c_[R[:, 1], R[:, 2]]) * r / self.texel
                order = np.arange(sides)[::-1] if flip else np.arange(sides)
                self.add(rim, cap_st, [sides], order, group)

    def tube(self, path, radius: float, *, sides: int = 12, group: str = "default") -> None:
        """A round tube along a 3D polyline (pipes, hoses, cables), open ends, frames carried along it."""
        path = np.asarray(path, float)
        if len(path) < 2:
            return
        t = np.gradient(path, axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
        n = np.cross(t[0], [0, 0, 1.0])
        if np.linalg.norm(n) < 1e-6:
            n = np.cross(t[0], [1.0, 0, 0])
        n /= np.linalg.norm(n)
        rings, cum = [], np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        ang = np.linspace(0, 2 * np.pi, sides + 1)
        for k in range(len(path)):
            n = n - t[k] * (n @ t[k])  # parallel transport: keep the frame from twisting
            n /= np.linalg.norm(n)
            b = np.cross(t[k], n)
            rings.append(path[k] + radius * (np.cos(ang)[:, None] * n + np.sin(ang)[:, None] * b))
        m = sides + 1
        pts = np.concatenate(rings)
        circ = 2 * np.pi * radius / self.texel
        st = np.concatenate([np.c_[ang / (2 * np.pi) * circ, np.full(m, s / self.texel)] for s in cum])
        idx = np.array([[r * m + k, r * m + k + 1, (r + 1) * m + k + 1, (r + 1) * m + k]
                        for r in range(len(path) - 1) for k in range(sides)]).ravel()  # fmt: skip
        self.add(pts, st, [4] * (sides * (len(path) - 1)), idx, group)

    def sweep(self, path, profile, *, closed: bool = False, group: str = "default") -> None:
        """A 2D `profile` ([k, 2]: across, up, in metres) swept along a 3D `path` with its up kept
        vertical: kerbs, rails, walls, ditches' linings. `closed` joins the profile's ends."""
        path = np.asarray(path, float)
        prof = np.asarray(profile, float)
        t = np.gradient(path[:, :2], axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
        left = np.c_[-t[:, 1], t[:, 0], np.zeros(len(t))]
        pts = (
            path[:, None, :] + prof[None, :, 0, None] * left[:, None, :] + prof[None, :, 1, None] * [0, 0, 1.0]
        ).reshape(-1, 3)
        k = len(prof)
        cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        pcum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))]
        st = np.stack(np.meshgrid(pcum, cum), -1).reshape(-1, 2) / self.texel
        segs = [(j, j + 1) for j in range(k - 1)] + ([(k - 1, 0)] if closed else [])
        idx = np.array([[r * k + a, (r + 1) * k + a, (r + 1) * k + b, r * k + b]
                        for r in range(len(path) - 1) for a, b in segs]).ravel()  # fmt: skip
        self.add(pts, st, [4] * (len(segs) * (len(path) - 1)), idx, group)

    def ribbon(self, path, width: float, *, up: bool = False, group: str = "default") -> None:
        """A flat strip along a 3D polyline: hanging tape (`up` False: the strip stands vertical) or
        a strip lying flat (`up` True: road markings, boardwalk planks)."""
        path = np.asarray(path, float)
        t = np.gradient(path, axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
        if up:
            side = np.cross([0, 0, 1.0], t)
            side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-12)
        else:
            side = np.tile([0, 0, 1.0], (len(path), 1))
        h = width / 2
        pts = np.concatenate([path - side * h, path + side * h])
        n = len(path)
        cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        st = np.r_[np.c_[cum, np.zeros(n)], np.c_[cum, np.full(n, width)]] / self.texel
        idx = np.array([[k, k + 1, n + k + 1, n + k] for k in range(n - 1)]).ravel()
        self.add(pts, st, [4] * (n - 1), idx, group)

    def quad(self, corners, *, group: str = "default") -> None:
        """One four-sided face (a sign's face, a board), st in metres along its first two edges."""
        q = np.asarray(corners, float)
        l1, l2 = np.linalg.norm(q[1] - q[0]) / self.texel, np.linalg.norm(q[3] - q[0]) / self.texel
        self.add(q, [(0, 0), (l1, 0), (l1, l2), (0, l2)], [4], [0, 1, 2, 3], group)

    def extrude(self, a, b, profile, *, cap=None, group: str = "default", cap_group: str | None = None) -> None:
        """A closed 2D `profile` ([k, 2]: across, up, metres, anticlockwise) run straight from a to
        b, the profile's across and up as `frame`'s y and z (a T-slot bar, a rail, a skirting). The
        ends are capped with `cap` (a convex outline, or a list of convex pieces for a concave
        profile, which does not make a sound face alone; default the profile's bounding square) in
        `cap_group`; `cap=False` leaves them open."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        L = float(np.linalg.norm(b - a))
        if L < 1e-9:
            return
        R = frame(b - a)
        prof = np.asarray(profile, float)
        k = len(prof)
        ring = prof[:, 0, None] * R[:, 1] + prof[:, 1, None] * R[:, 2]
        pts = np.r_[a + ring, b + ring]
        perim = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[prof, prof[:1]], axis=0), axis=1))][:k]
        st = np.r_[np.c_[perim, np.zeros(k)], np.c_[perim, np.full(k, L)]] / self.texel
        idx = np.array([[j, (j + 1) % k, k + (j + 1) % k, k + j] for j in range(k)]).ravel()
        self.add(pts, st, [4] * k, idx, group)
        if cap is False:
            return
        if cap is None:
            (u0, v0), (u1, v1) = prof.min(0), prof.max(0)
            cap = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
        pieces = cap if isinstance(cap, list) and len(cap) and np.ndim(cap[0]) == 2 else [cap]
        for piece in pieces:
            piece = np.asarray(piece, float)
            for c, flip in ((a, True), (b, False)):
                rim = c + piece[:, 0, None] * R[:, 1] + piece[:, 1, None] * R[:, 2]
                order = np.arange(len(piece))[::-1] if flip else np.arange(len(piece))
                self.add(rim, piece / self.texel, [len(piece)], order, cap_group or group)

    def sphere(self, centre, radius: float, *, rings: int = 12, sides: int = 24, group: str = "default") -> None:
        """A ball: `rings` bands from pole to pole, `sides` round; UVs as a globe's (latitude, longitude)."""
        theta = np.linspace(0, np.pi, rings + 1)  # from the top
        phi = np.linspace(0, 2 * np.pi, sides + 1)
        T, P = np.meshgrid(theta, phi, indexing="ij")
        pts = np.asarray(centre, float) + radius * np.stack(
            [np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], -1
        ).reshape(-1, 3)
        st = np.stack([P / (2 * np.pi), 1 - T / np.pi], -1).reshape(-1, 2) * (2 * np.pi * radius / self.texel)
        m = sides + 1
        idx = np.array([[r * m + j, (r + 1) * m + j, (r + 1) * m + j + 1, r * m + j + 1]
                        for r in range(rings) for j in range(sides)]).ravel()  # fmt: skip
        self.add(pts, st, [4] * (rings * sides), idx, group)

    def picture(self, corners, *, group: str = "default") -> None:
        """A four-sided face (bottom left, bottom right, top right, top left, seen from in front)
        with one picture over it whole: st from 0 to 1 (a sign's face, a chart)."""
        self.add(np.asarray(corners, float), [(0, 0), (1, 0), (1, 1), (0, 1)], [4], [0, 1, 2, 3], group)

    def disc(self, centre, radius: float, *, normal=(0, 0, 1), sides: int = 16, group: str = "default") -> None:
        """A flat round face (a survey mark's cap, a target)."""
        R = frame(normal)
        ang = np.linspace(0, 2 * np.pi, sides, endpoint=False)
        rim = np.asarray(centre, float) + radius * (np.cos(ang)[:, None] * R[:, 1] + np.sin(ang)[:, None] * R[:, 2])
        st = (np.c_[np.cos(ang), np.sin(ang)] * radius + radius) / self.texel
        self.add(rim, st, [sides], np.arange(sides), group)
