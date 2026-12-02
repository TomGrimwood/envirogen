"""Quaternion arrays for PointInstancer orientations.

All arrays here are ``[n, 4]`` in Vt's memory layout, **imaginary first, then real**: ``(x, y, z,
w)``, as ``Vt.QuathArray.FromNumpy`` takes them. Angles are radians.
"""

from __future__ import annotations

import numpy as np
from pxr import Vt

UP = np.array([0.0, 0.0, 1.0])


def yaw(angle: np.ndarray) -> np.ndarray:
    """Turns about +Z by `angle` (radians)."""
    half = np.asarray(angle, float) / 2
    z = np.zeros_like(half)
    return np.stack([z, z, np.sin(half), np.cos(half)], -1)


def tilt_yaw(up: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Turn by `angle` about +Z, then tilt +Z onto `up` ([n, 3], any length) by the shortest arc,
    so the object's up ends up along `up` whatever the turn. (trenchgen's grass and gravel and
    forestgen's `grass.orient` meant to do this; see the note below.)"""
    u = np.asarray(up, float)
    u = u / np.linalg.norm(u, axis=-1, keepdims=True)
    tilt = np.stack([1 + u[..., 2], -u[..., 1], u[..., 0]], -1)  # (w, x, y) of the arc from +Z to u
    n = np.linalg.norm(tilt, axis=-1, keepdims=True)
    # Straight down: any half turn about a horizontal axis.
    tilt = np.where(n > 1e-9, tilt / np.maximum(n, 1e-12), np.array([0.0, 1.0, 0.0]))
    tw, tx, ty = np.moveaxis(tilt, -1, 0)
    c, s = np.cos(np.asarray(angle, float) / 2), np.sin(np.asarray(angle, float) / 2)
    # tilt * yaw: the yaw about the object's own up, then the tilt. trenchgen and forestgen wrote
    # yaw * tilt (x = c*tx - s*ty, y = c*ty + s*tx), which tilts first and then spins the tilt
    # about world Z: things leaned a random way, not down the slope.
    return np.stack([c * tx + s * ty, c * ty - s * tx, s * tw, c * tw], -1)


def on_slope(normals: np.ndarray, angle: np.ndarray, lean: float = 0.35) -> np.ndarray:
    """Turned by `angle`, then tilted `lean` of the way from upright onto the ground's normals:
    plants mostly upright, leaning with the slope (lean 0.35); stones lying on it (lean 1)."""
    up = np.asarray(normals, float) * lean + UP * (1.0 - lean)
    return tilt_yaw(up, angle)


def from_axis_angle(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
    half = np.asarray(angle, float)[..., None] / 2
    return np.concatenate([axis * np.sin(half), np.cos(half)], -1)


def multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The Hamilton product a*b: as rotations, b is applied first, then a."""
    ax, ay, az, aw = np.moveaxis(np.asarray(a, float), -1, 0)
    bx, by, bz, bw = np.moveaxis(np.asarray(b, float), -1, 0)
    return np.stack(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        -1,
    )


def rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Vectors `v` rotated by quaternions `q` (broadcast)."""
    q = np.asarray(q, float)
    xyz, w = q[..., :3], q[..., 3:]
    t = 2 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


def to_vt(q: np.ndarray, half: bool = True):
    """As a Vt array: QuathArray (half precision, what PointInstancer orientations hold) or QuatfArray."""
    q = np.ascontiguousarray(q, np.float16 if half else np.float32)
    return Vt.QuathArray.FromNumpy(q) if half else Vt.QuatfArray.FromNumpy(q)


def to_matrix(q: np.ndarray) -> np.ndarray:
    """3x3 rotation matrices ([..., 3, 3]); columns are the rotated x, y, z axes. E.g. the frame of
    something lying on a slope: ``to_matrix(tilt_yaw(normals, yaw))``."""
    q = np.asarray(q, float)
    return np.stack([rotate(q, np.array(axis, float)) for axis in np.eye(3)], -1)
