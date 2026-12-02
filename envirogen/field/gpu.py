"""`noise.fbm3` and `noise.cells2` on the GPU, with NVIDIA Warp: the same tables and the same
arithmetic step for step (float32 where numpy's version is float32, float64 where it is), so the
same values to a rounding. `noise` uses these for big inputs when Warp and a CUDA device are there
(not in Blender's Python, which has no Warp: there it stays numpy). Importing this module without
either raises ImportError."""

from __future__ import annotations

import numpy as np
import warp as wp

wp.config.log_level = wp.LOG_WARNING  # no greeting, no line per kernel loaded
wp.init()
if not wp.is_cuda_available():
    raise ImportError("no CUDA device for Warp")
DEVICE = "cuda:0"

I32 = wp.array(dtype=wp.int32)
F32 = wp.array(dtype=wp.float32)
F64 = wp.array(dtype=wp.float64)


@wp.func
def _fade(t: wp.float32) -> wp.float32:
    return t * t * t * (t * (t * wp.float32(6.0) - wp.float32(15.0)) + wp.float32(10.0))


@wp.func
def _lerp(a: wp.float32, b: wp.float32, t: wp.float32) -> wp.float32:
    return a + t * (b - a)


@wp.func
def _g(gx: F32, gy: F32, gz: F32, k: int, x: wp.float32, y: wp.float32, z: wp.float32) -> wp.float32:
    return gx[k] * x + gy[k] * y + gz[k] * z


@wp.func
def _perlin(perm: I32, gx: F32, gy: F32, gz: F32, px: wp.float64, py: wp.float64, pz: wp.float64) -> wp.float32:
    """noise.perlin3 at one point."""
    flx, fly, flz = wp.floor(px), wp.floor(py), wp.floor(pz)
    fx, fy, fz = wp.float32(px - flx), wp.float32(py - fly), wp.float32(pz - flz)
    x = int(wp.int64(flx) & wp.int64(255))
    y = int(wp.int64(fly) & wp.int64(255))
    z = int(wp.int64(flz) & wp.int64(255))
    u, v, w = _fade(fx), _fade(fy), _fade(fz)
    a0, a1 = perm[x], perm[x + 1]
    b00, b10, b01, b11 = perm[a0 + y], perm[a1 + y], perm[a0 + y + 1], perm[a1 + y + 1]
    one = wp.float32(1.0)
    x0 = _lerp(_g(gx, gy, gz, b00 + z, fx, fy, fz), _g(gx, gy, gz, b10 + z, fx - one, fy, fz), u)
    x1 = _lerp(_g(gx, gy, gz, b01 + z, fx, fy - one, fz), _g(gx, gy, gz, b11 + z, fx - one, fy - one, fz), u)
    x2 = _lerp(_g(gx, gy, gz, b00 + z + 1, fx, fy, fz - one), _g(gx, gy, gz, b10 + z + 1, fx - one, fy, fz - one), u)
    x3 = _lerp(_g(gx, gy, gz, b01 + z + 1, fx, fy - one, fz - one),
               _g(gx, gy, gz, b11 + z + 1, fx - one, fy - one, fz - one), u)  # fmt: skip
    return _lerp(_lerp(x0, x1, v), _lerp(x2, x3, v), w) * wp.float32(1.4)


@wp.kernel
def _fbm_kernel(P: wp.array2d(dtype=wp.float64), octaves: int, ox: wp.float64, oy: wp.float64, oz: wp.float64,
                lacunarity: wp.float64, gain: wp.float32, perm: I32, gx: F32, gy: F32, gz: F32, out: F32):  # fmt: skip
    i = wp.tid()
    v = wp.float32(0.0)
    amp = wp.float32(1.0)
    f = wp.float64(1.0)
    for _ in range(octaves):
        v = v + amp * _perlin(perm, gx, gy, gz, P[i, 0] * f + ox, P[i, 1] * f + oy, P[i, 2] * f + oz)
        amp = amp * gain
        f = f * lacunarity
    out[i] = v


@wp.kernel
def _cells_kernel(x: F64, y: F64, seed: wp.int64, jitter: wp.float64, out: F64):
    t = wp.tid()
    X, Y = x[t], y[t]
    i, j = wp.int64(wp.floor(X)), wp.int64(wp.floor(Y))
    mask, low = wp.int64(0xFFFFFFFF), wp.int64(0xFFFF)
    half, top = wp.float64(0.5), wp.float64(65535.0)
    best = wp.float64(1.0e300)
    for di in range(-1, 2):
        for dj in range(-1, 2):
            ci, cj = i + wp.int64(di), j + wp.int64(dj)
            h = (ci * wp.int64(374761393) + cj * wp.int64(668265263) + seed * wp.int64(2147483647)) & mask
            h = ((h ^ (h >> wp.int64(13))) * wp.int64(1274126177)) & mask
            px = wp.float64(ci) + half + jitter * (wp.float64(h & low) / top - half)
            py = wp.float64(cj) + half + jitter * (wp.float64((h >> wp.int64(16)) & low) / top - half)
            best = wp.min(best, wp.sqrt((X - px) * (X - px) + (Y - py) * (Y - py)))
    out[t] = best


_tables_on: dict[int, tuple] = {}


def _on_device(seed: int, tables) -> tuple:
    if seed not in _tables_on:
        perm, (GX, GY, GZ) = tables
        _tables_on[seed] = tuple(
            wp.array(np.ascontiguousarray(a), device=DEVICE) for a in (perm.astype(np.int32), GX, GY, GZ)
        )
    return _tables_on[seed]


def fbm3(P: np.ndarray, octaves: int, offset: float, lacunarity: float, gain: float, seed: int, tables) -> np.ndarray:
    """noise.fbm3 over [n, 3] float64 points `P`, with that seed's `tables` (noise._tables)."""
    n = len(P)
    perm, gx, gy, gz = _on_device(seed, tables)
    Pd = wp.array(np.ascontiguousarray(P, np.float64), dtype=wp.float64, device=DEVICE)
    out = wp.empty(n, dtype=wp.float32, device=DEVICE)
    wp.launch(_fbm_kernel, dim=n, device=DEVICE,
              inputs=[Pd, int(octaves), float(offset), float(-offset), float(0.5 * offset), float(lacunarity),
                      float(gain), perm, gx, gy, gz, out])  # fmt: skip
    return out.numpy()


def cells2(x: np.ndarray, y: np.ndarray, seed: int, jitter: float) -> np.ndarray:
    """noise.cells2 at flat float64 points (already divided by the scale)."""
    xd = wp.array(np.ascontiguousarray(x, np.float64), dtype=wp.float64, device=DEVICE)
    yd = wp.array(np.ascontiguousarray(y, np.float64), dtype=wp.float64, device=DEVICE)
    out = wp.empty(len(x), dtype=wp.float64, device=DEVICE)
    wp.launch(_cells_kernel, dim=len(x), device=DEVICE, inputs=[xd, yd, int(seed), float(jitter), out])
    return out.numpy()
