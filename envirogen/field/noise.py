"""Noise and shaping functions on numpy arrays.

- `perlin3` / `fbm3`: 3D gradient noise over ``[n, 3]`` points (trenchgen's `perlin` / `fbm_np`);
  use z as a seed axis for 2D fields.
- `ValueNoise`: seeded 2D value noise and its fBm (forestgen's `Noise`).
- `smoothstep`, `smin`, `remap`, `box_blur`.
- `cells2`: cellular (Worley) distance to the nearest of jittered points, for clods and stones.

Big inputs to `fbm3` (so `fbm2`) and `cells2` go to the GPU (`field.gpu`, NVIDIA Warp) when there
is one and Warp is installed (`ENVIROGEN_GPU=0` keeps them here); the same values to a rounding.
Otherwise, and for `perlin3`, they are worked in pieces on a pool of threads (numpy lets go of the
GIL in its loops; each value depends on its own point alone, so the result is the same):
`ENVIROGEN_THREADS` threads, by default one per CPU; 1 for none.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from functools import cache

import numpy as np

#: Inputs smaller than this many points are worked in one piece: threads would not pay.
SPLIT_AT = 65_536
#: About how many values each piece works on.
PIECE = 131_072


@cache
def _gpu():
    """field.gpu, or None: no Warp (as in Blender), no CUDA device, or ENVIROGEN_GPU=0."""
    if os.environ.get("ENVIROGEN_GPU", "1") == "0":
        return None
    try:
        from . import gpu
    except Exception:  # ImportError without Warp or a device; a driver's own error otherwise
        return None
    return gpu


@cache
def _pool() -> tuple[ThreadPoolExecutor | None, int]:
    n = int(os.environ.get("ENVIROGEN_THREADS", 0)) or os.cpu_count() or 1
    return (ThreadPoolExecutor(n, thread_name_prefix="noise") if n > 1 else None), n


def _split(fn, *arrays, axis: int = 0) -> np.ndarray:
    """fn(*arrays) worked in pieces along `axis` (the arrays all the same length along it) on the
    pool, the pieces joined back. fn must not itself split (the pool's threads would wait on each other)."""
    pool, k = _pool()
    n = arrays[0].shape[axis]
    if pool is None or arrays[0].size < 2 * SPLIT_AT or n < 2:
        return fn(*arrays)
    # small pieces, many more than threads: each one's temporaries stay in cache
    edges = np.linspace(0, n, min(n, max(k, arrays[0].size // PIECE)) + 1).astype(int)

    def piece(i):
        part = (slice(None),) * axis + (slice(edges[i], edges[i + 1]),)
        return fn(*(a[part] for a in arrays))

    return np.concatenate(list(pool.map(piece, range(len(edges) - 1))), axis=axis)


_GRAD3 = np.array([[1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0], [1, 0, 1], [-1, 0, 1], [1, 0, -1], [-1, 0, -1],
                   [0, 1, 1], [0, -1, 1], [0, 1, -1], [0, -1, -1]], float)  # fmt: skip


@cache
def _tables(seed: int):
    perm = np.tile(np.random.RandomState(seed).permutation(256), 4).astype(np.int32)
    g = tuple(np.ascontiguousarray(_GRAD3[perm % 12, k], np.float32) for k in range(3))
    return perm, g


def perlin3(P: np.ndarray, seed: int = 7) -> np.ndarray:
    """Gradient noise, roughly -1..1, at ``[n, 3]`` points. seed 7 is trenchgen's table."""
    P = np.asarray(P, float)
    return _split(lambda Q: _perlin3(Q, seed), P)


def _perlin3(P: np.ndarray, seed: int) -> np.ndarray:
    perm, (GX, GY, GZ) = _tables(seed)
    Pf = np.floor(P)
    f = (P - Pf).astype(np.float32)
    Pi = Pf.astype(np.int64) & 255
    x, y, z = (np.ascontiguousarray(Pi[:, k]) for k in range(3))
    fx, fy, fz = (np.ascontiguousarray(f[:, k]) for k in range(3))
    u, v, w = (t * t * t * (t * (t * 6 - 15) + 10) for t in (fx, fy, fz))
    a0, a1 = perm[x], perm[x + 1]
    b = {(0, 0): perm[a0 + y], (1, 0): perm[a1 + y], (0, 1): perm[a0 + y + 1], (1, 1): perm[a1 + y + 1]}

    def g(dx, dy, dz):
        k = b[dx, dy] + z + dz
        return GX[k] * (fx - dx) + GY[k] * (fy - dy) + GZ[k] * (fz - dz)

    def lerp(a, b_, t):
        return a + t * (b_ - a)

    x0 = lerp(g(0, 0, 0), g(1, 0, 0), u)
    x1 = lerp(g(0, 1, 0), g(1, 1, 0), u)
    x2 = lerp(g(0, 0, 1), g(1, 0, 1), u)
    x3 = lerp(g(0, 1, 1), g(1, 1, 1), u)
    return lerp(lerp(x0, x1, v), lerp(x2, x3, v), w) * 1.4


#: |fbm3| never exceeds this with the default gain (1.4 x (1 + 1/2 + 1/4 ...)).
FBM_MAX = 2.8


def fbm3(P: np.ndarray, octaves: int = 3, offset: float = 0.0, *, lacunarity: float = 2.03, gain: float = 0.5,
         seed: int = 7) -> np.ndarray:  # fmt: skip
    """Octaves of perlin3, NOT normalised (trenchgen's `fbm_np`: about -1.5..1.5 for 3 octaves).
    `offset` shifts the sample point along a fixed diagonal: a cheap way to get unrelated fields."""
    P = np.asarray(P, float)
    if len(P) >= SPLIT_AT and (gpu := _gpu()) is not None:
        return gpu.fbm3(P, octaves, offset, lacunarity, gain, seed, _tables(seed))
    return _split(lambda Q: _fbm3(Q, octaves, offset, lacunarity, gain, seed), P)


def _fbm3(P, octaves, offset, lacunarity, gain, seed) -> np.ndarray:
    v, amp, f = 0.0, 1.0, 1.0
    off = np.array([offset, -offset, 0.5 * offset])
    for _ in range(octaves):
        v = v + amp * _perlin3(P * f + off, seed)
        amp *= gain
        f *= lacunarity
    return v


def fbm2(x, y, *, scale: float = 1.0, octaves: int = 3, offset: float = 0.0, seed: int = 7) -> np.ndarray:
    """fbm3 over a plane, normalised to about -1..1: features about `scale` metres across."""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    P = np.c_[x.ravel() / scale, y.ravel() / scale, np.full(x.size, 0.37)]
    norm = sum(0.5**k for k in range(octaves))
    return (fbm3(P, octaves, offset, seed=seed) / norm).reshape(x.shape)


class ValueNoise:
    """Smooth value noise in 2D, seeded (forestgen's `layout.Noise`, unchanged)."""

    def __init__(self, seed: int):
        rng = np.random.default_rng(seed)
        self.table = rng.random(1024)
        self.perm = rng.permutation(1024)

    def _hash(self, i: np.ndarray, j: np.ndarray) -> np.ndarray:
        return self.table[self.perm[(self.perm[i & 1023] + j) & 1023]]

    def value(self, x, y) -> np.ndarray:
        """0..1."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        i, j = np.floor(x).astype(int), np.floor(y).astype(int)
        fx, fy = x - i, y - j
        sx, sy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
        a, b = self._hash(i, j), self._hash(i + 1, j)
        c, d = self._hash(i, j + 1), self._hash(i + 1, j + 1)
        return (a + (b - a) * sx) * (1 - sy) + (c + (d - c) * sx) * sy

    def fbm(self, x, y, octaves: int = 4, scale: float = 1.0) -> np.ndarray:
        """About -1..1, features about `scale` across."""
        total, amp, norm = 0.0, 1.0, 0.0
        x, y = np.asarray(x, float) / scale, np.asarray(y, float) / scale
        for k in range(octaves):
            total = total + amp * (self.value(x + 17.3 * k, y - 9.1 * k) * 2 - 1)
            norm += amp
            amp *= 0.5
            x, y = x * 2.03, y * 2.03
        return total / norm


def cells2(x, y, *, scale: float = 1.0, seed: int = 7, jitter: float = 0.9) -> np.ndarray:
    """Distance from each point to the nearest of one jittered point per `scale` m cell, in cells:
    0 at a point, about 0.5 to 0.9 between them. `1 - cells2` is a field of lumps (clods)."""
    x, y = np.broadcast_arrays(np.asarray(x, float) / scale, np.asarray(y, float) / scale)
    shape = x.shape
    if x.size >= SPLIT_AT and (gpu := _gpu()) is not None:
        return gpu.cells2(x.ravel(), y.ravel(), seed, jitter).reshape(shape)
    return _split(lambda a, b: _cells2(a, b, seed, jitter), x.ravel(), y.ravel()).reshape(shape)


def _cells2(x, y, seed, jitter) -> np.ndarray:
    i, j = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    best = np.full(x.shape, np.inf)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            ci, cj = i + di, j + dj
            h = (ci * 374761393 + cj * 668265263 + seed * 2147483647) & 0xFFFFFFFF
            h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
            px = ci + 0.5 + jitter * ((h & 0xFFFF) / 65535.0 - 0.5)
            py = cj + 0.5 + jitter * (((h >> 16) & 0xFFFF) / 65535.0 - 0.5)
            best = np.minimum(best, np.hypot(x - px, y - py))
    return best


def smoothstep(e0: float, e1: float, x) -> np.ndarray:
    """0 below e0, 1 above e1 (or the other way round if e0 > e1), smooth between."""
    t = np.clip((np.asarray(x, float) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def smin(a, b, k: float):
    """Smooth minimum: min(a, b) with the crease rounded over about k."""
    if k <= 0:
        return np.minimum(a, b)
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def smax(a, b, k: float):
    return -smin(-np.asarray(a), -np.asarray(b), k)


def remap(x, a0: float, a1: float, b0: float = 0.0, b1: float = 1.0, clip: bool = True):
    t = (np.asarray(x, float) - a0) / (a1 - a0)
    if clip:
        t = np.clip(t, 0, 1)
    return b0 + t * (b1 - b0)


def box_blur(F: np.ndarray, r: int, passes: int = 3, mode: str = "edge") -> np.ndarray:
    """Separable box blur of a 2D array, `passes` times over: near a Gaussian of sigma ~ r cells.
    mode "wrap" for tiling textures."""
    F = np.asarray(F, float)
    if r <= 0:
        return F
    return _box_blur(F, r, passes, mode, (0, 1))


def _box_blur(F, r, passes, mode, axes) -> np.ndarray:
    for ax in axes:
        for _ in range(passes):
            pad = [(0, 0)] * F.ndim
            pad[ax] = (r + 1, r)
            c = np.cumsum(np.pad(F, pad, mode=mode), axis=ax)
            n = F.shape[ax]
            F = (np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=ax) - np.take(c, np.arange(n), axis=ax)) / (
                2 * r + 1
            )
    return F
