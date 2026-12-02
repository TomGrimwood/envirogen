"""Write PNG images with numpy and zlib alone: inside Blender's Python, which has no Pillow, textures can
still be written. Use Pillow where it is available for anything more (JPEG, reading).
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np


def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def save_png(path: str | Path, image: np.ndarray, *, level: int = 6) -> Path:
    """An image ([h, w] grey, [h, w, 3] RGB or [h, w, 4] RGBA; top row first) as an 8-bit PNG. Floats
    are taken as 0..1, other types as 0..255."""
    a = np.asarray(image)
    if a.dtype.kind == "f":
        a = np.clip(a * 255 + 0.5, 0, 255)
    a = np.ascontiguousarray(a.astype(np.uint8))
    if a.ndim == 2:
        a = a[..., None]
    h, w, c = a.shape
    colour = {1: 0, 3: 2, 4: 6}[c]
    raw = np.concatenate([np.zeros((h, 1), np.uint8), a.reshape(h, w * c)], axis=1).tobytes()  # filter 0 per row
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, colour, 0, 0, 0))
    png += _chunk(b"IDAT", zlib.compress(raw, level)) + _chunk(b"IEND", b"")
    Path(path).write_bytes(png)
    return Path(path)
