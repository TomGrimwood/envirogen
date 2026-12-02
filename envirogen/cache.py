"""Files that never change for the same inputs (procedural textures, measured assets), made once and
kept in ``config.path("cache")/files/<key>/``. From trenchgen's `cache_key` / `cached_images`.

    key = cache_key("pipe", kind, dirt, code=[pipe_texture], files=[scan])
    paths = cached(key, {"diff": out / "pipe_diff.png"}, make=lambda: pipe_texture(...))
"""

from __future__ import annotations

import hashlib
import inspect
import json
import shutil
from collections.abc import Callable
from pathlib import Path

from . import config


def cache_key(*parts, code=(), files=()) -> str:
    """A key from what a result is made of (`parts`), the source of the functions that make it
    (`code`: edit one and its results are made again) and the files it reads (size and date)."""
    src = [inspect.getsource(f) for f in code]
    sig = [f"{f}:{f.stat().st_size}:{int(f.stat().st_mtime)}" if f.exists() else f"{f}:-" for f in map(Path, files)]
    return hashlib.sha1(json.dumps([parts, src, sig], default=str).encode()).hexdigest()[:20]


def cached(key: str, files: dict[str, str | Path], make: Callable[[], object]) -> dict[str, Path]:
    """Ensure each of `files` ({name: path it should be at}) exists, copied from the cache for `key`;
    if the cache has not got them, `make()` writes them to those paths and they are kept for next
    time. Returns {name: path}."""
    d = config.path("cache") / "files" / key
    kept = {k: d / f"{k}{Path(p).suffix}" for k, p in files.items()}
    if all(f.exists() for f in kept.values()):
        for k, p in files.items():
            Path(p).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(kept[k], p)
        return {k: Path(p) for k, p in files.items()}
    make()
    tmp = d.with_name(d.name + ".tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    for k, p in files.items():
        shutil.copyfile(p, tmp / kept[k].name)
    shutil.rmtree(d, ignore_errors=True)
    tmp.rename(d)
    return {k: Path(p) for k, p in files.items()}
