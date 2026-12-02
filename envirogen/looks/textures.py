"""Texture sets (CC0 scans) kept once on disk and linked into each build.

Before, trenchgen and forestgen each kept a 233 MB ``textures/`` folder, and forestgen copied about
22 sets into every build. Now:

- `fetch("brown_mud_02")` downloads a Poly Haven set once into the shared store
  (``config.path("textures")``, by default ``~/.cache/envirogen/textures/<id>/<id>_<map>.jpg``);
- `use("brown_mud_02", out_dir)` hard-links it into ``<out_dir>/textures/<id>/`` (copying only
  across file systems) and returns a `TextureSet` whose `asset(map)` is the relative path a
  material in a layer in `out_dir` writes. A build folder stays self-contained, and costs almost no space.

Map names follow Poly Haven's short names: diff, nor_gl, rough, disp, ao, arm.
"""

from __future__ import annotations

import json
import os
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import config

#: Poly Haven's map keys -> our short names.
POLYHAVEN_MAPS = {"Diffuse": "diff", "nor_gl": "nor_gl", "Rough": "rough", "Displacement": "disp", "AO": "ao"}
USER_AGENT = "envirogen"


def store() -> Path:
    return config.path("textures")


@dataclass(frozen=True)
class TextureSet:
    name: str
    folder: Path  # where the files are
    base: Path | None = None  # the folder material asset paths are relative to (a build's folder)

    def file(self, map_name: str) -> Path:
        for ext in ("jpg", "png", "exr"):
            f = self.folder / f"{self.name}_{map_name}.{ext}"
            if f.exists():
                return f
        return self.folder / f"{self.name}_{map_name}.jpg"

    def has(self, map_name: str) -> bool:
        return self.file(map_name).exists()

    def maps(self) -> list[str]:
        return sorted(f.stem[len(self.name) + 1 :] for f in self.folder.glob(f"{self.name}_*.*"))

    def asset(self, map_name: str) -> str:
        """Path for a material's asset input: ``./textures/<id>/<id>_<map>.jpg`` relative to the
        build folder, or absolute if the set is not linked into one."""
        f = self.file(map_name)
        if self.base is None:
            return str(f)
        return "./" + os.path.relpath(f, self.base).replace(os.sep, "/")


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def fetch(name: str, *, res: str = "2k", maps: dict[str, str] | None = None, force: bool = False) -> TextureSet:
    """A Poly Haven texture set in the shared store, downloaded the first time (2K jpg: colour,
    OpenGL normal, roughness, displacement, AO where the set has them)."""
    folder = store() / name
    maps = maps or POLYHAVEN_MAPS
    have = TextureSet(name, folder)
    if not force and have.has("diff"):
        return have
    files = json.loads(_get(f"https://api.polyhaven.com/files/{name}"))
    folder.mkdir(parents=True, exist_ok=True)
    got = 0
    for key, short in maps.items():
        if key in files and res in files[key]:
            entry = files[key][res].get("jpg") or files[key][res].get("png")
            tmp = folder / f".{name}_{short}.part"
            tmp.write_bytes(_get(entry["url"]))
            tmp.rename(folder / f"{name}_{short}{Path(entry['url']).suffix}")
            got += 1
    if not got:
        raise SystemExit(f"Poly Haven has no {res} maps for {name!r}")
    return have


def adopt(folder: Path) -> list[str]:
    """Put texture sets already on disk (a ``textures/`` folder of ``<id>/<id>_<map>.*``, as
    trenchgen and forestgen keep) into the shared store by hard link. Returns the ids adopted."""
    done = []
    for sub in sorted(Path(folder).iterdir()):
        if not sub.is_dir():
            continue
        dst = store() / sub.name
        dst.mkdir(parents=True, exist_ok=True)
        for f in sub.iterdir():
            if f.is_file() and not (dst / f.name).exists():
                _link(f, dst / f.name)
        done.append(sub.name)
    return done


def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def link_file(src: str | Path, out_dir: str | Path, sub: str = "assets") -> str:
    """A file (an MDL, an image) hard-linked into ``<out_dir>/<sub>/``; returns its path relative to
    out_dir ("./assets/Ground.mdl")."""
    src = Path(src)
    dst = Path(out_dir) / sub / src.name
    if not dst.exists() or dst.stat().st_ino != src.stat().st_ino:
        dst.unlink(missing_ok=True)
        _link(src, dst)
    return f"./{sub}/{src.name}"


def use(name: str, out_dir: str | Path, *, download: bool = True) -> TextureSet:
    """The set linked into ``<out_dir>/textures/<name>/`` (fetched first if missing and `download`)."""
    src = store() / name
    if not TextureSet(name, src).has("diff"):
        from .procedural import GENERATED

        if name in GENERATED:  # made here, not fetched (moss)
            GENERATED[name](src)
            return use(name, out_dir, download=False)
        if not download:
            raise SystemExit(f"no texture set {name!r} in {store()}: run `envirogen textures fetch {name}`")
        fetch(name)
    dst = Path(out_dir) / "textures" / name
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file() and not f.name.startswith(".") and not (dst / f.name).exists():
            _link(f, dst / f.name)
    return TextureSet(name, dst, Path(out_dir))


def import_nvidia_base(name: str, out_name: str, category: str = "Natural") -> TextureSet:
    """A set from NVIDIA's Base Materials pack (BaseColor, Normal, ORM, H) converted into the store's
    layout: colour and normal as they are, roughness from ORM's green, height normalised. From
    trenchgen's import_textures.py."""
    from PIL import Image

    src = config.need("base_materials") / category / name
    dst = store() / out_name
    dst.mkdir(parents=True, exist_ok=True)
    Image.open(src / f"{name}_BaseColor.png").convert("RGB").save(dst / f"{out_name}_diff.jpg", quality=93)
    nrm = next(src / f for f in (f"{name}_Normal.png", f"{name}_N.png") if (src / f).exists())
    Image.open(nrm).convert("RGB").save(dst / f"{out_name}_nor_gl.jpg", quality=95)
    orm = np.asarray(Image.open(src / f"{name}_ORM.png").convert("RGB"))
    Image.fromarray(orm[..., 1]).save(dst / f"{out_name}_rough.jpg", quality=93)
    h = src / f"{name}_H.png"
    if h.exists():
        a = np.asarray(Image.open(h)).astype(np.float32)
        a = a if a.ndim == 2 else a[..., 0]
        a = (a - a.min()) / max(a.max() - a.min(), 1e-6) * 255
        Image.fromarray(a.astype(np.uint8)).save(dst / f"{out_name}_disp.jpg", quality=95)
    return TextureSet(out_name, dst)
