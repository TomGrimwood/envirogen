"""Where things outside a generator's repo are: Omniverse data and its packs, Blender, Isaac Sim, and
sibling repos (simtools, grim.foliage, strider).

Each location has one name. Its value comes from, strongest first:

1. the environment variable ``ENVIROGEN_<NAME>`` (upper case), e.g. ``ENVIROGEN_BLENDER``;
2. ``~/.config/envirogen.toml`` (``[paths]`` table, ``name = "path"``);
3. the default below.

Values may refer to other names in braces (``"{packs}/Vegetation"``), and ``~`` is expanded.

    from envirogen import config
    config.path("vegetation")          # Path, whether or not it exists
    config.need("blender")             # Path, or SystemExit saying how to set it
    config.have("isaac")               # bool
"""

from __future__ import annotations

import os
import re
import tomllib
from functools import cache
from pathlib import Path

DEFAULTS: dict[str, str] = {
    # Omniverse content
    "data": "/opt/omniverse/data",
    "packs": "{data}/packs",
    "vegetation": "{packs}/Vegetation",
    "base_materials": "{packs}/Base_Materials/Materials/Base",
    "vmaterials": "{packs}/vMaterials_2_4_0/Materials/vMaterials_2",
    "simready_props": "{packs}/SimReady_Containers/Assets/simready_content/common_assets/props",
    "warehouse": "{packs}/Warehouse_NVD/Assets/DigitalTwin/Assets/Warehouse",
    "skies": "{data}/skies",
    "scenes": "{data}/scenes",  # where generated scenes go, one folder each
    "characters": "{data}/characters",
    "central": "{data}/assets/SimReadyCentral",  # SimReady Central packages, pinned (assets.central)
    # Applications
    "blender": "~/apps/blender-4.5.15-linux-x64/blender",
    "isaac": "~/isaac-sim-6-2",
    # Sibling repos
    "code": "~/code",
    "simtools": "{code}/simtools",
    "general_exts": "{code}/general-exts/exts",
    "foliage": "{general_exts}/grim.foliage.core",
    "strider": "{code}/strider-v2",
    "strider_library": "{data}/strider",
    "scene_scripts": "{code}/envirogen-scenes/scenes",  # the scenes repo's scripts (bench/bench.py times some)
    # This library's own caches
    "cache": "~/.cache/envirogen",
    "textures": "{cache}/textures",
}

CONFIG_FILE = Path("~/.config/envirogen.toml").expanduser()
_REF = re.compile(r"\{(\w+)\}")


@cache
def _file() -> dict[str, str]:
    if not CONFIG_FILE.exists():
        return {}
    return {k: str(v) for k, v in tomllib.loads(CONFIG_FILE.read_text()).get("paths", {}).items()}


def _raw(name: str) -> str:
    env = os.environ.get(f"ENVIROGEN_{name.upper()}")
    if env:
        return env
    if name in _file():
        return _file()[name]
    if name in DEFAULTS:
        return DEFAULTS[name]
    raise KeyError(f"envirogen.config: no location called {name!r} (known: {', '.join(sorted(DEFAULTS))})")


def path(name: str) -> Path:
    """The location called `name`, with ``{other}`` references and ``~`` expanded."""
    seen = set()
    text = _raw(name)
    while m := _REF.search(text):
        ref = m.group(1)
        if ref in seen:
            raise ValueError(f"envirogen.config: {name!r} refers to itself through {ref!r}")
        seen.add(ref)
        text = text[: m.start()] + _raw(ref) + text[m.end() :]
    return Path(text).expanduser()


def have(name: str) -> bool:
    """Whether the location exists (and, for applications, is not switched off by ``ENVIROGEN_NO_<NAME>``)."""
    if os.environ.get(f"ENVIROGEN_NO_{name.upper()}"):
        return False
    return path(name).exists()


def need(name: str) -> Path:
    """The location, or SystemExit naming the variable and file that set it."""
    p = path(name)
    if not p.exists():
        raise SystemExit(
            f'{name} not found at {p}: set ENVIROGEN_{name.upper()} or `{name} = "..."` under [paths] in {CONFIG_FILE}'
        )
    return p


def isaac_python() -> Path:
    """Isaac Sim's own Python launcher (python.sh), for scripts that run inside Kit."""
    return need("isaac") / "python.sh"
