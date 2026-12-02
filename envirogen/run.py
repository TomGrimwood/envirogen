"""A build's folder and its record: a fresh named folder, a log with stage timings, plan.json.

    run = RunDir.new("out", tag="summer")      # out/<adjective>_<animal>_summer/, refused if not empty
    with run.stage("terrain"):
        ...
    run.log("placed 812 trees")
    run.write_json("plan.json", {...})          # numpy values made plain
    run.finish()                                # timings into build.log and run.json

Both generators named builds out/funky_lizard and refused to write into a folder that had
anything in it; both logged stage times by hand.
"""

from __future__ import annotations

import json
import random
import shutil
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ADJECTIVES = ("amber", "ancient", "brave", "breezy", "bright", "brisk", "calm", "cheeky", "chilly", "clever", "cosy",
              "crafty", "crispy", "curly", "daring", "dapper", "dizzy", "dusty", "eager", "fancy", "feisty", "fluffy",
              "frosty", "funky", "gentle", "giddy", "golden", "grand", "gritty", "grumpy", "happy", "hardy", "hazy",
              "hearty", "jolly", "jumpy", "keen", "knobbly", "lanky", "leafy", "lively", "lofty", "lucky", "lumpy",
              "mellow", "misty", "muddy", "nimble", "plucky", "quirky", "rowdy", "rusty", "salty", "sleepy", "snappy",
              "sneaky", "spicy", "sturdy", "tidy", "witty", "wobbly", "zesty", "zippy")  # fmt: skip
ANIMALS = ("badger", "beetle", "bittern", "crane", "dingo", "dotterel", "falcon", "ferret", "gecko", "heron", "hedgehog",
           "kaka", "kea", "kiwi", "kingfisher", "lizard", "magpie", "marten", "mole", "moth", "newt", "otter", "owl",
           "pukeko", "possum", "quail", "rabbit", "robin", "skink", "stoat", "takahe", "tern", "tomtit", "tui", "weka",
           "weta", "wombat", "wren")  # fmt: skip


def plain(v):
    """numpy and Path values as JSON takes them (json.dumps(default=plain))."""
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, Path):
        return str(v)
    if hasattr(v, "__dataclass_fields__"):
        return {k: getattr(v, k) for k in v.__dataclass_fields__}
    raise TypeError(f"not JSON: {type(v).__name__}")


def new_name(where: Path, tag: str = "") -> str:
    """Two random words (funky_lizard), plus `tag`, that nothing in `where` is called yet."""
    rnd = random.Random()  # unseeded on purpose: the name says nothing about the build's seed
    for _ in range(1000):
        name = f"{rnd.choice(ADJECTIVES)}_{rnd.choice(ANIMALS)}" + (f"_{tag}" if tag else "")
        if not (where / name).exists():
            return name
    return f"build_{time.strftime('%Y%m%d_%H%M%S')}"


class RunDir:
    def __init__(self, path: Path, *, quiet: bool = False, prefix: str = ""):
        self.path = Path(path)
        self.quiet = quiet
        self.prefix = prefix or self.path.parent.parent.name or "build"
        self.t0 = time.time()
        self.stages: list[tuple[str, float]] = []
        self.path.mkdir(parents=True, exist_ok=True)
        self._log = open(self.path / "build.log", "a")

    @staticmethod
    @contextmanager
    def replacing(path: str | Path):
        """Remake the folder `path` in place: what is there moved aside (`.<name>.previous`) for the
        block, then deleted; put back if the block fails. For a builder that makes its own folder."""
        path = Path(path)
        previous = path.parent / f".{path.name}.previous"
        if previous.exists():
            shutil.rmtree(previous)
        if path.exists():
            path.rename(previous)
        try:
            yield path
        except BaseException:
            shutil.rmtree(path, ignore_errors=True)
            if previous.exists():
                previous.rename(path)
            raise
        if previous.exists():
            shutil.rmtree(previous)

    @classmethod
    def replace(cls, out_root: str | Path, name: str, *, prefix: str = "") -> RunDir:
        """The build folder `out_root`/`name`, made afresh: whatever was there is moved aside
        (`.<name>.previous`) and deleted once `finish` is called, or put back by `abandon` if the
        build fails. A scene keeps its folder (and every link to it) however often it is remade."""
        root = Path(out_root)
        root.mkdir(parents=True, exist_ok=True)
        path, previous = root / name, root / f".{name}.previous"
        if previous.exists():
            shutil.rmtree(previous)
        if path.exists():
            path.rename(previous)
        run = cls(path, prefix=prefix)
        run.previous = previous if previous.exists() else None
        return run

    def abandon(self) -> None:
        """A failed build: its folder removed, the one it was replacing put back."""
        self._log.close()
        shutil.rmtree(self.path, ignore_errors=True)
        if getattr(self, "previous", None) is not None and self.previous.exists():
            self.previous.rename(self.path)

    @classmethod
    def new(cls, out_root: str | Path = "out", name: str | None = None, *, tag: str = "", allow_existing: bool = False,
            prefix: str = "") -> RunDir:  # fmt: skip
        """A build folder under `out_root`: `name`, or two random words. Refuses a folder with
        anything in it unless `allow_existing`."""
        root = Path(out_root)
        root.mkdir(parents=True, exist_ok=True)
        path = root / (name or new_name(root, tag))
        if path.exists() and any(path.iterdir()) and not allow_existing:
            raise SystemExit(f"{path} is not empty: pick another name or remove it")
        return cls(path, prefix=prefix)

    def __truediv__(self, other) -> Path:
        return self.path / other

    def log(self, msg: str) -> None:
        line = f"[{time.time() - self.t0:7.1f}s] {msg}"
        self._log.write(line + "\n")
        self._log.flush()
        if not self.quiet:
            print(f"{self.prefix}: {msg}", file=sys.stderr, flush=True)

    @contextmanager
    def stage(self, name: str):
        """Time a part of the build: logged, and kept for run.json."""
        t = time.time()
        try:
            yield
        finally:
            dt = time.time() - t
            self.stages.append((name, dt))
            self.log(f"{name}: {dt:.2f} s")

    def write_json(self, name: str, data) -> Path:
        f = self.path / name
        f.write_text(json.dumps(data, default=plain, indent=1))
        return f

    def finish(self, **info) -> dict:
        """Write run.json (stages, total, anything given) and close the log."""
        total = time.time() - self.t0
        record = {"total_s": round(total, 2), "stages_s": {k: round(v, 3) for k, v in self.stages}, **info}
        self.write_json("run.json", record)
        self.log(f"done in {total:.1f} s")
        self._log.close()
        if getattr(self, "previous", None) is not None and self.previous.exists():
            shutil.rmtree(self.previous)
        return record
