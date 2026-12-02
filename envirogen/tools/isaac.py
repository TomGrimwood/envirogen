"""Isaac Sim from outside it: render previews of a scene's cameras, open a scene in the app.

Both run Isaac Sim as a subprocess (its own Python), so a build never imports Kit."""

from __future__ import annotations

import fcntl
import os
import subprocess
from pathlib import Path

from .. import config

KIT = Path(__file__).resolve().parent / "kit"


def _env(**extra) -> dict:
    return dict(os.environ, PXR_USDC_EMIT_DEPRECATION_WARNINGS="0", **extra)


def preview(usd: str | Path, *, pt: bool = False, samples: int | None = None, only: list[str] | None = None,
            sky: str = "", res: tuple[int, int] | None = None, out: str | Path | None = None,
            extra: list[str] | None = None, wait_for_gpu: bool = True) -> int:  # fmt: skip
    """Render every camera in `usd` (headless Isaac Sim, kit/preview.py) into preview_<when>/ beside
    it, with sheet.jpg. `sky` "default" sublayers an afternoon ClearSky for scenes without their own.
    One preview at a time on this machine (a lock file), so two builds do not fight over the GPU.
    Returns the exit code."""
    args = [str(config.isaac_python()), str(KIT / "preview.py"), str(Path(usd).resolve())]
    if pt:
        args.append("--pt")
    if samples:
        args += ["--samples", str(samples)]
    if only:
        args += ["--only", *only]
    if sky:
        args += ["--sky", sky]
    if res:
        args += ["--res", *map(str, res)]
    if out:
        args += ["--out", str(out)]
    if config.have("simtools") and (app := config.path("simtools") / "simtools/headless/headless.kit").exists():
        args += ["--app", str(app)]
    args += list(extra or [])
    lock_path = Path(os.environ.get("TMPDIR", "/tmp")) / "envirogen-preview.lock"
    with open(lock_path, "w") as lock:
        if wait_for_gpu:
            fcntl.flock(lock, fcntl.LOCK_EX)
        code = subprocess.call(args, env=_env())
    # What went wrong in the renders, said: a failed MDL renders red, a broken one flat.
    from .ab import problems

    made = (
        Path(out)
        if out
        else max(Path(usd).resolve().parent.glob("preview*_*"), default=None, key=lambda p: p.stat().st_mtime)
    )
    for line in problems(made) if made and made.is_dir() else []:
        print("problem:", line, flush=True)
    return code


def open_in_isaac(usd: str | Path, *, sky: str = "", ext_folders: list[str | Path] | None = None) -> subprocess.Popen:
    """Isaac Sim's GUI, in the background, with the stage open (and a dynamic sky added if `sky`:
    "clear" for ClearSky, or a path). Extension folders default to general-exts if present."""
    if sky == "clear":
        sky = str(config.path("skies") / "Dynamic/ClearSky.usd")
    folders = (
        ext_folders
        if ext_folders is not None
        else ([config.path("general_exts")] if config.have("general_exts") else [])
    )
    ext_args = [a for d in folders for a in ("--ext-folder", str(d))]
    return subprocess.Popen(
        [str(config.need("isaac") / "isaac-sim.sh"), *ext_args, "--exec", str(KIT / "open.py")],
        env=_env(ENVIROGEN_USD=str(Path(usd).resolve()), ENVIROGEN_SKY=sky),
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
    )  # fmt: skip
