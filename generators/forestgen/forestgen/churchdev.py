"""Fast look at the chapel alone: plan the site, build the chapel (and the ground) in Blender, render workbench
views of it in seconds, no Isaac Sim.

    uv run python -m forestgen.churchdev [--seed 1] [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from envirogen.run import plain

from . import blender, layout, sitework


def views(ch: sitework.Church) -> dict:
    G = ch.ground

    def at(x, y, z):
        q = ch.world(x, y)
        return [float(q[0]), float(q[1]), float(G + z)]

    return {
        "approach": (at(-30, -9, 2.2), at(-4, 0, 5.5), 24.0),
        "south": (at(-2, -30, 4.0), at(-1, -5, 4.5), 24.0),
        "aerial": (at(-26, -24, 26), at(-1, 4, 2), 22.0),
        "aerial_n": (at(18, 30, 24), at(-2, 6, 2), 22.0),
        "courtyard": (at(-5.2, 7.4, 1.6), at(1.2, 12.5, 2.2), 18.0),
        "walk": (at(-7.6, 5.2, 1.6), at(-7.6, 15.5, 1.5), 18.0),
        "nave": (at(-8.0, 0.0, 1.85), at(8.5, 0.0, 3.0), 18.0),
        "nave_back": (at(7.4, 1.5, 2.3), at(-9.0, -1.0, 1.5), 18.0),
        "aisle": (at(-8.0, -5.7, 1.7), at(6.5, -5.4, 1.8), 18.0),
        "tower": (at(ch.TOWER[0] + 0.2, ch.TOWER[1], 0.6), at(ch.TOWER[0], ch.TOWER[1], 8.5), 14.0),
        "porch": (at(-11.0, -6.0, 1.6), at(-10.6, 0.0, 2.0), 20.0),
        "cloister_corner": (at(-7.4, 14.4, 1.6), at(2.6, 5.2, 3.2), 18.0),
        "cloister_roofs": (at(-2.2, 9.9, 1.2), at(-8.0, 15.0, 4.2), 16.0),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("out/_churchdev"))
    a = ap.parse_args()
    t0 = time.time()
    site = layout.plan(layout.Options(seed=a.seed))
    ch = site.church
    if ch is None:
        raise SystemExit("no chapel planned")
    out = a.out.resolve() / time.strftime("%Y-%m-%d_%H-%M-%S")
    job = out / "job"
    job.mkdir(parents=True)
    x0, y0, x1, y1 = site.extent
    ny, nx = site.heights.shape
    xs, ys = np.linspace(x0, x1, nx), np.linspace(y0, y1, ny)
    rng = np.random.default_rng(a.seed + 700)
    cj = sitework.church_job(ch, rng)
    (job / "job.json").write_text(json.dumps({
        "season": "summer", "seed": a.seed, "only": "chapel", "parts": [], "ruin": None, "chapel": cj,
        "quick": {"dir": str(out), "views": views(ch)}}, default=plain))
    np.savez(job / "job.npz", terrain_x=xs, terrain_y=ys, terrain_z=site.heights.astype(np.float32),
             ground_x=xs, ground_y=ys, ground_z=site.heights)
    print(f"planned ({time.time() - t0:.0f} s)", flush=True)
    done = subprocess.run([str(blender.BLENDER), "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(blender.SCRIPT), "--", str(job),
                           str(out / "unused.usdc")], capture_output=True, text=True)
    for line in done.stdout.splitlines():
        if line.startswith("make_features:"):
            print(line, flush=True)
    if done.returncode != 0:
        print("\n".join((done.stdout + done.stderr).splitlines()[-25:]))
        return 1
    from PIL import Image  # noqa: PLC0415

    ims = sorted(out.glob("*.jpg"))
    if ims:
        w, h = 480, 270
        cols = 3
        sheet = Image.new("RGB", (cols * w, ((len(ims) + cols - 1) // cols) * h))
        for k, f in enumerate(ims):
            sheet.paste(Image.open(f).resize((w, h)), ((k % cols) * w, (k // cols) * h))
        sheet.save(out / "sheet.jpg", quality=88)
        print(out / "sheet.jpg")
    print(f"done ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
