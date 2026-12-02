"""A quick look at one of the forest's built features alone: plan the site, build that feature and the
ground in Blender, render workbench views of it (seconds, not minutes; no Isaac Sim), and a sheet.

    uv run python -m forestgen.dev adit [--seed 1] [--out DIR]
    uv run python -m forestgen.dev chapel
    uv run python -m forestgen.dev shed

For iterating on what Blender makes of it (blend/adit.py, blend/shed.py, blend/chapel.py). The views are geometry in
flat studio light, coloured by part: they show shapes, not materials.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from envirogen.run import plain

from . import blender, churchdev, layout, sitework


def cave_views(a: sitework.Adit) -> dict:
    if not a.cavern:
        return {}
    cx, cy, hd, fl = a.cavern
    u, v = a.cave_axes()
    c = np.array([cx, cy])

    def at(du, dv, z):
        q = c + u * du + v * dv
        return [float(q[0]), float(q[1]), float(fl + z)]

    R = sitework.CAVE_RX
    return {"cavern_in": (at(-R - 2.0, 0.3, 1.6), at(R * 0.6, -0.5, 2.0), 14.0),
            "cavern_back": (at(R - 0.8, 0.8, 1.6), at(-R - 2.0, -0.3, 1.6), 14.0)}


def adit_views(a: sitework.Adit, height) -> dict:
    u, v = a.axes()
    z0 = a.floor
    s = a.along()
    fl = a.floor_at()

    tang = np.gradient(a.centre, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)

    def on(at_s: float, up: float, t: float = 0.0):
        """A point in the tunnel: `at_s` m in, `t` m to the left of its middle, `up` m over its floor."""
        k = int(np.argmin(np.abs(s - at_s)))
        q = a.centre[k] + np.array([-tang[k, 1], tang[k, 0]]) * t
        return [float(q[0]), float(q[1]), float(fl[k] + up)]

    def out(d: float, side: float, up: float):
        q = a.portal - u * d + v * side
        return [float(q[0]), float(q[1]), float(height(*q) + up)]

    sh = a.shaft()
    hill = a.centre[len(a.centre) // 2]
    return {
        "cutting": (out(11.0, 1.2, 1.7), [float(a.portal[0]), float(a.portal[1]), z0 + 1.5], 22.0),
        "mouth": (out(3.0, -0.4, 1.6), on(5.0, 1.2), 18.0),
        "inside_out": (on(7.0, 1.6), [float(a.portal[0]), float(a.portal[1]), z0 + 1.3], 18.0),
        "bend": (on(9.0, 1.6, -0.3), on(18.0, 1.2), 16.0),
        "shaft_up": (on(s[a.shaft_at] - 1.6, 1.3), [float(sh[0]), float(sh[1]), float(height(*sh))], 14.0),
        "face": (on(s[-1] - 5.0, 1.6), on(s[-1], 1.0), 18.0),
        "roof_spad": (on(4.6, 1.5, 0.4), on(3.0, sitework.ADIT_H, 0.0), 24.0),
        "spoil": (out(20.0, -6.0, 2.5), out(8.0, 0.0, 0.5), 20.0),
        "aerial": (out(22.0, -14.0, 18.0), [float(hill[0]), float(hill[1]), float(height(*hill))], 22.0),
        **cave_views(a),
        "lights": (on(1.0, 1.65, -0.3), on(12.0, 1.8, 0.2), 20.0),
        "gate_sign": (out(12.0, -3.5, 1.7), out(4.0, 1.5, 1.0), 20.0),
        "quartz_box": (on(s[-1] - 6.0, 1.5, 0.2), on(s[-1] - 1.5, 0.8, -0.3), 18.0),
        "tools": (on(2.6, 1.4, -0.5), on(4.0, 0.6, 0.8), 20.0),
        "shaft_under": (on(s[a.shaft_at] + 0.05, 1.0, 0.05), on(s[a.shaft_at], 30.0), 12.0),
        "shaft_down": ([float(sh[0] + 2.5), float(sh[1] + 2.5), float(height(*sh) + 4.0)],
                       [float(sh[0]), float(sh[1]), float(height(*sh) - 2.0)], 20.0),
    }


def shed_views(sh: sitework.Shed) -> dict:
    L, D, g = sitework.SHED_L, sitework.SHED_D, sh.ground

    def at(a, c, z):
        q = sh.to_world(a, c)
        return [float(q[0]), float(q[1]), float(g + z)]

    return {
        "corner": (at(-L / 2 - 14, -D / 2 - 12, 1.7), at(0, 0, 3.5), 22.0),
        "side": (at(0, -D / 2 - 22, 2.0), at(0, 0, 4.0), 20.0),
        "under": (at(L / 2 - 2, D / 2 - 1, 1.7), at(-6, -3, 3.0), 16.0),
        "up": (at(4, 6, 1.5), at(4, 2, 9.5), 14.0),
        "clad_end": (at(sh.clad_end * (L / 2 + 12), -4, 2.0), at(sh.clad_end * L / 2, -4, 2.0), 20.0),
        "aerial": (at(-L / 2 - 20, -D / 2 - 25, 26), at(0, 0, 3.0), 22.0),
        "pile_face": (at(3, D / 2 + 3, 1.6), at(3, -1, 2.0), 20.0),
        "eaves": (at(-L / 2 - 3, D / 2 + 3, 5.0), at(-L / 2 + 6, D / 2, 5.0), 24.0),
        "eaves_far": (at(L / 2 + 3, D / 2 + 3, 4.0), at(L / 2 - 6, D / 2, 4.5), 24.0),
    }


def hut_views(h: sitework.Hut) -> dict:
    g, W, D = h.ground, sitework.HUT_W, sitework.HUT_D

    def at(a, o, z):
        q = h.to_world(a, o)
        return [float(q[0]), float(q[1]), float(g + z)]

    return {
        "front": (at(-h.side * 2.5, D / 2 + 8.0, 1.6), at(0, 0, 1.6), 24.0),
        "close": (at(h.side * 1.2, D / 2 + 3.0, 1.5), at(h.side * 1.1, D / 2, 1.5), 20.0),
        "woodpile": (at(h.side * (W / 2 + 4.0), D / 2 + 2.5, 1.4), at(h.side * W / 2, 0, 0.8), 22.0),
        "back": (at(h.side * 3.0, -D / 2 - 6.0, 2.0), at(0, 0, 1.8), 22.0),
        "end_window": (at(-h.side * (W / 2 + 3.0), 0.5, 1.5), at(-h.side * W / 2, 0, 1.4), 22.0),
        "aerial": (at(-6, D / 2 + 9, 8), at(0, 0, 1.0), 22.0),
        "roof": (at(-W / 2 - 2.5, D / 2 + 2.0, 4.2), at(0.5, 0, 3.2), 24.0),
        "gable": (at(-W / 2 - 4.0, 0.0, 3.0), at(0, 0, 3.0), 30.0),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("feature", choices=("adit", "chapel", "shed", "hut"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("out/_dev"))
    a = ap.parse_args()
    if a.feature == "chapel":
        import sys

        sys.argv = [sys.argv[0], "--seed", str(a.seed), "--out", str(a.out / "chapel")]
        return churchdev.main()
    t0 = time.time()
    site = layout.plan(layout.Options(seed=a.seed))
    out = a.out.resolve() / a.feature / time.strftime("%Y-%m-%d_%H-%M-%S")
    job = out / "job"
    job.mkdir(parents=True)
    x0, y0, x1, y1 = site.extent
    ny, nx = site.heights.shape
    xs, ys = np.linspace(x0, x1, nx), np.linspace(y0, y1, ny)
    what = {"season": "summer", "seed": a.seed, "only": a.feature, "parts": [], "ruin": None}
    extra = {}
    if a.feature == "adit":
        what["adit"] = sitework.adit_job(site.adit, site.height)
        what["quick"] = {"dir": str(out), "views": adit_views(site.adit, site.height)}
    elif a.feature == "hut":
        what["hut"] = sitework.hut_job(site.hut)
        what["quick"] = {"dir": str(out), "views": hut_views(site.hut)}
    else:
        what["shed"] = sitework.shed_job(site.shed, a.season == "winter") if hasattr(a, "season") else sitework.shed_job(site.shed)
        what["quick"] = {"dir": str(out), "views": shed_views(site.shed)}
        sh = site.shed
        extra.update(shed_z=np.where(sh.dirt_mask, sh.dirt_z, np.nan).astype(np.float32), shed_stones=sh.dirt_stones)
    (job / "job.json").write_text(json.dumps(what, default=plain))
    np.savez(job / "job.npz", terrain_x=xs, terrain_y=ys, terrain_z=site.heights.astype(np.float32),
             ground_x=xs, ground_y=ys, ground_z=site.heights, **extra)
    print(f"planned ({time.time() - t0:.0f} s)", flush=True)
    done = subprocess.run([str(blender.BLENDER), "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(blender.SCRIPT), "--", str(job),
                           str(out / "unused.usdc")], capture_output=True, text=True)
    for line in done.stdout.splitlines():
        if line.startswith("make_features:"):
            print(line, flush=True)
    if done.returncode != 0:
        print("\n".join((done.stdout + done.stderr).splitlines()[-25:]))
        return 1
    if (job / "measured.json").exists():
        print("measured:", (job / "measured.json").read_text()[:400])
    from PIL import Image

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
