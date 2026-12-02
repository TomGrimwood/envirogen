"""Speed benchmark for scene builds, and a check that a faster build makes the same scene.

    uv run python bench/bench.py ref [--quick]            # reference runs from this tree (tag ref / ref-quick)
    uv run python bench/bench.py run [--quick] [--tag T]  # a run of this tree
    uv run python bench/bench.py compare T [--against R]  # T against R (default ref / ref-quick): same scene? faster?
    uv run python bench/bench.py show T                   # one run's times

Each scene script (`SCENES`, in the envirogen-scenes repo: config `scene_scripts`) runs whole, with its own default seed, in a fresh process. Every
method on `Site` and the noise kernels in `field/noise.py` are timed (inclusive: `history` includes
the `scrape`s it makes, `fbm2` includes `perlin3`). `build()` is pointed at the run's folder, never
the scenes location. After the build the final heights and paint layers are saved (`state.npz`),
with `summary.json` (`envirogen summarise`), `plan.json` (the ground truth) and the build's `run.json`.

`--quick` doubles each scene's grid cell (a quarter of the cells, about 4x faster) to iterate
with; compare quick runs only with `ref-quick`. Full runs are for before/after numbers.

Runs go to $ENVIROGEN_BENCH or ~/.cache/envirogen/bench/<tag>/. One run at a time across all
worktrees (a lock in that folder), so timings are not taken while another bench is running. The
build itself is deleted after it is summarised unless `--keep` (reference runs always keep it, so
`envirogen ab` and `preview` can look at it).
"""

from __future__ import annotations

import argparse
import fcntl
import functools
import inspect
import json
import os
import runpy
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUNS = Path(os.environ.get("ENVIROGEN_BENCH", Path.home() / ".cache" / "envirogen" / "bench"))
SCENES = {  # name: script under config `scene_scripts`. Defaults seeds; between them every kind of feature.
    "worksite": "worksite.py",  # worked ground, history, pushes, tracks: the heavy one
    "trench_by_forest": "trench_by_forest.py",  # trench, spoil, trees
    "curb": "curb.py",  # curb and gutter, many instances
}
KERNELS = ("perlin3", "fbm3", "fbm2", "cells2", "box_blur", "smoothstep", "ValueNoise")
TOL_Z = 1e-3  # m: heights further apart than this anywhere are a different scene
TOL_LAYER = 0.02  # paint weight (0..1)


# --------------------------------------------------------------------------- timing, in the child


class Timer:
    """Inclusive time per wrapped function (a recursive call is not counted twice), and the
    scene's own calls on `Site` in order (those made while no other `Site` method is running)."""

    def __init__(self):
        self.stack: list[str] = []
        self.total: dict[str, float] = defaultdict(float)
        self.calls: Counter = Counter()
        self.top: list[tuple[str, float]] = []

    def wrap(self, fn, key: str):
        @functools.wraps(fn)
        def timed(*a, **k):
            outer = key not in self.stack
            top = key.startswith("Site.") and not any(s.startswith("Site.") for s in self.stack)
            self.stack.append(key)
            t = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                dt = time.perf_counter() - t
                self.stack.pop()
                self.calls[key] += 1
                if outer:
                    self.total[key] += dt
                if top:
                    self.top.append((key[5:], dt))

        return timed


def _child(scene: str, out: Path, quick: bool, keep: bool, state: bool) -> None:
    t0 = time.perf_counter()
    sys.path.insert(0, str(ROOT))
    import envirogen.field.noise as noise
    import envirogen.site_build  # noqa: F401  (imported now so its noise names are wrapped too)
    from envirogen.site import Site

    timer = Timer()
    for name, fn in list(vars(Site).items()):
        if inspect.isfunction(fn) and (not name.startswith("__") or name == "__init__"):
            setattr(Site, name, timer.wrap(fn, f"Site.{name}"))
    for k in KERNELS:
        orig = getattr(noise, k, None)
        if orig is None or not callable(orig) or isinstance(orig, type):
            continue
        timed = timer.wrap(orig, k)
        for mod in [m for n, m in sys.modules.items() if n.startswith("envirogen") and m is not None]:
            if getattr(mod, k, None) is orig:
                setattr(mod, k, timed)

    init = Site.__init__
    if quick:

        def coarse_init(self, *a, **k):
            bound = inspect.signature(init).bind(self, *a, **k)
            bound.apply_defaults()
            bound.arguments["cell"] = 2 * bound.arguments["cell"]
            init(*bound.args, **bound.kwargs)

        Site.__init__ = coarse_init

    build = Site.build
    built: dict = {}

    def bench_build(self, out_=None, **k):
        k.update(name=scene, preview=False)
        built["t_wall"] = None
        usd = build(self, out / "build", **k)
        built["t_wall"] = time.perf_counter() - t0
        built["usd"] = usd
        built["site"] = self
        return usd

    Site.build = bench_build
    from envirogen import config

    script = config.need("scene_scripts") / SCENES[scene]
    sys.argv = [str(script)]
    runpy.run_path(str(script), run_name="__main__")
    if "usd" not in built:
        raise SystemExit(f"{scene}: the script never called site.build()")

    site, usd = built["site"], Path(built["usd"])
    run_dir = usd.parent
    feats: dict[str, list] = {}
    for name, dt in timer.top:
        f = feats.setdefault(name, [0, 0.0])
        f[0] += 1
        f[1] += dt
    stages = json.loads((run_dir / "run.json").read_text()).get("stages_s", {})
    times = {
        "wall_s": round(built["t_wall"], 3),
        "outside_site_s": round(built["t_wall"] - sum(dt for _, dt in timer.top), 3),
        "features_s": {n: {"calls": c, "s": round(s, 3)} for n, (c, s) in feats.items()},
        "build_stages_s": stages,
        "methods_s": {
            k[5:]: {"calls": timer.calls[k], "s": round(v, 3)} for k, v in timer.total.items() if k.startswith("Site.")
        },  # fmt: skip
        "kernels_s": {
            k: {"calls": timer.calls[k], "s": round(v, 3)} for k, v in timer.total.items() if not k.startswith("Site.")
        },  # fmt: skip
        "cells": int(np.prod(site.hf.shape)),
        "cell": site.hf.cell,
    }
    (out / "times.json").write_text(json.dumps(times, indent=1))
    if state:
        arrays = {"z": site.hf.z.astype(np.float32)}
        arrays.update({f"L_{n}": np.asarray(w, np.float32).astype(np.float16) for n, w in site.layers.items()})
        if site.held is not None:
            arrays["held"] = np.asarray(site.held, np.float32).astype(np.float16)
        np.savez(out / "state.npz", **arrays)
        from envirogen.tools.summary import summarise

        (out / "summary.json").write_text(json.dumps(summarise(usd), indent=1, default=str))
        for f in ("plan.json", "run.json", "build.log"):
            if (run_dir / f).exists():
                shutil.copy2(run_dir / f, out / f)
    if not keep:
        shutil.rmtree(out / "build", ignore_errors=True)


# --------------------------------------------------------------------------- running


def _git() -> dict:
    def g(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    return {"sha": g("rev-parse", "--short", "HEAD"), "branch": g("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(g("status", "--porcelain", "--untracked-files=no"))}  # fmt: skip


def _lock():
    RUNS.mkdir(parents=True, exist_ok=True)
    f = open(RUNS / ".lock", "a+")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.seek(0)
        print(f"waiting for another bench run ({f.read().strip() or '?'}) to finish...", flush=True)
        fcntl.flock(f, fcntl.LOCK_EX)
    f.seek(0)
    f.truncate()
    f.write(f"pid {os.getpid()} in {ROOT}")
    f.flush()
    return f


def run(tag: str, *, quick: bool, scenes: list[str], repeat: int = 1, keep: bool = False, lock: bool = True) -> Path:
    """Run each scene `repeat` times (state from the first, the fastest time of each); returns the run's folder."""
    held = _lock() if lock else None
    out = RUNS / tag
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    meta = {"tag": tag, "quick": quick, "root": str(ROOT), "git": _git(), "scenes": scenes, "repeat": repeat,
            "started": time.strftime("%Y-%m-%d %H:%M:%S"), "loadavg_at_start": os.getloadavg()}  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    for scene in scenes:
        best = None
        for r in range(repeat):
            d = out / scene if r == 0 else out / scene / f"repeat{r}"
            d.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, __file__, "_child", scene, str(d)] + ["--quick"] * quick
            cmd += ["--keep"] * keep + ["--no-state"] * (r > 0)
            with open(d / "child.log", "w") as log:
                p = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            if p.returncode:
                print(f"{scene}: failed (exit {p.returncode}); see {d / 'child.log'}")
                break
            t = json.loads((d / "times.json").read_text())
            best = t if best is None else _fastest(best, t)
            print(f"{scene}{f' (repeat {r})' if r else ''}: {t['wall_s']:.1f} s", flush=True)
        if best is not None and repeat > 1:
            (out / scene / "times.json").write_text(json.dumps(best, indent=1))
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    if held:
        held.close()
    return out


def _fastest(a, b):
    """The smaller of each time in two times.json dicts."""
    if isinstance(a, dict):
        return {k: _fastest(a[k], b[k]) if k in b else a[k] for k in a}
    if isinstance(a, float):
        return min(a, b)
    return a


# --------------------------------------------------------------------------- comparing


def compare_states(a: dict, b: dict, *, tol_z: float = TOL_Z, tol_layer: float = TOL_LAYER) -> tuple[bool, list[str]]:
    """Whether two saved states (name -> array, as in state.npz) are the same scene, and why not."""
    lines, same = [], True
    if a["z"].shape != b["z"].shape:
        return False, [f"different grids: {a['z'].shape} vs {b['z'].shape} (quick against full?)"]
    dz = np.abs(a["z"].astype(np.float64) - b["z"])
    over = int((dz > tol_z).sum())
    lines.append(f"heights: max {dz.max() * 1000:.3f} mm, mean {dz.mean() * 1000:.4f} mm, "
                 f"{over} cells over {tol_z * 1000:g} mm ({over / dz.size:.2%})")  # fmt: skip
    if over:
        same = False
        j, i = np.unravel_index(int(dz.argmax()), dz.shape)
        lines.append(f"  worst at row {j}, column {i}")
    la = {k for k in a if k.startswith("L_")}
    lb = {k for k in b if k.startswith("L_")}
    for k in sorted(la ^ lb):
        same = False
        lines.append(f"layer {k[2:]}: only in {'A' if k in la else 'B'}")
    worst = []
    for k in sorted(la & lb):
        d = float(np.abs(a[k].astype(np.float32) - b[k]).max())
        if d > tol_layer:
            same = False
        worst.append((d, k[2:]))
    worst.sort(reverse=True)
    if worst:
        lines.append("layers: largest differences " + ", ".join(f"{n} {d:.3f}" for d, n in worst[:4]))
    return same, lines


def _leaves(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from _leaves(v, f"{path}.{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from _leaves(v, f"{path}[{i}]")
    else:
        yield path, x


def compare_truth(a: dict, b: dict, tol: float = 1e-3) -> list[str]:
    """Ground truth (plan.json) values that differ: things placed elsewhere, or a different count."""
    la, lb = dict(_leaves(a)), dict(_leaves(b))
    diffs = []
    for k in sorted(la.keys() | lb.keys()):
        x, y = la.get(k), lb.get(k)
        if isinstance(x, float | int) and isinstance(y, float | int) and not isinstance(x, bool):
            if abs(x - y) > tol:
                diffs.append(f"{k}: {x} -> {y}")
        elif x != y:
            diffs.append(f"{k}: {x!r} -> {y!r}")
    if not diffs:
        return []
    return [f"plan.json: {len(diffs)} values differ, e.g."] + ["  " + d for d in diffs[:5]]


def _ratio(a: float, b: float) -> str:
    return f"{a / b:5.1f}x" if b > 0 else "   - "


def compare(tag: str, against: str | None, *, tol_z: float, tol_layer: float) -> bool:
    """Print, per scene, whether run `tag` makes the same scene as `against`, and the times side by side."""
    from envirogen.tools.summary import diff

    mb = json.loads((RUNS / tag / "meta.json").read_text())
    against = against or ("ref-quick" if mb["quick"] else "ref")
    ma = json.loads((RUNS / against / "meta.json").read_text())
    if ma["quick"] != mb["quick"]:
        print(
            f"warning: {against} is {'quick' if ma['quick'] else 'full'}, {tag} is {'quick' if mb['quick'] else 'full'}"
        )
    print(
        f"A = {against} ({ma['git']['branch']} {ma['git']['sha']}), B = {tag} ({mb['git']['branch']} {mb['git']['sha']})"
    )
    ok = True
    for scene in mb["scenes"]:
        A, B = RUNS / against / scene, RUNS / tag / scene
        print(f"\n== {scene}")
        if not (A / "times.json").exists() or not (B / "times.json").exists():
            print("  missing in one run")
            ok = False
            continue
        if (A / "state.npz").exists() and (B / "state.npz").exists():
            with np.load(A / "state.npz") as fa, np.load(B / "state.npz") as fb:
                same, lines = compare_states(dict(fa), dict(fb), tol_z=tol_z, tol_layer=tol_layer)
            lines += diff(json.loads((A / "summary.json").read_text()), json.loads((B / "summary.json").read_text()))
            lines += compare_truth(json.loads((A / "plan.json").read_text()), json.loads((B / "plan.json").read_text()))
            print(f"  {'SAME' if same else 'DIFFERENT'} scene")
            for line in lines:
                print("  " + line)
            ok &= same
        ta, tb = json.loads((A / "times.json").read_text()), json.loads((B / "times.json").read_text())
        print(f"  {'':28} {'A s':>8} {'B s':>8}  speed-up")
        print(f"  {'whole script':28} {ta['wall_s']:8.2f} {tb['wall_s']:8.2f}  {_ratio(ta['wall_s'], tb['wall_s'])}")
        rows = [("feature " + n, ta["features_s"].get(n, {}).get("s", 0.0), tb["features_s"].get(n, {}).get("s", 0.0))
                for n in ta["features_s"].keys() | tb["features_s"].keys()]  # fmt: skip
        rows += [("  build: " + n, ta["build_stages_s"].get(n, 0.0), tb["build_stages_s"].get(n, 0.0))
                 for n in ta["build_stages_s"].keys() | tb["build_stages_s"].keys()]  # fmt: skip
        rows += [("kernel " + n, ta["kernels_s"].get(n, {}).get("s", 0.0), tb["kernels_s"].get(n, {}).get("s", 0.0))
                 for n in ta["kernels_s"].keys() | tb["kernels_s"].keys()]  # fmt: skip
        for name, a, b in sorted(rows, key=lambda r: -max(r[1], r[2])):
            if max(a, b) >= 0.2:
                print(f"  {name[:28]:28} {a:8.2f} {b:8.2f}  {_ratio(a, b)}")
    return ok


def show(tag: str) -> None:
    m = json.loads((RUNS / tag / "meta.json").read_text())
    print(f"{tag}: {m['git']['branch']} {m['git']['sha']}{' (dirty)' if m['git']['dirty'] else ''}, "
          f"{'quick' if m['quick'] else 'full'}, {m['started']}, load {m['loadavg_at_start'][0]:.1f}")  # fmt: skip
    for scene in m["scenes"]:
        f = RUNS / tag / scene / "times.json"
        if not f.exists():
            print(f"  {scene}: no times")
            continue
        t = json.loads(f.read_text())
        print(f"  {scene}: {t['wall_s']:.1f} s ({t['cells']:,} cells of {t['cell']} m)")
        feats = sorted(t["features_s"].items(), key=lambda kv: -kv[1]["s"])
        for n, v in feats[:8]:
            print(f"    {n:24} {v['s']:7.2f} s  ({v['calls']} calls)")
        for n, v in sorted(t["kernels_s"].items(), key=lambda kv: -kv[1]["s"]):
            print(f"    kernel {n:17} {v['s']:7.2f} s  ({v['calls']} calls)")


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "_child":
        ap = argparse.ArgumentParser()
        ap.add_argument("_", choices=["_child"])
        ap.add_argument("scene")
        ap.add_argument("out", type=Path)
        ap.add_argument("--quick", action="store_true")
        ap.add_argument("--keep", action="store_true")
        ap.add_argument("--no-state", action="store_true")
        a = ap.parse_args()
        _child(a.scene, a.out, a.quick, a.keep, not a.no_state)
        return 0
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "ref"):
        r = sub.add_parser(name)
        r.add_argument("--quick", action="store_true")
        r.add_argument("--scene", nargs="*", choices=list(SCENES), default=list(SCENES))
        r.add_argument("--repeat", type=int, default=1)
        r.add_argument("--keep", action="store_true", help="keep the build (ref always does)")
        r.add_argument("--no-lock", action="store_true")
        if name == "run":
            r.add_argument("--tag", help="default <branch>-<HHMMSS>")
        else:
            r.add_argument("--replace", action="store_true", help="replace an existing reference")
    c = sub.add_parser("compare")
    c.add_argument("tag")
    c.add_argument("--against", help="default ref, or ref-quick for a quick run")
    c.add_argument("--tol-z", type=float, default=TOL_Z)
    c.add_argument("--tol-layer", type=float, default=TOL_LAYER)
    s = sub.add_parser("show")
    s.add_argument("tag")
    a = ap.parse_args()
    if a.cmd in ("run", "ref"):
        if a.cmd == "ref":
            tag, keep = ("ref-quick" if a.quick else "ref"), True
            if (RUNS / tag).exists() and not a.replace:
                print(f"{RUNS / tag} exists: the reference everyone compares with. --replace to remake it.")
                return 1
        else:
            tag = a.tag or f"{_git()['branch'].replace('/', '-')}-{time.strftime('%H%M%S')}"
            tag += "-quick" if a.quick and not tag.endswith("quick") else ""
            if tag.startswith("ref"):
                print("tags starting 'ref' are for `bench.py ref`")
                return 1
            keep = a.keep
        out = run(tag, quick=a.quick, scenes=a.scene, repeat=a.repeat, keep=keep, lock=not a.no_lock)
        print(out)
        return 0
    if a.cmd == "compare":
        return 0 if compare(a.tag, a.against, tol_z=a.tol_z, tol_layer=a.tol_layer) else 1
    show(a.tag)
    return 0


if __name__ == "__main__":
    sys.exit(main())
