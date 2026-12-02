"""The speed benchmark: one fixed site built and surveyed, timed stage by stage, kept per commit.

    uv run python bench/bench.py            # run it now against the working tree
    uv run python bench/bench.py --history  # every commit's times, oldest first

It builds bench/site.png (default options, seed 1) and bakes a 4-minute survey of it (survey.py
only; fitting the R12i and the sky are strider's and not timed). The times go on the commit as a
git note (refs/notes/bench, so `git log --notes=bench` shows them) and into bench/history.jsonl
(not tracked). Compared with the last commit benchmarked: anything that got more than SLOWER
times and SLACK s slower is called out, on stdout and as a desktop notice.

The post-commit hook (bench/post-commit, installed by `bench/bench.py --install`) runs it in the
background after each commit; its output goes to bench/last.log.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import trenchgen  # noqa: E402  (its paths to Blender, Isaac Sim, strider)

SITE = HERE / "site.png"
MINUTES = 4.0
WORK = ROOT / "out" / "bench"          # thrown away and remade each run
HISTORY = HERE / "history.jsonl"
NOTES = "refs/notes/bench"
SLOWER = 1.25    # this many times the last run's...
SLACK = 5.0      # ...and at least this many seconds more, to count as slower

WALK = re.compile(r"walk: (?P<metres>\d+) m in (?P<walk_s>\d+) s, baked in (?P<bake>\d+) s \(updates (?P<updates>\d+) s, "
                  r"Fabric (?P<fabric>\d+) s, writing (?P<writing>\d+) s, posing (?P<posing>\d+) s\), "
                  r"smoothed in (?P<smoothing>[\d.]+) s")


def git(*args: str, cwd: Path = ROOT) -> str:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True).stdout.strip()


def revision(repo: Path) -> str:
    """The commit, with + if the tree has changes on top."""
    return git("rev-parse", "--short", "HEAD", cwd=repo) + ("+" if git("status", "--porcelain", "-uno", cwd=repo) else "")


def timed(cmd: list[str], log: Path, env: dict | None = None) -> tuple[float, str]:
    began = time.perf_counter()
    out = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=trenchgen.STRIDER)
    log.write_text(out.stdout + out.stderr)
    if out.returncode:
        raise RuntimeError(f"{cmd[0]} failed ({out.returncode}): see {log}")
    return time.perf_counter() - began, out.stdout + out.stderr


def run() -> dict:
    shutil.rmtree(WORK, ignore_errors=True)
    usd = WORK / "site" / "site.usd"
    usd.parent.mkdir(parents=True)
    # the build, as `trenchgen build` makes it (default options)
    import options
    argv = ["--image", str(SITE), *options.to_argv({})]
    began = time.perf_counter()
    if trenchgen.build(argv, usd, on_line=lambda _: None):
        raise RuntimeError(f"build failed: see {usd.parent / 'build.log'}")
    times = {"build": time.perf_counter() - began}
    # the survey bake, as `trenchgen survey` runs it
    env = dict(os.environ, PXR_USDC_EMIT_DEPRECATION_WARNINGS="0", PYTHONPATH=str(trenchgen.SIMTOOLS),
               STRIDER_MOTION_LIBRARY=trenchgen.MOTION_LIBRARY)
    times["survey"], out = timed(
        [str(trenchgen.ISAAC / "python.sh"), str(ROOT / "survey.py"), str(usd), "--minutes", str(MINUTES),
         "--strider", str(trenchgen.STRIDER), "--into", str(WORK / "survey")], WORK / "survey.log", env)
    m = WALK.search(out)
    if not m:
        raise RuntimeError(f"no walk: line from survey.py: see {WORK / 'survey.log'}")
    for k, v in m.groupdict().items():
        times[k] = float(v)
    times["startup"] = times["survey"] - times["bake"] - times["smoothing"]  # Kit, navmesh, route, saving
    times["total"] = times["build"] + times["survey"]
    return {k: round(v, 1) for k, v in times.items()}


def last() -> dict | None:
    if not HISTORY.exists():
        return None
    lines = [json.loads(x) for x in HISTORY.read_text().splitlines() if x.strip()]
    return lines[-1] if lines else None


def compare(now: dict, before: dict | None) -> list[str]:
    if not before:
        return []
    worse = []
    for k, v in now["times"].items():
        was = before["times"].get(k)
        if k in ("metres", "walk_s") or not was:
            continue
        if v > was * SLOWER and v - was > SLACK:
            worse.append(f"{k} {was:.0f} s -> {v:.0f} s")
    return worse


def summary(r: dict) -> str:
    t = r["times"]
    return (f"bench {r['trenchgen']} (strider {r['strider']}): total {t['total']:.0f} s = build {t['build']:.0f} s"
            f" + survey {t['survey']:.0f} s [sim {t['updates']:.0f}, posing {t['posing']:.0f}, smoothing {t['smoothing']:.0f},"
            f" Kit/route/saving {t['startup']:.0f}]; walk {t['walk_s']:.0f} s, {t['metres']:.0f} m")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--history", action="store_true", help="print every run so far")
    ap.add_argument("--install", action="store_true", help="install the post-commit hook")
    a = ap.parse_args()
    if a.install:
        hook = ROOT / git("rev-parse", "--git-path", "hooks") / "post-commit"
        shutil.copyfile(HERE / "post-commit", hook)
        hook.chmod(0o755)
        print(f"installed {hook}")
        return 0
    if a.history:
        for line in HISTORY.read_text().splitlines() if HISTORY.exists() else []:
            r = json.loads(line)
            print(f"{r['when']}  {summary(r)}  {r.get('subject', '')[:50]}")
        return 0

    with open(HERE / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)              # one at a time: commits in quick succession queue up
        r = {"when": time.strftime("%Y-%m-%d %H:%M"), "trenchgen": revision(ROOT), "strider": revision(trenchgen.STRIDER),
             "subject": git("log", "-1", "--format=%s"), "times": run()}
        worse = compare(r, last())
        with open(HISTORY, "a") as f:
            f.write(json.dumps(r) + "\n")
        text = summary(r) + ("\nSLOWER than the last run: " + "; ".join(worse) if worse else "")
        if not r["trenchgen"].endswith("+"):
            git("notes", f"--ref={NOTES}", "add", "-f", "-m", text, "HEAD")
        print(text)
        if worse and shutil.which("notify-send"):
            subprocess.run(["notify-send", "trenchgen got slower", text])
    return 1 if worse else 0


if __name__ == "__main__":
    sys.exit(main())
