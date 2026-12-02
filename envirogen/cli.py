"""envirogen: tools shared by every scene generator.

envirogen textures fetch brown_mud_02 leafy_grass     # Poly Haven sets into the shared store
envirogen textures adopt ~/some/textures              # sets already on disk, hard-linked in
envirogen textures list
envirogen central search "optical breadboard table"   # SimReady Central: refs, sizes, captions
envirogen central fetch <ref|picks.toml> ...          # packages into the library, pinned
envirogen central list | verify                       # what the library has; files changed?
envirogen summarise /opt/omniverse/data/scenes/X/X.usda [--json F]      # what is in it, and what looks wrong
envirogen diff before.json after.usda                 # two builds (summaries or USD files)
envirogen preview /opt/omniverse/data/scenes/X/X.usda [--pt] [--sky default] [--only cam ...]
envirogen open /opt/omniverse/data/scenes/X/X.usda [--sky clear]
envirogen config                                      # where everything is
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import config

TEMPLATE = '''"""{name}: {idea}

    uv run python scenes/{name}.py [--seed 1] [--no-blender] [--preview]
"""

import argparse

from envirogen.site import Site

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--no-blender", action="store_true")
ap.add_argument("--preview", action="store_true")
a = ap.parse_args()

site = Site((60, 40), seed=a.seed)
site.ground(cover="grass", relief=0.8, patches={{"sparse_grass": 0.15}})
# site.road([(-30, -15), (30, -15)], width=6.5, kerb=True)
# site.driveway([(0, -12), (0, 0)], width=3.2)
# site.pad([(-5, 0), (5, 0), (5, 10), (-5, 10)], surface="gravel")
# site.stockpile((2, 5), height=2.0, surface="gravel")
# site.track([(-25, 15), (0, 5)], ruts=True)
# site.moss(amount=0.4)
# site.rocks(10, size=(0.3, 1.0), moss=0.5)
# site.trees("broadleaf", 8, area=((-28, 10), (-10, 18)))
# site.props("drum", 4, near=(3, 3))
site.grass(density=6)
site.camera("view", eye=(-15, -15, 1.8), target=(0, 0, 0))
print(site.build(name="{Name}", blender=not a.no_blender, preview=a.preview))  # -> <scenes>/{Name}/{Name}.usda, remade in place
'''


def _summary(path: str) -> dict:
    from .tools.summary import summarise

    p = Path(path)
    return json.loads(p.read_text()) if p.suffix == ".json" else summarise(p)


def _central(action: str, what: list[str]) -> int:
    from .assets import central

    if action == "search":
        for h in central.search(" ".join(what)):
            print(f"{h.ref.package:44} {' x '.join(f'{v:.2f}' for v in h.size):20} {h.caption[:70]}")
            print(f"    {h.ref}")
    elif action == "fetch":
        refs = []
        for w in what:
            refs += central.picks(w).values() if w.endswith(".toml") else [central.Ref.parse(w)]
        for ref in refs:
            asset = central.get(ref)
            print(f"{asset.ref.package:44} {asset.license:12} {asset.folder}")
    elif action == "list":
        for info in central.versions():
            print(f"{info['folder']:70} {info.get('license') or '?':12} {info['fetched'][:10]}")
    else:
        bad = central.verify()
        print("\n".join(bad) or f"{len(central.versions())} package versions, every file as fetched")
        return 1 if bad else 0
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="envirogen", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("textures", help="the shared texture store")
    t.add_argument("action", choices=("fetch", "adopt", "list"))
    t.add_argument("names", nargs="*", help="Poly Haven ids (fetch) or folders (adopt)")
    c = sub.add_parser("central", help="the SimReady Central library")
    c.add_argument("action", choices=("search", "fetch", "list", "verify"))
    c.add_argument("what", nargs="*", help="words (search), refs or picks .toml files (fetch)")
    s = sub.add_parser("summarise", help="what is in a USD scene")
    s.add_argument("usd")
    s.add_argument("--json", type=Path, help="also write the summary here")
    d = sub.add_parser("diff", help="compare two builds")
    d.add_argument("a")
    d.add_argument("b")
    p = sub.add_parser("preview", help="render every camera (headless Isaac Sim)")
    p.add_argument("usd")
    p.add_argument("--pt", action="store_true")
    p.add_argument("--samples", type=int)
    p.add_argument("--only", nargs="*")
    p.add_argument("--sky", default="", help="'default' for an afternoon ClearSky, or a sky layer")
    ab = sub.add_parser("ab", help="two builds side by side from the same cameras (A's)")
    ab.add_argument("a")
    ab.add_argument("b")
    ab.add_argument("--only", nargs="*", help="just these cameras")
    ab.add_argument("--out", type=Path, help="default: /opt/omniverse/output/envirogen-ab/<A>_vs_<B>_<when>")
    ab.add_argument("--cameras", choices=("a", "own"), default="a", help="A's cameras on both, or each its own")
    ab.add_argument("--pt", action="store_true")
    o = sub.add_parser("open", help="open in Isaac Sim")
    o.add_argument("usd")
    o.add_argument("--sky", default="", help="'clear' for ClearSky, or a dynamic sky file")
    sub.add_parser("config", help="where things are")
    n = sub.add_parser("new", help="start a scene file from the template")
    n.add_argument("name")
    n.add_argument("idea", nargs="?", default="")
    n.add_argument("--dir", type=Path, default=Path("scenes"))
    a, extra = ap.parse_known_args(argv)

    if a.cmd == "textures":
        from .looks import textures

        if a.action == "fetch":
            for n in a.names:
                print(n, "->", textures.fetch(n).folder)
        elif a.action == "adopt":
            for f in a.names:
                print("adopted", ", ".join(textures.adopt(Path(f))))
        else:
            for f in sorted(textures.store().glob("*/")):
                print(f.name)
        return 0
    if a.cmd == "central":
        return _central(a.action, a.what)
    if a.cmd == "summarise":
        from .tools.summary import problems, summarise

        s = summarise(a.usd)
        if a.json:
            a.json.write_text(json.dumps(s, indent=1))
        brief = {k: v for k, v in s.items() if k not in ("materials", "instancers", "unbound_meshes", "cameras")}
        brief["materials"] = len(s["materials"])
        brief["cameras"] = len(s["cameras"])
        print(json.dumps(brief, indent=1))
        bad = problems(s)
        for line in bad:
            print("problem:", line)
        return 1 if bad else 0
    if a.cmd == "diff":
        from .tools.summary import diff

        lines = diff(_summary(a.a), _summary(a.b))
        print("\n".join(lines) if lines else "no differences worth a look")
        return 0
    if a.cmd == "preview":
        from .tools.isaac import preview

        return preview(a.usd, pt=a.pt, samples=a.samples, only=a.only, sky=a.sky, extra=extra)
    if a.cmd == "ab":
        from .tools.ab import ab as compare

        files, said = compare(a.a, a.b, out=a.out, only=a.only, own=a.cameras == "own", pt=a.pt)
        for f in files:
            print(f)
        for line in said:
            print("problem:", line)
        return 1 if said or not files else 0
    if a.cmd == "open":
        from .tools.isaac import open_in_isaac

        open_in_isaac(a.usd, sky=a.sky)
        return 0
    if a.cmd == "new":
        f = a.dir / f"{a.name}.py"
        if f.exists():
            print(f"{f} exists")
            return 1
        a.dir.mkdir(parents=True, exist_ok=True)
        f.write_text(
            TEMPLATE.format(
                name=a.name,
                Name="".join(w.capitalize() for w in a.name.split("_")),
                idea=a.idea or "(describe it here)",
            )
        )
        print(f"wrote {f}: edit the features, then `uv run python {f}`")
        return 0
    if a.cmd == "config":
        for name in config.DEFAULTS:
            p = config.path(name)
            print(f"{name:16s} {'ok ' if p.exists() else '-- '} {p}")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
