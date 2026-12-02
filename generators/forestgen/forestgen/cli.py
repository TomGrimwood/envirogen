"""forestgen: a forest edge for a surveyor to work in, as USD, in summer, autumn or snowy winter.

    uv run forestgen build [--season summer|autumn|winter|all] [--forest mixed|broadleaf|conifer|douglas]
                           [--opening edge|clearing] [--seed 3] [--preview [--pt]] ...
    uv run forestgen preview /opt/omniverse/data/scenes/ForestSummer/ForestSummer.usda [--pt]
    uv run forestgen open /opt/omniverse/data/scenes/ForestSummer/ForestSummer.usda

Each build goes to `<scenes>/<Name><Season>/<Name><Season>.usda` (envirogen's `scenes` location,
/opt/omniverse/data/scenes; --name, default "Forest"): remade in place, the last build kept until
the new one is done. With `--season all`, one folder per season from the same plan. Preview and open use Isaac Sim
(envirogen config: ENVIROGEN_ISAAC, default ~/isaac-sim-6-2).
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import random
import sys
from pathlib import Path

from envirogen import config
from envirogen.run import RunDir
from envirogen.tools import isaac

from . import layout
from . import species as sp

HERE = Path(__file__).resolve().parent.parent
#: Where builds go: envirogen's `scenes` location (ENVIROGEN_SCENES), unless FORESTGEN_OUT.
OUT = Path(os.environ["FORESTGEN_OUT"]) if os.environ.get("FORESTGEN_OUT") else config.path("scenes")

WORDS_A = ("mossy", "quiet", "tall", "misty", "golden", "frosty", "shady", "windy", "amber", "silver", "hollow",
           "green", "russet", "still", "deep", "bright", "dusky", "leafy", "piney", "cold")
WORDS_B = ("glade", "stand", "copse", "grove", "thicket", "hollow", "ridge", "fern", "bracken", "spinney",
           "clearing", "wood", "beech", "larch", "rowan", "alder", "hazel", "holt", "dell", "brake")


def _words() -> str:
    while True:
        name = f"{random.choice(WORDS_A)}_{random.choice(WORDS_B)}"
        if not any(OUT.glob(f"{name}*")):
            return name


def _options(args) -> layout.Options:
    fields = {f.name for f in dataclasses.fields(layout.Options)}
    return layout.Options(**{k: v for k, v in vars(args).items() if k in fields and v is not None})


def cmd_build(args) -> int:
    from .build import build  # noqa: PLC0415  (pxr is slow to import)

    seasons = layout.SEASONS if args.season == "all" else (args.season,)
    name = args.name or _words()
    built = []
    for season in seasons:
        args.season = season
        with RunDir.replacing(OUT / f"{name}{season.capitalize()}") as folder:
            built.append(build(_options(args), folder))
    for usd in built:
        print(usd)
    if args.preview:
        for usd in built:
            preview(usd, args.pt, args.samples)
    if args.open:
        open_in_isaac(built[0])
    return 0


def preview(usd: Path, pt: bool = False, samples: int | None = None) -> int:
    """Render the build's cameras: real-time RTX, or path traced with `pt` (envirogen's preview)."""
    return isaac.preview(usd, pt=pt, samples=samples)


def open_in_isaac(usd: Path) -> None:
    """Isaac Sim, in the background, with the stage open (the build carries its own sky)."""
    isaac.open_in_isaac(usd)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="forestgen", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="plan and write a forest")
    b.add_argument("--season", choices=(*layout.SEASONS, "all"), default="summer")
    b.add_argument("--forest", choices=sp.FORESTS, default="mixed", help="what the trees are mostly")
    b.add_argument("--opening", choices=layout.OPENINGS, default="edge",
                   help="edge: forest one side, open ground the other; clearing: a glade with forest all round")
    b.add_argument("--width", type=float, help="site across (m), default 100")
    b.add_argument("--depth", type=float, help="site deep (m), default 80")
    b.add_argument("--density", type=float, help="how closely trees stand (1 closed stand, 0.6 open, 1.6 crowded)")
    b.add_argument("--gap", type=float, help="the least clear width between things in a walker's way (m), default 1.2")
    b.add_argument("--understorey", type=float, help="shrubs and young trees, x the usual (0 none)")
    b.add_argument("--deadwood", type=float, help="fallen logs and stumps, x the usual")
    b.add_argument("--rocks", type=float, help="boulders and stones, x the usual")
    b.add_argument("--relief", type=float, help="how much the ground rises and falls (m), default 2")
    b.add_argument("--grass", type=float, help="grass blades per m^2 on full grass, default 5000 (as trenchgen's --grass-density)")
    b.add_argument("--backdrop", type=float, help="forest round the site (m), default 45 (0 for none)")
    b.add_argument("--shafts", type=float, help="drawn shafts of sunlight as well as the haze's own, x the usual (default 0: none)")
    b.add_argument("--seed", type=int, default=1)
    b.add_argument("--name", default="Forest",
                   help="the scene's name: builds go to <scenes>/<Name><Season>/<Name><Season>.usda, remade in place "
                        "('' for random words)")
    b.add_argument("--preview", action="store_true", help="render the cameras afterwards (Isaac Sim)")
    b.add_argument("--pt", action="store_true", help="path traced preview (default real-time)")
    b.add_argument("--samples", type=int)
    b.add_argument("--open", action="store_true", help="open in Isaac Sim afterwards")
    b.set_defaults(func=cmd_build)
    p = sub.add_parser("preview", help="render a build's cameras (Isaac Sim)")
    p.add_argument("usd", type=Path)
    p.add_argument("--pt", action="store_true", help="path traced (default real-time)")
    p.add_argument("--samples", type=int)
    p.set_defaults(func=lambda a: preview(a.usd.resolve(), a.pt, a.samples))
    o = sub.add_parser("open", help="open a build in Isaac Sim")
    o.add_argument("usd", type=Path)
    o.set_defaults(func=lambda a: open_in_isaac(a.usd.resolve()) or 0)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
