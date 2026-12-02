"""trenchgen's build options, in one table: make_trench.py (inside Blender), the trenchgen CLI and
its GUI all build from it. Plain Python, no Blender needed."""
from __future__ import annotations

import argparse

PRESETS = {"service": (0.4, 0.7), "pipe": (0.7, 1.5), "main": (1.1, 2.2),   # floor width, depth (m)
           "vditch": (0.2, 0.6)}                                             # a V drainage ditch
# pipe kind: material label, lidar base, colour, roughness, metallic
PIPES = {
    "pvc_orange": ("PVC", "plastic", (0.80, 0.30, 0.06), 0.45, 0.0),   # sewer
    "pvc_blue": ("PVC", "plastic", (0.035, 0.11, 0.38), 0.45, 0.0),    # water
    "pvc_red": ("PVC", "plastic", (0.55, 0.05, 0.04), 0.45, 0.0),      # power / comms duct
    "hdpe_black": ("HDPE", "plastic", (0.035, 0.035, 0.04), 0.35, 0.0),
    "concrete": ("Concrete", "concrete", (0.52, 0.51, 0.48), 0.85, 0.0),
    "ductile_iron": ("Iron", "oxidized_steel", (0.17, 0.13, 0.11), 0.6, 0.4),
}
PROPS = ("plates", "walkway", "pump", "stockpile", "fittings", "tarp", "bedding", "pegs", "profiles", "barrier", "tracks",
         "machines", "paint", "kit", "ladder")   # kit: SimReady jerricans, pails, a drum and an IBC tank
SIMREADY = "/opt/omniverse/data/packs/SimReady_Containers/Assets/simready_content/common_assets/props"
KINDS = ["none"] + list(PIPES)

# name, type, default, GUI range (lo, hi) or choices, help; the GUI groups by section
OPTIONS = {
    "Drawing": [
        ("scale", float, 0.05, (0.01, 0.2), "drawing scale, metres per pixel"),
        ("blue", str, "pvc_blue", KINDS, "pipe kind for blue strokes"),
        ("red", str, "pvc_red", KINDS, "pipe kind for red strokes"),
    ],
    "Trench": [
        ("preset", str, "pipe", list(PRESETS), "service: narrow and shallow 0.4 x 0.7 m; pipe: 0.7 x 1.5 m; "
                                               "main: 1.1 x 2.2 m; vditch: a V drainage ditch, 0.6 m deep, sides 1.5:1"),
        ("width", float, None, (0.2, 2.0), "at the floor (m); overrides the preset"),
        ("depth", float, None, (0.3, 3.0), "overrides the preset"),
        ("shape", str, None, ["trench", "vditch"], "cross-section (default: from the preset)"),
        ("side-slope", float, 1.5, (0.5, 3.0), "V ditch sides, horizontal per vertical"),
        ("lip-round", float, None, (0.0, 0.5), "how much the lips are rounded off (m; default 0.15, V ditch 0.3)"),
        ("spoil", str, None, ["auto", "left", "right", "none"],
         "auto: the side with room (left for a single run); default auto, none for a V ditch"),
        ("length", float, 8.0, (2.0, 40.0), "without a drawing: a straight run this long (m)"),
        ("pipe", str, "none", KINDS, "without a drawing: pipe laid on the trench floor"),
        ("pipe-diameter", float, 0.15, (0.05, 0.6), "laid pipe (m)"),
        ("crossing", str, "none", KINDS, "an existing service crossing through the trench walls"),
        ("crossing-diameter", float, 0.1, (0.03, 0.4), "crossing service (m)"),
        ("backfill", float, 0.3, (0.0, 0.6), ("share of the trench already filled back in behind the work: a "
                                              "stretch at a free end of the longer runs, mounded over, its spoil "
                                              "pushed back in (0: all open)")),
    ],
    "Site": [
        ("mess", float, 0.6, (0.0, 1.0), "0 tidy and grassy .. 1 very dirty: spread soil, mud, bumps"),
        ("roughness", float, 0.6, (0.0, 1.5), "ground bumpiness"),
        ("rocks", int, 20, (0, 80), "stones per 8 m of trench"),
        ("gravel", float, 2000.0, (0.0, 5000.0), "gravel stones per m^2 sprinkled over the trench floor once the "
                                                "pipe is laid, some on the pipe (0: none)"),
        ("machines", int, 0, (0, 6), "skid-steer paths churning the site up, in from and out off the edges"),
        ("props", str, "all", None, "site clutter: all, none, or a comma list of " + ",".join(PROPS)),
        ("scene", str, "auto", ["auto", "verge", "swale", "flat"],
         "what the site sits in: auto, a road verge (road with kerb and channel, a footpath) with a drainage "
         "swale across the berm; or just the verge, just the swale, or flat paddock"),
        ("margin", float, 2.5, (0.5, 10.0), "ground kept around the dig (m)"),
        ("surround", float, 20.0, (0.0, 60.0), "undisturbed lawn round the site (m), then flat to the horizon"),
        ("grass-tint", float, 0.7, (0.0, 1.0), "0 dry, as photographed .. 1 lush green"),
        ("grass-density", float, 5000.0, (0.0, 10000.0), "grass blades per m^2 on full grass (0: none)"),
        ("seed", int, 1, (0, 999), "random seed"),
    ],
    "Quality": [
        ("voxel", float, 0.022, (0.01, 0.06), "mesh resolution (m); coarser on sites over ~150 m^2"),
        ("tex", int, 4096, [2048, 4096, 8192], "baked ground texture size (px); 8192 for final quality"),
        ("ao", float, 0.65, (0.0, 1.0), "how much baked occlusion darkens the colour"),
    ],
}


def defaults():
    return {name: default for opts in OPTIONS.values() for name, _, default, _, _ in opts}


def to_argv(values):
    """make_trench.py arguments for the options (name -> value) that differ from their defaults."""
    d = defaults()
    argv = []
    for name, v in values.items():
        if name in d and v is not None and v != d[name]:
            argv += [f"--{name}", str(v)]
    return argv


def parser(prog="make_trench.py", add_help=True):
    ap = argparse.ArgumentParser(prog=prog, add_help=add_help)
    ap.add_argument("--out", help="the USD to write (default: out/<name>/<name>.usd)")
    ap.add_argument("--image", help="a drawing (PNG/BMP): black strokes are trenches, blue and red strokes "
                                    "pipes (laid if drawn along inside a trench, crossing if drawn across)")
    ap.add_argument("--path", help='without a drawing: centre line as JSON, e.g. "[[0,0],[6,0],[6,4]]"')
    ap.add_argument("--simready", default=SIMREADY,
                    help="NVIDIA SimReady props folder for the kit (pallet, jerricans, pails, drum, IBC); skipped if missing")
    ap.add_argument("--timing", action="store_true", help="print how long each stage takes")
    ap.add_argument("--plan-only", action="store_true",
                    help="only plan the site and write plan.json (seconds, no USD), for debug_plan.py")
    for section, opts in OPTIONS.items():
        g = ap.add_argument_group(section)
        for name, typ, default, rng, help_ in opts:
            kw = {"type": int if rng and isinstance(rng, list) and isinstance(rng[0], int) else typ,
                  "default": default, "help": help_}
            if isinstance(rng, list):
                kw["choices"] = rng
            g.add_argument(f"--{name}", **kw)
    return ap


def finish(args):
    """Fill in the defaults that follow from the preset and shape."""
    pw, pd = PRESETS[args.preset]
    args.width = args.width if args.width is not None else pw
    args.depth = args.depth if args.depth is not None else pd
    args.shape = args.shape or ("vditch" if args.preset == "vditch" else "trench")
    args.spoil = args.spoil or ("none" if args.shape == "vditch" else "auto")
    args.lip_round = args.lip_round if args.lip_round is not None else (0.3 if args.shape == "vditch" else 0.15)
    return args
