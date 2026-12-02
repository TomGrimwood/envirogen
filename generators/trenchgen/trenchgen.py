"""trenchgen: build a construction-site trench USD from a drawing, then open it in Isaac Sim.

    uv run trenchgen build examples/sketch2.png [--mess 0.8 --seed 3 ...] [--open] [--preview [--pt]] [--survey]
    uv run trenchgen gui [examples/sketch2.png]     # the site plan redraws as you change options
    uv run trenchgen open out/<words>/sketch2.usd
    uv run trenchgen preview out/<words>/sketch2.usd [--pt]
    uv run trenchgen survey out/<words>/sketch2.usd [--minutes 5]   # a surveyor walking it (survey.py)

The build runs make_trench.py in headless Blender (TRENCHGEN_BLENDER, default ~/apps/blender/blender);
open and preview use Isaac Sim (TRENCHGEN_ISAAC, default ~/isaac-sim-6-2); survey runs strider's behaviour
baking in it and fits the R12i with strider (TRENCHGEN_STRIDER, default ~/code/strider, and SIMTOOLS, default
envirogen's config `simtools`).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess

from envirogen import config
from envirogen.tools import isaac
import sys
import threading
import time
from pathlib import Path

import options

HERE = Path(__file__).resolve().parent
BLENDER = Path(os.environ.get("TRENCHGEN_BLENDER", Path.home() / "apps/blender/blender"))
ENVIROGEN = Path(__import__("envirogen").__file__).resolve().parents[1]   # for Blender's Python
ISAAC = Path(os.environ.get("TRENCHGEN_ISAAC", Path.home() / "isaac-sim-6-2"))
# extension folders for Isaac (omni.kit.environment.core lives here: it adds the ClearSky on open)
STRIDER = Path(os.environ.get("TRENCHGEN_STRIDER", Path.home() / "code/strider"))
#: NVIDIA's human motion library, copied onto the data drive (strider.behavior.fetch_motion_library).
MOTION_LIBRARY = os.environ.get(
    "STRIDER_MOTION_LIBRARY", "/opt/omniverse/data/behavior/MotionLibrary/Human/HumanMotionLibrary.usd")
SIMTOOLS = Path(os.environ.get("SIMTOOLS") or config.path("simtools"))
#: What the survey's steps print that is worth showing (the rest goes to survey.log).
SURVEY_SHOWN = ("survey", "walk:", "clear sky", "cloudy sky", "overcast sky", "Traceback", "Error", "FAILED", "/")
EXT_FOLDERS = [Path(p) for p in os.environ.get("TRENCHGEN_EXTS", str(Path.home() / "code/general-exts/exts")).split(":")]
LOG_LINE = 13               # pixels a line of the log takes, to size its box
BUILD_STAGES = 28            # STAGE lines a full build prints: progress is how many have gone by
SHOWN = ("STAGE", "TRENCH", "BAKE on", "Traceback", "Error", "make_trench.py:")
PLAN_DEBOUNCE = 0.15         # s after the last edit (a stroke let go, a slider moved) before the full plan
# while drawing (or dragging a slider) the plan is redrawn as a draft: the runs and spoil without the
# site props (about a third quicker), on its own worker so a full plan never holds it up
DRAFT_ARGS = ["--props", "none"]
# drawing tools: colour (what plan.classify reads), default brush radius (px), and the colour of a pipe
# painted down the middle of the same stroke (a trench with a pipe laid in it from one stroke) or None
TOOLS = {"Trench": ((0, 0, 0), 7, None), "Trench + blue": ((0, 0, 0), 7, (0, 0, 255)),
         "Trench + red": ((0, 0, 0), 7, (255, 0, 0)), "Blue pipe": ((0, 0, 255), 2, None),
         "Red pipe": ((255, 0, 0), 2, None), "Eraser": ((255, 255, 255), 12, None)}
PIPE_CORE = 2                # px: the radius of a pipe painted down a trench stroke (at most a third of it)
CANVAS_PX = (1200, 800)      # a new drawing: 60 x 40 m at the default 0.05 m per pixel
PLAN_VIEW = 640              # the site plan's width on screen (px) until its panel has a size
RETIRE_FRAMES = 3            # frames a replaced canvas texture is kept before it is deleted
UNDO = 30


#: Every build, survey, preview and new drawing is written under a time of its own, so nothing a
#: capture or a viewer is reading from is ever written over: <name>_<STAMP>.
STAMP = "%Y-%m-%d_%H-%M-%S"
STAMPED = re.compile(r"_\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d$")


def stamp() -> str:
    return time.strftime(STAMP)


def name_of(drawing) -> str:
    """What a drawing's builds are called: its name, less any time stamped on it."""
    return STAMPED.sub("", Path(drawing).stem) if drawing else "Trench"


def fresh(path: Path) -> Path:
    """`path`, or with _2, _3 ... added when something is there already (two in one second)."""
    found, k = path, 1
    while found.exists():
        k += 1
        found = path.with_name(f"{path.name}_{k}")
    return found


ADJECTIVES = ("funky", "sleepy", "brave", "dusty", "jolly", "rusty", "muddy", "lucky", "grumpy", "fuzzy", "sneaky",
             "bouncy", "salty", "zesty", "wobbly", "plucky", "breezy", "cheeky", "crispy", "dizzy", "gentle",
             "mellow", "nimble", "quirky", "rowdy", "snappy", "spicy", "sturdy", "tidy", "witty", "zippy", "gritty",
             "agile", "amber", "ancient", "arctic", "bashful", "bold", "bright", "brisk", "bubbly", "busy", "calm",
             "chilly", "chirpy", "chunky", "clever", "cloudy", "clumsy", "cosy", "crafty", "cranky", "curly",
             "daring", "dapper", "dreamy", "eager", "early", "fancy", "fearless", "feisty", "fiery", "fluffy",
             "flying", "frosty", "frisky", "gallant", "giddy", "glad", "gleaming", "golden", "goofy", "grand",
             "happy", "hardy", "hasty", "hazy", "hearty", "hefty", "helpful", "hungry", "icy", "jazzy", "jumpy",
             "keen", "kind", "knobbly", "lanky", "lazy", "leafy", "lively", "lofty", "loud", "loyal", "lumpy",
             "merry", "mighty", "misty", "modest", "moody", "nifty", "noble", "nosy", "odd", "peppy", "perky",
             "pesky", "polite", "proud", "puffy", "quick", "quiet", "rapid", "rugged", "rustic", "sandy", "scruffy",
             "shaggy", "shiny", "shy", "silly", "sly", "smiley", "smoky", "snowy", "snug", "soggy", "speedy",
             "spiky", "spotty", "spry", "squeaky", "starry", "steady", "stormy", "sunny", "swift", "tangy", "tawny",
             "thrifty", "tiny", "toasty", "tough", "trusty", "tubby", "twisty", "upbeat", "vivid", "wacky", "warm",
             "wavy", "wild", "windy", "wiry", "wise", "woolly", "zany", "chipper", "dandy", "fizzy", "gusty",
             "humble", "jaunty", "mossy")
ANIMALS = ("lizard", "otter", "badger", "gecko", "heron", "walrus", "wombat", "ferret", "kiwi", "tuatara", "weka",
          "kea", "pukeko", "possum", "beaver", "moose", "lemur", "panda", "yak", "llama", "newt", "toad", "puffin",
          "marmot", "magpie", "stoat", "hedgehog", "penguin", "octopus", "narwhal", "dingo", "koala", "alpaca",
          "antelope", "armadillo", "baboon", "bat", "bison", "boar", "buffalo", "camel", "caribou", "cat", "cheetah",
          "chicken", "chinchilla", "chipmunk", "cobra", "condor", "cougar", "cow", "coyote", "crab", "crane", "crow",
          "deer", "dodo", "dog", "dolphin", "donkey", "dove", "duck", "eagle", "eel", "elk", "emu", "falcon",
          "finch", "flamingo", "fox", "frog", "gazelle", "gerbil", "gibbon", "giraffe", "gnu", "goat", "goose",
          "gopher", "gorilla", "grouse", "gull", "hamster", "hare", "hawk", "hippo", "hornet", "horse", "hyena",
          "ibis", "iguana", "impala", "jackal", "jaguar", "jay", "kangaroo", "kingfisher", "kitten", "lark",
          "leopard", "lion", "lobster", "lynx", "macaw", "manatee", "meerkat", "mink", "mole", "mongoose", "monkey",
          "moth", "mouse", "mule", "ocelot", "okapi", "orca", "oriole", "osprey", "ostrich", "owl", "ox", "panther",
          "parrot", "pelican", "pheasant", "pig", "pigeon", "pony", "porcupine", "quail", "rabbit", "raccoon", "ram",
          "rat", "raven", "rhino", "robin", "salmon", "seal", "shark", "sheep", "shrew", "skunk", "sloth", "snail",
          "sparrow", "squid", "squirrel", "stork", "swan", "tapir", "tiger", "tortoise", "toucan", "trout", "turkey",
          "turtle", "viper", "vulture", "wallaby", "warthog", "weasel", "whale", "wolf", "wren", "zebra", "takahe",
          "kakapo", "tui", "morepork", "kereru")


def new_name(where: Path) -> str:
    """Two random words, like funky_lizard, that nothing in `where` is called yet."""
    import random
    for _ in range(1000):
        name = f"{random.choice(ADJECTIVES)}_{random.choice(ANIMALS)}"
        if not (where / name).exists():
            return name
    return fresh(where / name).name


def default_out(drawing):
    """A new build's USD: out/<two words>/<name>.usd (out/funky_lizard/drawn.usd), in a folder
    nothing else has written to."""
    out = HERE / "out"
    return out / new_name(out) / f"{name_of(drawing)}.usd"


def new_drawing() -> Path:
    """Where a drawing begun in the GUI is saved: examples/drawn_<now>.png."""
    return fresh(HERE / "examples" / f"drawn_{stamp()}.png")


def build(argv, out, on_line=print, on_start=None):
    """Run make_trench.py (argv: its options) to write `out`; the full log goes to build.log beside it.
    on_line gets the progress lines; on_start the process (to cancel). Returns the exit code."""
    out = Path(out).resolve()
    if out.parent.exists() and any(out.parent.iterdir()):
        on_line(f"build refused: {out.parent} has files in it already; builds go to a new folder each "
                "(leave the output empty for one)")
        return 2
    out.parent.mkdir(parents=True, exist_ok=True)
    argv = list(argv)
    if "--image" in argv:                                   # the drawing as it was, kept with the build
        k = argv.index("--image") + 1
        kept = out.parent / f"drawing{Path(argv[k]).suffix}"
        shutil.copyfile(argv[k], kept)
        argv[k] = str(kept)
    # --python-use-system-env so Blender's Python sees PYTHONPATH (envirogen); --python-exit-code so a
    # script error fails the build (without it Blender exits 0 and the build said "wrote ...").
    cmd = [str(BLENDER), "-b", "--factory-startup", "--python-use-system-env", "--python-exit-code", "1",
           "-P", str(HERE / "make_trench.py"), "--",
           "--out", str(out), "--timing", *argv]
    on_line(f"  writing {out}; Blender's full log: {out.parent / 'build.log'}")
    with open(out.parent / "build.log", "w") as log:
        # make_trench.py imports envirogen inside Blender's own Python
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(ENVIROGEN), os.environ.get("PYTHONPATH")])))
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        if on_start:
            on_start(proc)
        for line in proc.stdout:
            log.write(line)
            if line.startswith(SHOWN) or "Error" in line:
                on_line(line.rstrip()[:200])
        code = proc.wait()
    if code == 0:
        on_line(f"wrote {out}")
        on_line(f"  drawing the site plan: {out.parent / 'debug_plan.png'} ...")
        subprocess.run([sys.executable, str(HERE / "debug_plan.py"), str(out.parent)],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        on_line(f"build failed ({code}): see {out.parent / 'build.log'}")
    return code


def surveys_of(usd) -> list[Path]:
    """A build's survey folders, oldest first: survey/, survey_2/ ... in the build's folder."""
    usd = Path(usd)
    return sorted((p for p in usd.parent.glob("survey*") if p.is_dir()), key=lambda p: p.stat().st_mtime)


def survey_of(usd):
    """A build's newest survey scene (<name>_survey.usda in its newest survey folder), or where
    there would be one."""
    usd = Path(usd)
    done = [p / f"{usd.stem}_survey.usda" for p in surveys_of(usd)]
    done = [p for p in done if p.is_file()]
    return done[-1] if done else usd.parent / "survey" / f"{usd.stem}_survey.usda"


def survey(usd, minutes=5.0, on_line=print, on_start=None):
    """A surveyor walking the build with an R12i: survey.py bakes his walk in Isaac Sim (strider.behavior),
    then strider's fit_scene.py puts the R12i in his hand and fit.weather a sky. Writes
    a new folder in the build's, survey/ (survey_2/ ... after the first): <name>_survey.usda (it takes the build in by a
    relative path), its log in survey.log. Returns the exit code.
    Which sensors the pole carries is not chosen here: strider fits them when it renders."""
    usd = Path(usd).resolve()
    folder = fresh(usd.parent / "survey")
    folder.mkdir(parents=True)
    scene = folder / f"{usd.stem}_survey.usda"
    strider = os.pathsep.join(str(STRIDER / "exts" / e) for e in ("strider.schema", "strider.sensors", "strider.anim.retarget"))
    kit_env = dict(os.environ, PXR_USDC_EMIT_DEPRECATION_WARNINGS="0", PYTHONPATH=str(SIMTOOLS),
                   STRIDER_MOTION_LIBRARY=MOTION_LIBRARY)
    uv_env = dict(os.environ, PXR_USDC_EMIT_DEPRECATION_WARNINGS="0", PYTHONPATH=strider + os.pathsep + str(SIMTOOLS))
    uv_env.pop("VIRTUAL_ENV", None)                            # strider's own environment, not trenchgen's
    in_strider = ["uv", "run", "-q", "--project", str(STRIDER), "python"]
    steps = [
        ("starting Isaac Sim (headless) to bake his walk: navmesh, route, the walk itself",
         [sys.executable, "-m", "simtools.quiet", str(ISAAC / "python.sh"), str(HERE / "survey.py"), str(usd),
          "--minutes", str(minutes), "--strider", str(STRIDER), "--into", str(folder)], kit_env),
        ("fitting the R12i pole in his hand (strider's fit_scene.py; strider picks its sensors when it renders)",
         [*in_strider, str(STRIDER / "exts/strider.sensors/tools/fit_scene.py"), str(scene), "--follow"], uv_env),
        ("setting a clear sky at 10:00 (strider's fit.weather)",
         [*in_strider, "-c", "import strider.schema; from strider.sensors import fit; "
          f"print(fit.weather({str(scene)!r}, 'clear', time=10.0))"], uv_env),
    ]  # fmt: skip
    code = 0
    on_line(f"  log: {folder / 'survey.log'}")
    with open(folder / "survey.log", "w") as log:
        for number, (what, cmd, env) in enumerate(steps, 1):
            on_line(f"--- survey {number}/{len(steps)}: {what} ...")
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, cwd=STRIDER)
            if on_start:
                on_start(proc)
            for line in proc.stdout:
                log.write(line)
                if line.lstrip().startswith(SURVEY_SHOWN):
                    on_line(line.rstrip()[:200])
            code = proc.wait()
            if code:
                break
    if code == 0:                                           # the plan sheet again, with his route on it
        subprocess.run([sys.executable, str(HERE / "debug_plan.py"), str(usd.parent), str(folder)],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if code == 0:
        on_line(f"wrote {scene}  (the site with Steve walking it: open this)")
        on_line(f"  his walk: {folder / 'survey_walk.usd'}; live, for the Behavior Director: {folder / 'survey_live.usda'}")
    else:
        on_line(f"survey failed ({code}): see {folder / 'survey.log'}")
    return code


def open_in_isaac(usd, sky=True):
    """Isaac Sim, in the background, with the stage open (and ClearSky added, unless sky is False: a survey
    scene brings its own). envirogen's."""
    isaac.open_in_isaac(usd, sky="clear" if sky else "", ext_folders=[d for d in EXT_FOLDERS if d.is_dir()])


def preview(usd, extra=(), on_line=print):
    """Render the asset's preview cameras (envirogen's preview in Isaac, with an afternoon sky); one
    render at a time. Another build's cameras for A/B shots (--cameras) are not supported."""
    extra = list(extra)
    if "--cameras" in extra:
        on_line("preview: --cameras (another build's cameras) is not supported by envirogen's preview")
        return 2
    pt = "--pt" in extra
    out = None
    if "--out" in extra:
        out = extra[extra.index("--out") + 1]
    else:                                                   # a folder of its own each time
        out = str(fresh(Path(usd).parent / f"{'preview_pt' if pt else 'preview'}_{stamp()}"))
    return isaac.preview(usd, pt=pt, sky="default", out=out, extra=["--iso", "200", "--mode", "RaytracedLighting"])


def plan_args(argv, out="plan.usd"):
    """make_trench's options (argv) parsed, with the preset-derived defaults filled in."""
    return options.finish(options.parser().parse_args(["--out", str(out), *argv]))


def write_plan(argv, out):
    """plan.json, heap.npy and debug_plan.png beside `out`, without Blender."""
    import json

    import numpy as np

    import debug_plan
    import layout
    out.parent.mkdir(parents=True, exist_ok=True)
    P = layout.site_plan(plan_args(argv, out))
    heap = P.pop("heap")
    (out.parent / "plan.json").write_text(json.dumps(P))
    np.save(out.parent / "heap.npy", heap)
    debug_plan.sheet(P, heap).save(out.parent / "debug_plan.png")
    print(out.parent / "debug_plan.png")


def live_plan(argv, img, box, draft=False, view=None, survey=None):
    """The site plan panel for these options and drawing (RGBA uint8, top row first, or None), fitted
    in box (w, h) px, without Blender: (RGBA uint8 array, a status line, the view it shows (lo, hi) m).
    draft: runs and spoil only; view: show at least this much (a draft keeps the full plan's framing);
    survey: survey.json's route to draw over it."""
    import time

    import numpy as np

    import debug_plan
    import layout
    t = time.perf_counter()
    try:
        P = layout.site_plan(plan_args(argv + (DRAFT_ARGS if draft else [])),
                             None if img is None else img[::-1].astype(np.float32) / 255)
    except SystemExit as e:                                # nothing to plan (no trench strokes yet)
        return None, str(e), None
    t_plan = time.perf_counter() - t
    if survey:
        P["survey"] = survey
    im = debug_plan.site_panel(P, P["heap"], box[0], height=box[1], view=view, labels=False, fill=True)
    v = P["volumes"]
    return (np.asarray(im.convert("RGBA")),
            f"{'draft' if draft else 'plan'} {t_plan * 1000:.0f} ms + draw {(time.perf_counter() - t - t_plan) * 1000:.0f} ms   "
            f"{len(P['runs'])} runs, dug {v['dug']:.0f} m3, spoil {v['spoil']:.0f} m3", im.info["view"])


# --- GUI -----------------------------------------------------------------------------------

def open_last(out):
    """The last build in Isaac Sim: its survey scene when there is one at least as new as the build."""
    walked = survey_of(out)
    if walked.exists() and Path(out).exists() and walked.stat().st_mtime >= Path(out).stat().st_mtime:
        return open_in_isaac(walked, sky=False)
    return open_in_isaac(out)


def gui(drawing=None):
    import multiprocessing
    import queue
    import time
    from concurrent.futures import ProcessPoolExecutor

    import dearpygui.dearpygui as dpg
    import numpy as np
    from PIL import Image

    dpg.create_context()
    # edit: bumped by every change; shown: (edit, full?) of the plan on screen
    state = {"proc": None, "dirty_at": None, "edit": 0, "shown": (-1, False),
             "planning": {False: None, True: None}}
    auto = {}                                              # options whose default follows the preset
    todo = queue.Queue()                                   # work for the GUI thread (made in others)
    # plans run in their own processes, so painting and sliders never wait on them: drafts in one,
    # full plans in the other
    planners = {full: ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) for full in (False, True)}
    for pl in planners.values():
        pl.submit(plan_args, [])                           # warm up: imports done before the first plan

    def changed(*_):
        state["dirty_at"] = time.time()
        state["edit"] += 1
        state["survey"] = None                             # his route was walked on the build, not this

    def replan(full=True):
        """The site plan of the current options and canvas (full, or a draft), drawn on the right when
        it is ready."""
        if state["planning"][full] is not None:            # one of each at a time: the next waits
            if full:
                state["dirty_at"] = time.time()
            return
        drawing = dpg.get_value("drawing").strip()
        argv = (["--image", drawing] if drawing else []) + options.to_argv(values())
        img = canvas["img"] if drawing or canvas["undo"] else None   # a fresh canvas counts once drawn on
        if full:
            dpg.set_value("plan_status", "planning...")
        w, h = dpg.get_item_rect_size("plan_panel")
        box = (int(w) - 16, int(h) - 40) if w > 200 and h > 200 else (PLAN_VIEW, PLAN_VIEW)
        edit = state["edit"]
        job = planners[full].submit(live_plan, argv, None if img is None else img.copy(), box, not full,
                                    None if full else state.get("view"), state.get("survey") if full else None)
        state["planning"][full] = job
        job.add_done_callback(lambda f: todo.put(("plan", (f, edit, full))))

    def show(job, edit, full):
        state["planning"][full] = None
        if (edit, full) < state["shown"]:                  # older than what is up, or a draft of it
            return
        try:
            im, msg, view = job.result()
        except Exception as e:                             # a bad option: say so, keep the last plan
            dpg.set_value("plan_status", f"plan failed: {e}")
            return
        state["shown"] = (edit, full)
        if full and view is not None:
            state["view"] = view
        dpg.set_value("plan_status", msg)
        if im is None:
            return
        data = (im.astype(np.float32) / 255).ravel()
        if dpg.does_item_exist("plan_img"):
            dpg.delete_item("plan_img")
        if dpg.does_item_exist("plan_tex"):
            dpg.delete_item("plan_tex")
        dpg.add_static_texture(im.shape[1], im.shape[0], data, tag="plan_tex", parent="textures")
        dpg.add_image("plan_tex", tag="plan_img", parent="plan_panel")
        state["plan_size"] = (im.shape[1], im.shape[0])
        fit("plan_img", "plan_panel", *state["plan_size"], pad=(16, 40))

    def log(line):
        lines = (dpg.get_value("log") + "\n" + line).splitlines()[-400:]
        dpg.set_value("log", "\n".join(lines))
        dpg.configure_item("log", height=max(200, LOG_LINE * (len(lines) + 2)))
        dpg.set_y_scroll("log_window", -1.0)  # -1: the bottom
        if line.startswith("STAGE"):
            state["stages"] = state.get("stages", 0) + 1
            dpg.set_value("progress", min(state["stages"] / BUILD_STAGES, 1.0))
            dpg.configure_item("progress", overlay=f"{state.get('step', '')}: {line.split()[1]}")
            state["stage_shown"] = True
        elif line.startswith("--- survey"):
            state["step"] = state.get("step", "").split(" — ")[0] + " — " + line[4:].split(":")[0]

    def values():
        v = {}
        for section in options.OPTIONS.values():
            for name, typ, default, rng, _ in section:
                if name in auto and dpg.get_value(f"auto_{name}"):
                    continue
                x = dpg.get_value(f"opt_{name}")
                v[name] = int(x) if isinstance(rng, list) and isinstance(rng[0], int) else x
        return v

    def set_drawing(path, load=True):
        dpg.set_value("drawing", path)
        if load:
            canvas_load(path)
        changed()

    # the drawing canvas: an RGBA array, shown fitted to the panel; strokes stamped as discs
    canvas = {"img": None, "tex": None, "last": None, "core": None, "undo": [], "moved": False, "fit": 1.0, "retire": []}

    def canvas_load(path):
        if path and Path(path).is_file():
            canvas["img"] = np.array(Image.open(path).convert("RGBA"))
            p = Path(path).resolve()                       # edits go to a copy under its own time; the original is kept
            dpg.set_value("draw_path", str(p if STAMPED.search(p.stem) else fresh(p.with_name(f"{name_of(p)}_{stamp()}.png"))))
        else:
            canvas["img"] = np.full((*CANVAS_PX[::-1], 4), 255, np.uint8)
        canvas["undo"].clear()
        canvas_show()

    def canvas_show():
        """Show canvas["img"]: into the texture it has, or a new one if its size changed."""
        h, w = canvas["img"].shape[:2]
        if canvas["tex"] is not None and canvas["tex"].shape[:2] == (h, w):
            canvas["tex"][:] = canvas["img"] / 255
            return
        # a raw texture shows this buffer as it is: strokes write into it, nothing is copied per frame.
        # Callbacks run off the render thread, so the old texture (and its buffer) is only dropped
        # by the main loop once frames have moved on to the new one.
        old = (canvas.get("tex_tag"), canvas["tex"])
        canvas["tex_tag"] = dpg.generate_uuid()
        canvas["tex"] = canvas["img"].astype(np.float32) / 255
        dpg.add_raw_texture(w, h, canvas["tex"], format=dpg.mvFormat_Float_rgba, tag=canvas["tex_tag"], parent="textures")
        if dpg.does_item_exist("canvas_img"):
            dpg.configure_item("canvas_img", texture_tag=canvas["tex_tag"])
        else:
            dpg.add_image(canvas["tex_tag"], tag="canvas_img", parent="canvas_panel")
        if old[0] is not None:
            canvas["retire"].append((dpg.get_frame_count() + RETIRE_FRAMES, *old))
        state["panes"] = None                              # fit it on the next frame

    def retire_textures():
        while canvas["retire"] and canvas["retire"][0][0] <= dpg.get_frame_count():
            _, tag, _buf = canvas["retire"].pop(0)
            dpg.delete_item(tag)

    def canvas_fill_pane():
        """Grow the canvas with white, equally on both sides (its middle, the site's origin, stays put),
        to the shape of its pane, so it fills it. A drawing that was opened is saved grown (to its _edit
        copy, as edits are): its size is the room the plan gives the spoil."""
        pw, ph = dpg.get_item_rect_size("canvas_panel")
        pw, ph = pw - 16, ph - 16
        if canvas["img"] is None or canvas["last"] is not None or pw < 50 or ph < 50:
            return False
        h, w = canvas["img"].shape[:2]
        rows = max(int(np.ceil(w * ph / pw)) - h, 0)
        cols = max(int(np.ceil(h * pw / ph)) - w, 0)
        rows, cols = rows + rows % 2, cols + cols % 2      # even: the middle stays on the same pixel edge
        if rows >= 4:                                      # (a few pixels short: near enough)
            widths = ((rows // 2, rows // 2), (0, 0), (0, 0))
        elif cols >= 4:
            widths = ((0, 0), (cols // 2, cols // 2), (0, 0))
        else:
            return False
        grow = lambda a: np.pad(a, widths, constant_values=255)
        canvas["img"] = grow(canvas["img"])
        canvas["undo"] = [grow(a) for a in canvas["undo"]]
        canvas_show()
        if dpg.get_value("drawing").strip():
            canvas_saved()
        return True

    def canvas_clear():
        canvas["undo"] = (canvas["undo"] + [canvas["img"].copy()])[-UNDO:]
        canvas["img"][:] = 255
        canvas["tex"][:] = 1.0
        canvas_saved()

    def fit(item, panel, w, h, pad=(16, 16)):
        """Show an image item of w x h px as large as it fits in its panel; returns the scale."""
        pw, ph = dpg.get_item_rect_size(panel)
        k = max(min((pw - pad[0]) / w, (ph - pad[1]) / h), 0.05)
        dpg.configure_item(item, width=round(w * k), height=round(h * k))
        return k

    def panes():
        """Canvas and plan side by side on the right, each half its width and the full height (portrait
        panes); refit when the window changes."""
        left = dpg.get_item_pos("canvas_panel")[0]
        size = (dpg.get_viewport_client_width(), dpg.get_viewport_client_height(), left)
        if state.get("panes") != size:
            state["panes"] = size
            dpg.configure_item("canvas_panel", width=max((size[0] - left - 24) // 2, 100))
            state["refit"] = 2                             # once the panels have taken their new sizes
            return
        if not state.get("refit"):
            return
        state["refit"] -= 1
        if state["refit"]:
            return
        if canvas["img"] is not None:
            if canvas_fill_pane():
                state["refit"] = 2                         # once its new texture is up
                return
            canvas["fit"] = fit("canvas_img", "canvas_panel", canvas["img"].shape[1], canvas["img"].shape[0])
        if dpg.does_item_exist("plan_img"):
            fit("plan_img", "plan_panel", *state["plan_size"], pad=(16, 40))
            changed()                                      # and drawn again at the new size

    def canvas_undo():
        if canvas["undo"]:
            canvas["img"] = canvas["undo"].pop()
            canvas["tex"][:] = canvas["img"] / 255
            canvas_saved()

    def stamp(p0, p1):
        img, tex = canvas["img"], canvas["tex"]
        h, w = img.shape[:2]
        col, _, pipe = TOOLS[dpg.get_value("tool")]
        r = dpg.get_value("brush")
        core = canvas["core"]                              # this stroke's pipe: its own trench never covers it
        steps = max(1, int(np.hypot(*(p1 - p0)) / max((min(r, PIPE_CORE) if pipe else r) * 0.5, 0.5)))

        def dab(c, r, col, keep=None):
            x0, x1 = max(int(c[0] - r), 0), min(int(c[0] + r) + 1, w)
            y0, y1 = max(int(c[1] - r), 0), min(int(c[1] + r) + 1, h)
            if x1 <= x0 or y1 <= y0:
                return
            yy, xx = np.ogrid[y0:y1, x0:x1]
            disc = (xx - c[0]) ** 2 + (yy - c[1]) ** 2 <= r * r
            if keep is not None:
                disc &= ~keep[y0:y1, x0:x1]
            img[y0:y1, x0:x1][disc] = (*col, 255)
            tex[y0:y1, x0:x1][disc] = (*(v / 255 for v in col), 1.0)
            return y0, y1, x0, x1, disc

        for c in p0 + (p1 - p0) * np.linspace(0, 1, steps + 1)[:, None]:
            dab(c, r, col, core if pipe else None)
            if pipe and (d := dab(c, max(1, min(PIPE_CORE, round(r / 3))), pipe)):
                y0, y1, x0, x1, disc = d
                core[y0:y1, x0:x1] |= disc
        canvas["moved"] = True

    def canvas_saved():
        path = dpg.get_value("draw_path").strip()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(canvas["img"]).save(path)
        if dpg.get_value("drawing") != path:
            set_drawing(path, load=False)
        else:
            changed()

    def canvas_mouse():
        """Paint while the left button is held over the canvas; save and re-plan when it lets go."""
        if canvas["img"] is None or not dpg.does_item_exist("canvas_img"):
            return
        down = dpg.is_mouse_button_down(dpg.mvMouseButton_Left)
        if down and (canvas["last"] is not None or dpg.is_item_hovered("canvas_img")):
            p = (np.array(dpg.get_mouse_pos(local=False)) - np.array(dpg.get_item_rect_min("canvas_img"))) / canvas["fit"]
            if canvas["last"] is None:
                canvas["undo"] = (canvas["undo"] + [canvas["img"].copy()])[-UNDO:]
                canvas["core"] = np.zeros(canvas["img"].shape[:2], bool)
            stamp(canvas["last"] if canvas["last"] is not None else p, p)
            state["edit"] += 1
            canvas["last"] = p
        elif not down and canvas["last"] is not None:
            canvas["last"] = None
            canvas_saved()

    def run():
        if state["proc"] is not None:
            return
        drawing, out = dpg.get_value("drawing").strip(), dpg.get_value("out").strip()
        out = out or str(default_out(drawing))             # empty: a new folder of its own
        state["last"] = out
        argv = (["--image", drawing] if drawing else []) + options.to_argv(values())
        state["stages"] = 0
        steps = ["Building the trench in Blender"]
        if dpg.get_value("do_preview"):
            steps.append("Rendering previews")
        if dpg.get_value("do_survey"):
            steps.append(f"Walking a surveyor round it, about {dpg.get_value('survey_minutes'):g} min of walk")
        if dpg.get_value("do_open"):
            steps.append("Opening it in Isaac Sim")
        dpg.set_value("log", "")
        log(f"Building {Path(out).name} into {Path(out).parent}\nblender " + " ".join(argv))
        dpg.set_value("progress", 0.0)
        began = time.time()
        state["step"] = ""

        def step(name):
            """Say which step is starting: in the log, and on the progress bar with a clock."""
            number = steps.index(name) + 1
            state["step"] = f"Step {number}/{len(steps)}: {name}"
            state["step_at"] = time.time()
            dpg.set_value("progress", 0.0 if number == 1 else (number - 1) / len(steps))
            log(f"\n=== {state['step']} ===")

        def tick():
            # A clock on the bar, so a long quiet step still shows it is going.
            while state.get("running"):
                if state.get("step") and not state.get("stage_shown"):
                    m, sec = divmod(int(time.time() - state["step_at"]), 60)
                    dpg.configure_item("progress", overlay=f"{state['step']} ... {m}:{sec:02d}")
                state["stage_shown"] = False
                time.sleep(1.0)

        state["running"] = True
        threading.Thread(target=tick, daemon=True).start()

        def work():
            code = 1
            try:
                step(steps[0])
                code = build(argv, out, log, lambda p: state.update(proc=p))
                if code == 0 and dpg.get_value("do_preview"):
                    step("Rendering previews")
                    preview(out, ["--pt"] if dpg.get_value("do_pt") else [], log)
                walked = False
                if code == 0 and dpg.get_value("do_survey"):
                    step(next(n for n in steps if n.startswith("Walking")))
                    walked = survey(out, dpg.get_value("survey_minutes"), log, lambda p: state.update(proc=p)) == 0
                    if walked:                             # his route on the site plan, till the next edit
                        state["survey"] = json.loads((survey_of(out).parent / "survey.json").read_text())
                        state["edit"] += 1
                        state["dirty_at"] = time.time()
                if code == 0 and dpg.get_value("do_open"):
                    step("Opening it in Isaac Sim")
                    opened = survey_of(out) if walked else out
                    log(f"  launching Isaac Sim with {opened} (it opens in its own window, in a minute or so)")
                    open_in_isaac(opened, sky=not walked)
                m, sec = divmod(int(time.time() - began), 60)
                result = "done" if code == 0 else "failed"
                log(f"\n=== {result} in {m}:{sec:02d} ===")
                if code == 0:
                    log(f"  site: {out}")
                    if walked:
                        log(f"  survey: {survey_of(out)}")
                    log(f"  folder: {Path(out).parent}")
            finally:
                state["proc"] = None
                state["step"] = ""
                state["running"] = False
                dpg.set_value("progress", 1.0)
                dpg.configure_item("progress", overlay="done" if code == 0 else "failed")
        threading.Thread(target=work, daemon=True).start()

    def cancel():
        if state["proc"] is not None:
            state["proc"].terminate()
            log("cancelled")

    with dpg.file_dialog(directory_selector=False, show=False, tag="pick", width=700, height=450,
                         default_path=str(HERE / "examples"),
                         callback=lambda s, a: set_drawing(a["file_path_name"])):
        dpg.add_file_extension("Drawings (*.png *.bmp){.png,.bmp}")
        dpg.add_file_extension(".*")

    dpg.add_texture_registry(tag="textures")
    with dpg.window(tag="main"), dpg.group(horizontal=True):
        left = dpg.add_child_window(width=520, border=False)
        with dpg.group(tag="right"):
            with dpg.group(horizontal=True):
                dpg.add_radio_button(list(TOOLS), tag="tool", horizontal=True, default_value=next(iter(TOOLS)),
                                     callback=lambda s, a: dpg.set_value("brush", TOOLS[a][1]))
                dpg.add_slider_int(tag="brush", label="brush", min_value=1, max_value=40, width=120,
                                   default_value=next(iter(TOOLS.values()))[1])
                dpg.add_button(label="Undo", callback=lambda: canvas_undo())
                dpg.add_button(label="Clear", callback=lambda: canvas_clear())
                dpg.add_input_text(tag="draw_path", width=-1, default_value=str(new_drawing()),
                                   label="saved to")
                with dpg.tooltip("tool"):
                    dpg.add_text("black: trenches; blue / red: pipes (along a trench: laid in it, across: an "
                                 "existing service);\nTrench + pipe: a trench with a pipe laid down its middle, "
                                 "in one stroke")
            with dpg.group(horizontal=True):                # drawing and plan side by side, each full height
                dpg.add_child_window(tag="canvas_panel", width=400, height=-1, border=True, no_scrollbar=True)
                with dpg.child_window(tag="plan_panel", width=-1, height=-1, border=True, no_scrollbar=True):
                    dpg.add_text("change an option or draw to see the site plan", tag="plan_status")
    with dpg.group(parent=left):
        with dpg.group(horizontal=True):
            dpg.add_input_text(tag="drawing", hint="drawing (PNG/BMP); empty: a straight run", width=480,
                               callback=lambda s, a: set_drawing(a), on_enter=True)
            dpg.add_button(label="Browse...", callback=lambda: dpg.show_item("pick"))
        dpg.add_input_text(tag="out", default_value="", width=480, label="output USD",
                           hint="empty: a new folder, out/<name>_<now>/")
        for section, opts in options.OPTIONS.items():
            with dpg.collapsing_header(label=section, default_open=section in ("Drawing", "Site")):
                for name, typ, default, rng, help_ in opts:
                    with dpg.group(horizontal=True):
                        tag = f"opt_{name}"
                        if isinstance(rng, list):
                            items = [str(r) for r in rng]
                            dpg.add_combo(items, tag=tag, label=name, width=200,
                                          default_value=str(default if default is not None else rng[0]))
                        elif typ is float:
                            lo, hi = rng
                            dpg.add_slider_float(tag=tag, label=name, min_value=lo, max_value=hi, width=300,
                                                 default_value=default if default is not None else (lo + hi) / 2)
                        elif typ is int:
                            lo, hi = rng
                            dpg.add_slider_int(tag=tag, label=name, min_value=lo, max_value=hi, width=300,
                                               default_value=default)
                        else:
                            dpg.add_input_text(tag=tag, label=name, width=300, default_value=default)
                        dpg.set_item_callback(tag, changed)
                        if default is None:
                            auto[name] = True
                            dpg.add_checkbox(tag=f"auto_{name}", label="auto", default_value=True, callback=changed)
                    with dpg.tooltip(tag):
                        dpg.add_text(help_)
        dpg.add_separator()
        with dpg.group(horizontal=True):
            dpg.add_checkbox(tag="do_open", label="open in Isaac Sim when built", default_value=True)
            dpg.add_checkbox(tag="do_preview", label="render previews")
            dpg.add_checkbox(tag="do_pt", label="path traced")
        with dpg.group(horizontal=True):
            dpg.add_checkbox(tag="do_survey", label="surveyor with an R12i")
            dpg.add_slider_float(tag="survey_minutes", label="minutes", min_value=1.0, max_value=15.0,
                                 default_value=5.0, width=160, format="%.0f")
        with dpg.tooltip("do_survey"):
            dpg.add_text("survey.py, after the build: Steve walks round the piles (stopping at two ends), over the\n"
                         "walkways and over a plate bridge (stopping halfway) with an R12i, written in survey/ in the build's folder.\n"
                         "His route is drawn on the site plan (and debug_plan.png) till you next change something.")
        with dpg.tooltip("survey_minutes"):
            dpg.add_text("How long his walk may run, stops included (each about 14 s). The piles and the plate bridge\n"
                         "are always visited; walkways are added, nearest first, while there is time left.")
        with dpg.group(horizontal=True):
            dpg.add_button(label="Build", width=120, callback=run)
            dpg.add_button(label="Cancel", width=120, callback=cancel)
            dpg.add_button(label="Open last in Isaac Sim", callback=lambda: state.get("last") and open_last(state["last"]))
        dpg.add_progress_bar(tag="progress", width=-1, overlay="")
        # The log in a panel that scrolls: the text box grows with it (still selectable, to copy),
        # and the panel follows the newest line.
        with dpg.child_window(tag="log_window", height=-1, border=False):
            dpg.add_input_text(tag="log", multiline=True, readonly=True, width=-1, height=200)

    dpg.create_viewport(title="trenchgen", width=1880, height=1000)
    dpg.setup_dearpygui()
    dpg.show_viewport()
    dpg.set_primary_window("main", True)
    if drawing:
        set_drawing(str(Path(drawing).resolve()))
    else:
        canvas_load(None)
        changed()
    while dpg.is_dearpygui_running():
        retire_textures()
        panes()
        canvas_mouse()
        drafting = state["planning"][False] is not None
        if canvas["last"] is not None and canvas["moved"] and not drafting:
            canvas["moved"] = False                        # mid-stroke: a draft as often as one finishes
            replan(full=False)
        elif state["dirty_at"] and not drafting and state["shown"][0] < state["edit"] and canvas["last"] is None:
            replan(full=False)                             # a slider moved: a draft now, the full plan when it settles
        if state["dirty_at"] and time.time() - state["dirty_at"] > PLAN_DEBOUNCE and canvas["last"] is None:
            state["dirty_at"] = None
            replan()
        while not todo.empty():
            what, arg = todo.get()
            if what == "plan":
                show(*arg)
        dpg.render_dearpygui_frame()
    if state["proc"] is not None:
        state["proc"].terminate()
    for pl in planners.values():
        pl.shutdown(wait=False, cancel_futures=True)
    dpg.destroy_context()


# --- CLI -----------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(prog="trenchgen", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", parents=[options.parser(add_help=False)], help="build a USD from a drawing")
    b.add_argument("drawing", nargs="?", help="the drawing (same as --image)")
    b.add_argument("--open", action="store_true", help="open the result in Isaac Sim")
    b.add_argument("--preview", action="store_true", help="render the preview cameras after")
    b.add_argument("--pt", action="store_true", help="previews path traced")
    b.add_argument("--cameras", help="previews from another build's cameras (A/B shots)")
    b.add_argument("--survey", action="store_true", help="then a surveyor walking it with an R12i (survey.py)")
    b.add_argument("--survey-minutes", type=float, default=5.0, help="about how long the surveyor walks")
    g = sub.add_parser("gui", help="sliders for every option, the site plan redrawn as you go, a Build button")
    g.add_argument("drawing", nargs="?")
    o = sub.add_parser("open", help="open a USD in Isaac Sim")
    o.add_argument("usd")
    p = sub.add_parser("preview", help="render a USD's preview cameras")
    p.add_argument("usd")
    p.add_argument("--pt", action="store_true")
    p.add_argument("--cameras")
    w = sub.add_parser("survey", help="a surveyor walking a built USD with an R12i (survey.py, with argos)")
    w.add_argument("usd")
    w.add_argument("--minutes", type=float, default=5.0)
    a = ap.parse_args(argv)

    if a.cmd == "gui":
        return gui(a.drawing)
    if a.cmd == "open":
        return open_in_isaac(a.usd)
    if a.cmd == "survey":
        return sys.exit(survey(a.usd, a.minutes))
    if a.cmd == "preview":
        return sys.exit(preview(a.usd, (["--pt"] if a.pt else []) + (["--cameras", a.cameras] if a.cameras else [])))
    drawing = a.drawing or a.image
    out = Path(a.out or default_out(drawing))
    argv = (["--image", drawing] if drawing else []) + (["--path", a.path] if a.path else [])
    argv += (["--simready", a.simready] if a.simready != options.SIMREADY else [])
    argv += options.to_argv({k.replace("_", "-"): v for k, v in vars(a).items()})
    if a.plan_only:
        return write_plan(argv, out)
    code = build(argv, out)
    if code:
        sys.exit(code)
    if a.preview:
        preview(out, (["--pt"] if a.pt else []) + (["--cameras", a.cameras] if a.cameras else []))
    walked = a.survey and survey(out, a.survey_minutes) == 0
    if a.open:
        open_in_isaac(survey_of(out) if walked else out, sky=not walked)


if __name__ == "__main__":
    main()
