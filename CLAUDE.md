# envirogen

Shared library for procedural USD environments (Isaac Sim / Omniverse). `README.md` says what each
module gives; `FRICTION.md` records what did not fit when real generators were moved onto it.

## Making a scene

Scenes and the photo lab live in their own repo, `../envirogen-scenes` (Bitbucket), which depends on
this one. Use the `scene` skill (`.claude/skills/scene/SKILL.md`): features in a `scenes/<name>.py`, build
(seconds), render with `envirogen preview` and Read the sheet before calling it done. Add missing
features to `envirogen/site.py` (Blender work in `envirogen/blender_site.py`), not one-off code.

## Where things are

- `envirogen/`: the library. `examples/`: scenes built only from it. `tests/`: pytest, no Isaac
  Sim or Blender needed.
- `generators/forestgen` (`uv run forestgen build`: a forest edge with its chapel, three seasons),
  `generators/trenchgen` (`uv run trenchgen build <drawing>`: a trench site from a drawing) and
  `generators/rangegen` (`uv run rangegen build`: sensor test ranges, an angle sphere, a firing
  range and an optics lab, each a USD scene and nothing beside it, what is where on record in it
  as UsdSemantics-labelled hidden quads for strider's `sensorrange` checks): the
  generators built on the library, members of its uv workspace (one lock, one `.venv`; `uv sync`
  installs them). They were forestgen's and trenchgen's own repos, moved onto the library; their
  `summarise` outputs then are `generators/baselines/*.json`. Their code keeps its own style
  (ruff leaves `generators/` alone for now). Iterating on one of the forest's Blender-made features:
  `uv run python -m forestgen.dev adit|chapel` (that feature and the ground alone, workbench views,
  ~15 s); a full forest rebuild keeps Blender's result and the glass when they have not changed
  (~26 s, else ~70 s). Build into a scratch folder (`FORESTGEN_OUT=...`), not the scenes location.
- Texture sets live once in `~/.cache/envirogen/textures` (`envirogen textures fetch|adopt|list`)
  and are hard-linked into builds. SimReady Central assets live in `/opt/omniverse/data/assets/SimReadyCentral`
  (`envirogen central search|fetch|list|verify`, `envirogen.assets.central`): pinned, read-only, never
  edited in place (`paint` and `reduce` instead). NVIDIA packs in `/opt/omniverse/data` are read, never written.

## Commands

```bash
uv sync
make                                     # ruff + format check + pytest: seconds
uv run python examples/test_course.py    # a whole scene in ~1 s
uv run envirogen summarise <usd>         # validate a build; exit 1 on problems
uv run envirogen diff <a.json|usd> <b.json|usd>
uv run envirogen preview <usd> [--sky default]   # headless Isaac Sim, minutes
uv run python bench/bench.py run [--quick] [--tag T]   # time the scenes; then `compare T`: same scene? faster?
```

## Rules

- New capability is a function with keyword arguments, not a new command-line flag.
- Z up, metres, radians. numpy arrays in and out.
- Code that runs inside Blender (anything `usd`, `meshdata`, `assets`, `looks`, `field`, `cache`
  import) must work on Python 3.11, numpy 1.24, without Pillow. Check with Blender 4.2's Python.
- When a generator needs something the library lacks, add it here with a test and a line in
  `FRICTION.md`, rather than working around it in the generator.
- After a change that affects output, rebuild a port with the same seed and `envirogen diff` it
  against its baseline.
- After a change for speed, `bench/bench.py run` and `compare` it against the reference runs
  (`bench.py ref` makes them, once, from the code before).
- Comments and docstrings say plainly what the code does, for a reader with only the file.
- Commit only when asked.
