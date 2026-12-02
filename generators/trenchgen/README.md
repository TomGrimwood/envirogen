# trenchgen

Procedural excavated trenches as USD assets, built in headless Blender (~45 s for a 110 m drawn site with 4K
textures; `--tex 8192` for final quality adds ~25 s, most of it in the two texture bakes). Not tied to any
game or scene. Textures that don't depend on the drawing (pipes, caution tape, road plates and walkway
decks, the lawn round the site) are made once and kept in `~/.cache/trenchgen/files`; delete it any time.

    ./fetch_textures.sh          # once: CC0 ground textures from Poly Haven (~130 MB)
    ~/apps/blender/blender -b --factory-startup -P make_trench.py -- --out out/Trench/Trench.usd [options]

## Draw it

Draw the site in MS Paint (or anything) and pass the picture with `--image`:

- **black** thick strokes are trenches: any route, bends, branches, X and T junctions, loops. How
  thick you draw them does not matter; the width comes from `--preset` / `--width`.
- **blue** and **red** strokes are pipes. Drawn along *inside* a trench, the pipe is laid on its
  floor; drawn *across* one, it is an existing service passing through the walls (clear of the floor).
  Pipes never pass through each other: strokes of one colour that meet are joined with a tee or a
  cross; a laid pipe of another colour rides over on a hump, or stops short if it ends there; each
  existing service is put at a depth clear of the pipes above and below it.

`--scale` is metres per pixel (default 0.05: 20 px = 1 m). The picture's centre is the asset origin.
Spoil goes on whichever side of each run has room. `examples/sketch.png` is an example.

In `trenchgen gui` you can draw on the canvas. The **Trench + blue** and **Trench + red** brushes
paint a trench with a pipe down its middle in one stroke.

    ~/apps/blender/blender -b --factory-startup -P make_trench.py -- --out out/Site/Site.usd \
        --image examples/sketch.png [--preset vditch] [--blue pvc_blue] [--red pvc_red]

## Where things are written

Nothing is written over. Each build goes to a folder of its own named with two random words, like
`out/funky_lizard/`, with a copy of the drawing it was built from (`drawing.png`); a build into a
folder that has anything in it is refused. Each survey of a build goes in that folder too, to
`survey/` (then `survey_2/`, `survey_3/` ...), each preview to `preview_<when>/`, and a drawing begun or edited in the GUI is saved as `examples/<name>_<when>.png`. So a
capture (strider's) of one build or survey never has its files changed under it by the next.

## Preview

    ./preview.sh examples/sketch.png [--pt]

Builds the drawing to `out/<words>/<name>.usd` and renders every camera in it (real-time RTX, or
path traced with `--pt`, 256 denoised samples, `--samples` to change) into `preview_<when>/` there
with a `sheet.jpg`. The build makes the cameras itself, under `/Trench/Cameras`: an overview, a view
of each laydown, plus one per thing on site (stock, fittings, bedding, pump, the water it draws from,
plates, walkway, a profile board, a peg, the stakeout ahead, a ladder, the backfilled stretch, the barrier tape (and close-ups of a wrapped loop and a tied-off end), one per kind of crossing service), each framed from the
open side with a clear line of sight. `--cameras other.usd` reuses another build's cameras for A/B
shots.

The build also writes `plan.json` (and `heap.npy`) next to the asset: what was read from the
drawing and where everything went. `preview.sh` turns it into `debug_plan.png` there (or run
`debug_plan.py out/<words>` yourself, with numpy and Pillow): the drawing, how it was read (pixel
classes, trench and pipe centre lines, free ends and junctions), and the site plan in metres
(trench outlines, spoil heaps, work side, pipes laid or crossing, plates and walkways, laydowns,
pump and puddle, pegs, boards, kit, cameras) with dug and heaped volumes.

## A surveyor walking it

`survey.py` puts a layer on top of a build: Steve walking the site with an R12i. He walks round
the material piles (taken together as one oval), stopping at two opposite ends to look at them,
then over the walkways and over a plate bridge, stopping halfway on the bridge, as one walk that
flows (turning back counts against a place) and fits the time he is given, stops included. trenchgen decides where he goes;
how he gets there is NVIDIA's behaviour runtime, through strider's `strider.behavior`: he is an
agent walking the site's navmesh (the trench cut out of it, the walkways and plates over it
kept) with its motion library, told to `move_to` each place and `look_at` what is there, and
what he did is baked into plain USD. In `trenchgen gui`, tick **surveyor with an R12i** (and set
**minutes**) before Build; from the command line:

    uv run trenchgen build examples/sketch.png --survey [--survey-minutes 5]
    uv run trenchgen survey out/<words>/<name>.usd [--minutes 5]      # on a build already made

It writes, in a new `out/<words>/survey/`, `<name>_survey.usda` (open this: the build
untouched underneath, taken in from its own folder),
`survey_walk.usd` (Steve and his baked walk), `survey_behavior.usda` (what only the bake needed:
navmesh volumes, the agent), strider's `generated/` layers (the R12i in his hand, the site, a
sky), `survey.json` (his route, drawn on the plan sheet and in the GUI), and `survey.log`. It
needs Isaac Sim (`TRENCHGEN_ISAAC`), strider (`TRENCHGEN_STRIDER`, default `~/code/strider`),
simtools (`SIMTOOLS`) and NVIDIA's human motion library on the data drive
(`STRIDER_MOTION_LIBRARY`; `strider.behavior.fetch_motion_library` copies it there). `make
preview SCENE=…_survey.usda` in strider renders a look at it.

## Options

| option | default | |
|---|---|---|
| `--image site.png`, `--scale` | | build from a drawing (above); metres per pixel 0.05 |
| `--blue`, `--red` | pvc_blue, pvc_red | pipe kind for blue / red strokes (or `none`) |
| `--preset service\|pipe\|main\|vditch` | pipe | floor width x depth: 0.4 x 0.7, 0.7 x 1.5, 1.1 x 2.2 m; vditch: V drainage ditch 0.6 m deep |
| `--shape trench\|vditch`, `--side-slope` | from preset, 1.5 | cross-section; V ditch sides as horizontal per vertical |
| `--lip-round` | 0.15 (ditch 0.3) | how much the lips are rounded off (m) |
| `--width`, `--depth` | preset | override the preset (m) |
| `--length` / `--path "[[0,0],[6,0],[6,4]]"` | 8 m straight | centre line (without `--image`) |
| `--mess 0..1` | 0.6 | 0 tidy and grassy .. 1 dirty: wider mud, more spread soil, spoil up to the edge |
| `--grass-tint 0..1`, `--grass-density` | 0.7, 5000 | lawn colour (dry .. lush) and blades per m^2 on full grass |
| `--scene auto\|verge\|swale\|flat` | auto | what the site sits in (below); auto: a road verge with a swale across the berm |
| `--gravel` | 2000 | gravel stones per m^2 thrown over the trench floor once the pipe is laid, in drifts, some resting on the pipe (instanced; 250k at most per site; 0 for none) |
| `--spoil auto\|left\|right\|none` | auto (ditch: none) | side of the spoil heap; auto picks the side with room |
| `--pipe pvc_orange\|pvc_blue\|pvc_red\|hdpe_black\|concrete\|ductile_iron` | none | pipe laid on the floor (`--pipe-diameter`; drawn pipes use it too) |
| `--crossing <same kinds>` | none | an existing service crossing through the walls (`--crossing-diameter`; drawn crossings too) |
| `--backfill 0..0.6` | 0.3 | share of the trench already filled back in behind the work: a stretch at a free end of the longer runs (at most half a run, 5 m left open), a low lumpy mound of turned-over soil with topsoil spread over it, a face of tipped fill sloping into the open trench, the spoil beside it mostly gone back in; plates, walkway, pump, ladders and boards keep to the open part |
| `--roughness`, `--rocks`, `--ao`, `--voxel`, `--tex`, `--seed` | | finer control; sites over ~150 m^2 get a coarser `--voxel` to keep builds quick; `--tex 8192` for final quality |
| `--props`, `--machines` | all, 0 | site clutter (below) |
| `--timing` | | print how long each stage takes |

## Scenes (`--scene`)

By default (`auto`) the dig is in a road verge with a drainage swale across its berm, each lined up
with the longest run:

| feature | what |
|---|---|
| verge | the dig in a grass berm: past the work side a two-lane road (asphalt, crowned, white edge lines, dashed centre line) with kerb and channel both sides; past the spoil side a concrete footpath |
| swale | a shallow grassy drainage dip (0.4-0.8 m deep, 8-15 m wide) crossing the dig and fading out before the road and the footpath; everything on site follows it down (trench floor, pipes, plates, props), its bottom damp and rank; water in the trench collects at the low end |

`--scene verge` or `--scene swale` gives one of them alone, `--scene flat` the plain paddock. Each
feature has its own preview camera (`scene_verge`, `scene_swale`), and the plan view draws them.

## Site clutter (`--props`)

By default the site around the trench is dressed like a working job (`--props none` for a bare
trench, or a comma list to pick):

| prop | what |
|---|---|
| `plates` | steel road plates dropped over the trench, one to three side by side; the spoil has a gap there, the ground under them is flat |
| `walkway` | plywood deck on bearers with timber handrails |
| `pump` | a dewatering pump past a free end, suction hose down into a puddle (water fills the low spot), lay-flat discharge hose snaking away |
| `stockpile` | 6 m pipe lengths stacked on dunnage, caps on the bottom row (same kind and size as the laid pipe) |
| `fittings` | bends, a tee and couplers on a pallet |
| `bedding` | a tipped pile of bedding sand (and the laid pipe sits on a bed of it) |
| `pegs` | offset pegs at one round offset from the centre line on the work side, every 5 m of chainage and at run ends: pink tops, flagging tape, marker on the face to the trench (chainage, offset) and its side (cut), a paint ring, an arrow to the line and the offset sprayed beside it; and the line ahead set out past one open end: hub pegs on the centre line (nail, paint ring and cross) with lath stakes beside them marked CL and their chainage |
| `profiles` | profile boards past free ends, marked up on the face to the trench (chainage, pipe service and size, CL over the nail, drop to invert); a string line between them on a straight run |
| `barrier` | yellow CAUTION tape (a thin translucent film that glows with the sun behind it) on pigtail posts round the trench and its spoil: white UV-plastic shafts, orange to yellow heads new or sun-faded, some kinked; posts every ~3 m leaning up to 8°; at each post the tape is threaded through the loop or bunched and wound round it, at a line's end wound round the shaft with the end hanging; gaps at the plates, walkway and gear, sometimes a way in left open or a span snapped |
| `ladder` | aluminium access ladders on trenches 1 m deep or more, one on a site (two from 25 m of trench): feet on the floor beside the laid pipe, resting on the work-side lip and standing about a metre above it, the shortest stock length (2.4-4.8 m) that does; muddy at the foot |
| `tracks` | excavator track ruts with grouser marks along the work side (opposite the spoil) |
| `paint` | spray paint baked into the ground: service locates over crossing pipes (NZ colours), cut-end marks, rings and arrows at pegs; white chalk marking the cut's edges (broken, scuffed remnants past the lips, and whole along the stakeout ahead with a bar where the next cut ends); none on spoil or fresh fill |

There is one crossing per ~9 m of open trench (at least one set of plates and one walkway on any site
with 6 m or more open; at most two sets of plates and three walkways), plates and walkways by turns,
spread evenly along the runs by their open length, off the end ramps, junctions and backfill.

`--machines N` adds N skid-steer paths that come in from off the edge, churn ruts and scuffs, push
soil about and leave again (off by default). Plates, plywood and timber use CC0 Poly Haven scans
(`metal_plate`, `plywood`, `rough_wood`); everything else is plain colour. Every prop material has
lidar tags (steel, wood, plastic, rubber, aluminum, water; paint coatings where painted).

## What it builds

An excavator-dug trench, not a box: wavering walls that lean and slump at a rounded lip, scooped
ends, an uneven floor, subtle soil layers in the walls (dark topsoil over brown subsoil, a faint
gravel streak). The ground, the spill around the lip and the spoil ridge are one continuous height
field, so the heap rises out of the grass with a soft toe instead of sitting on it; the spoil holds
the dug volume x 1.25 bulking at the angle of repose. A few half-buried stones. Grass tufts are a
PointInstancer over six tuft prototypes, dense on full grass and thinning out smoothly.
Gravel on the trench floor is a PointInstancer too, over ten faceted stone shapes in five greywacke
colours, each dropped onto the floor (or the pipe) by a ray cast.

Look: CC0 Poly Haven scan textures are blended over the shape and baked into one 4K set with
ambient occlusion multiplied in; the surface is displaced (lightly) by the textures' own height maps.

## Lidar annotation

Every face belongs to one layer, and each layer is its own material with `omni:simready:nonvisual:*`
tags (all sharing the baked textures): Grass, SparseGrass and the GrassBlades tufts (`leaf_grass`), Mud (`mud`), Topsoil,
Subsoil and Spoil (`dirt`), Gravel (`gravel`), Rock (`stone`). Pipes are separate meshes with their
own materials (PVC/HDPE `plastic`, `concrete`, iron `oxidized_steel`).

Asset: Z-up, metres, origin on ground level at the middle of the centre line (or the drawing's centre).
`trench:outlinePoints` / `trench:outlineCounts` on the root hold the outline at ground level, one
polygon per run (they overlap at junctions: take their union).
