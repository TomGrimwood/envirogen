# Friction log

What was awkward when moving forestgen and trenchgen onto envirogen (now `generators/`) and when writing
a new scene with it (`examples/test_course.py`), and what changed in the library because of it.
Status: **fixed** (in the library), **open** (worth doing), **kept** (deliberately left).

## Results

| | forestgen (seed 1, summer) | trenchgen (bench/site.png, seed 1) |
|---|---|---|
| Package code | 7,437 → 6,581 lines (−856) | 8,677 → 8,137 lines (−540) |
| Removed outright | grass.py body, preview.py, isaac_open.py, fetch_textures.sh | preview.py, isaac_open.py, import_textures.py, fetch_textures.sh |
| Output (`envirogen diff`) | Same mesh points/faces, instances, materials, cameras; 10 typeless prims became Xforms/Scopes | Same; 1 typeless prim fewer |
| Build time | 84 s → 84 s | 45 s (see the bake below) |
| Textures per build | 22 sets copied (≈233 MB) → hard links (≈0 MB) | its own bakes, unchanged |

## Bugs found in the original generators

| Where | What | How it showed |
|---|---|---|
| trenchgen `write_grass` / `write_gravel`, forestgen `grass.orient` | Quaternions were composed as `yaw * tilt` (tilt, then spin about world Z), though the comments say "turn by yaw, then tilt onto the normal". Grass leaned, and gravel lay, at a random azimuth instead of down the slope: with a half turn of yaw a stone tilts *into* the slope. | `tests/test_usd.py::test_quaternions_rotate_up_onto_normals` failed on the copied formula. `envirogen.usd.quat.tilt_yaw` does `tilt * yaw`. |
| trenchgen `trenchgen.build` | Blender exits 0 when its script raises, so a build that crashed in its first second printed "wrote …/site.usd". | The first port build (envirogen not importable in Blender). Fixed in the port with `--python-exit-code 1`; `BlenderJob` always passes it. |
| trenchgen ground bake | The baseline build's colour and surround bakes came out **entirely black** and the build reported success. Its AO stage took 324 s against 4 s in the next build with the same bake code: probably a first-run GPU problem (OptiX kernels compiling), but nothing checked the result. | `envirogen summarise` now flags images in the build folder that are one flat colour. |
| forestgen `blender.OWN` | `"ChurchDressings"` mapped to `/Forest/Looks/ChurchDressing`, a material never made (it is `ChurchDressings`): the chapel's dressed stone rendered with no material. | `envirogen summarise` reports bindings to materials that do not exist; `BlenderJob(known_materials=...)` refuses them. Fixed in the port. |
| forestgen `_unit` (and anything calling `pseudoRoot.GetInfo`) | With usd-core 26.11, `layer.pseudoRoot.GetInfo("metersPerUnit")` can raise a Boost.Python `ArgumentError` after other USD work in the process. The original build happens not to hit it; the pristine code fails the same way after `layout.plan()` in a fresh script. | The ported build failed in `units_of`. `envirogen.usd.layer_info` asks `HasInfo` first, which avoids it; every metadata read in the library goes through it. |
| forestgen `Painting_ecce_homo` | No SimReady non-visual tag, so lidar has no material for it. | `envirogen summarise`. Open in forestgen. |

## First test: an earthworks site from six photos (scenes/worksite.py)

What the scene needed that the library lacked, now in it: a flat-topped stockpile rectangular from
above with ramped ends (`stockpile(width=, ramps=)`); `dozer_tracks` (two cleated tracks pressed into
whatever is there, up a ramp and over the pile) and `track_marks` (old passes all over); grooves
painted darker so the grouser bars read (`groove_surface`); `model()` for the machines in
`/opt/omniverse/data/assets/machines`; soil-coated toe stones (`stone_look="DirtRock"`), angular
Blender cobbles; surfaces `fill`, `dark_soil`, `sandy_fill`, `farm_soil`; corridor profiles that
vary along the path. Also:

- **fixed** The cleats need a 5 cm grid, and every track pass measured its whole bounding box:
  planning took 19 s. `corridor` now measures only a band stamped along the path (9 s).
- **open** The pile is lighter than the photos' near-black topsoil (scan and tint); the sky is the
  plain preview sky, not cloudy; no buildings or site cabins (no assets for them yet).
- **open** Planning a 60 x 45 m site at 5 cm is still ~9 s, mostly track passes; drawing them into a
  height raster in one go would be faster.

### Second round of feedback on the worksite (and what it changed in the library)

- **fixed** Random track marks made no sense (they started and stopped in the open). Tracks are now a
  tool: `envirogen.field.tracks` (vehicles as contact strips plus tread: grouser, chevron, blocks,
  smooth; `drive` on any height grid), `Site.drive`, and `Site.traffic`, which routes trips round
  obstacles on a walk grid (A*) along shared lanes, to work spots and off the site.
- **fixed** Kept-out areas ignored a disc's radius (routes skimmed the pile's footprint): `Occupancy`
  now keeps discs r from an area's edges. Work spots are opened up so vehicles can reach them.
- **fixed** Stones sat on tracks: `drive` clears them. Toe stones lined the seam: they now roll, the big
  ones further. The toe was a crease: a smooth-maximum apron. Machines sank: `model` stands them on
  their lowest point over the highest ground under them.
- **fixed** The ground tiled: GroundBlend reads each scan twice (turned 37 degrees, 1.37 x, shifted)
  mixed by a ten-tile mask, with a broad brightness wander.
- **fixed** Planning took 55-61 s: corridors dilated a band cell by cell over the whole window and
  measured every segment of a long route for every cell. A coarse band and `geom2d.polyline_dist_near`
  (vertex hashing, two segments per point) brought the same scene to 5-8 s.
- **open** Where the site's edge meets the surround a straight line still shows from high up (the
  border's blend and the surround's single-surface material do not quite match).

## The feature layer (Site): what building it from an idea showed

- **fixed** Moss along edges measured every cell against every edge segment: 8.2 s for one feature.
  Edges are drawn onto the grid and one chamfer transform gives every distance (0.35 s);
  `Site.distance_to(lines)` is there for any feature that needs it.
- **fixed** Ground patches were thresholded wrongly (a "15 %" patch covered 73 %) and hard-edged,
  which rendered as camouflage. Patches take the noise's top quantile and are feathered.
- **fixed** Plain ground to the horizon reused the site's blended material, whose weight map clamps
  at the edge: radial streaks to the horizon. The surround gets `cover_material` (one surface).
- **fixed** `pad()` only kept its edges clear, so rocks landed on the yard. `Occupancy.keep_out`
  takes polygons.
- **fixed** Ruts drawn as a two-point line had no points to find puddle stretches in; paths are
  resampled first.
- **fixed** Blender's USD exporter options differ between 4.2 and 4.5 (`rename_uvmaps`,
  `merge_parent_xform`); the export passes only those the running Blender has, and the build finds
  the ground mesh whether or not it sits under an Xform. Both versions build the farm yard.
- **fixed** Blender's boulders were invisible in Isaac Sim: the instancer's prototypes referenced
  named prims in Blender's `pieces.usdc`, and Kit's Fabric renderer reported "numPrototypes=0" and
  drew nothing (forestgen's prototypes referencing NVIDIA files' default prims draw fine; the exact
  cause is not pinned down). The pieces' bindings to `/World/Looks` were also dropped by USD as
  outside the reference's scope. Pieces are now copied in as local prototypes
  (`usd.copied_prototype`), and `summarise` reports bindings USD drops.
- **fixed** Boulders were buried (sunk by a share of their size, not their height), and Blender's
  `_002` name-clash suffix stopped them matching their material rule.
- **open** The road stops at the site's edge; it should carry on into the surround.
- **fixed** Survey dressing was hand-built in `examples/test_course.py`: now components,
  `site.targets`, `site.pegs` (with its string line) and `site.trig` (pillar, mast, reference
  marks), their truth taken from the final ground at build.

## Library changes made because of the ports and the example

- **fixed** (found by rendering the example) `ops.mound(mode="max")` raised *every* cell lower than
  the mound's base to that base, not just those under it: it half filled the drain and doubled the
  stockpile's measured volume (118.9 m³ → 64.6 m³). Covered by a test now.
- **fixed** The example painted the stockpile as "ground higher than before", and the drain-lip
  erosion that ran afterwards made the drain floor count as stockpile. Shaping steps now all
  return (heights, footprint) — `corridor`, `mound`, `pad` — and scenes paint and measure from
  footprints, never from height differences.
- **fixed** The blank-image check flagged a Poly Haven roughness map that is legitimately one value.
  It now checks only images the build made, not scans linked in from the store.
- **fixed** Blender's Python ignores `PYTHONPATH` unless started with `--python-use-system-env`;
  `BlenderJob` passes it (as does the trenchgen port), so a Blender script can import envirogen.
- **fixed** envirogen said Python ≥3.12; trenchgen runs it inside Blender 4.2 (Python 3.11, numpy
  1.24, no Pillow). Now ≥3.11, checked by compiling and importing in Blender's Python; grass blade
  textures are written by `envirogen.imageio.save_png` (zlib only) instead of Pillow.
- **fixed** `Heightfield` assumed height is *the* field. trenchgen keeps a dozen fields on one plan
  grid (heights, masks, distances). Split into `Grid` (geometry, `at(F, P)` for any field, `within`,
  `window`) and `Heightfield(Grid)` (heights, normals, mesh). trenchgen's `Grid` is now 20 lines on it.
- **fixed** Three conventions for resampling a polyline (count rounded down, rounded up, fixed
  step). `geom2d.resample` keeps both ends, never more than `step` apart (rounded up), handles a
  zero-length path; `keep_end=False` gives the fixed step.
- **fixed** trenchgen's walk distances were a vectorised wavefront; the library only had a
  pure-Python A* per pair, too slow for its survey ordering. Added `WalkGrid.distances_from(a)`:
  every distance from one point in one vectorised pass.
- **fixed** `fit_model` opened the model's stage every call; trenchgen places the same model many
  times. Cached per (file, length).
- **fixed** Grass blade colour was by season only; trenchgen has a numeric `--grass-tint`. Added
  `tint=` to `write_grass`.
- **fixed** forestgen reached into its materials' shaders by prim name (`…/Surface`) to set
  `metallic`. Added `preview_shader(material)`, found through the surface output.
- **fixed** `Looks` could not take a texture set by name: forestgen names scans by string everywhere,
  and a `TextureSet` needs the build folder for relative paths. `Looks(stage, root, out_dir=folder)`
  resolves `texset="name"` (also inside an MDL's `fallback`) by linking the set into the build.
- **fixed** `preview_material` used every map a set has; forestgen used colour and normal with a
  constant roughness. Added `maps=`.
- **fixed** Hard-coded `"./textures/<id>/<id>_diff.jpg"` strings bypass the linker, so the set is
  never linked into the build. forestgen had nine. Rule: *never write a texture path by hand*.
- **fixed** `BlenderJob` needed its folder at construction (forestgen makes its handoff before it
  knows the folder): now optional until `run(folder=...)`. `double_sided` accepts regexes
  (`Glass_.*`), as `materials` does.
- **fixed** Checking every material in the name→material map failed a summer build (the map names
  winter-only materials). Only materials bound to a mesh Blender actually wrote are checked.
- **fixed** `summarise` counted materials and unbound meshes inside referenced assets (NVIDIA plants,
  the sky's compass), burying the real problems under 29 false ones, and called textures inside a
  `.usdz` missing. It now looks only at what the scene's own layers define.
- **fixed** `Heightfield.lift(P, height)` (a point some height above the ground: camera eyes, props),
  `quat.to_matrix` (the frame of something lying on a slope), `ops.paint(mesh, grid, weights)`
  (material layers to GeomSubsets in one call). Each was a three-line dance in the example.
- **fixed** `corridor()` filled cells it never reached with `inf`; bilinear sampling gave NaN.
- **kept** forestgen's `_Placed` has tree-specific rules (tree-line trunks keep only their cores
  apart; canopy trees keep `crowding` x their crowns apart). It is a 40-line subclass of
  `Occupancy` using `near()` and per-disc data, which is the intended way to add rules.
- **kept** trenchgen's `erode_lips` (only cells near a lip move, neighbours wrap like `np.roll`) and
  `smooth_path` (drawn strokes at 5 cm): close to `ops.thermal_erode` / `geom2d.smooth_path` but
  not the same, and both are tuned to drawings. trenchgen's `share_textures` (dedupe SimReady MDL
  textures by hash) stays in trenchgen until a second generator needs it.
- **kept** forestgen's chamfer distance was 4-way; the library's is 8-way (closer to Euclidean).

- **fixed** tracks benched into slopes: `drive` set the ground under each strip to a level along the
  track, so a vehicle crossing a ramp cut a step into it (a gash across the pile's ramp). Corridor
  mode "add" (relative to the ground) keeps the cross-slope.
- **added** `packs` (find assets in a content pack by name words, their size) and `Site.place`:
  scenes kept wanting a pack asset on the ground (cones, then pallets and signs) and each one was a
  hand-written reference with unit and lowest-point fixes. The Warehouse pack's assets are cm, Z-up,
  with a Color variant set.
- **added** `Site.dozer_work`, `Site.stones`, `grass(tint=)`; the surround rolls (`surround_z`, which
  skyline trees stand on too).

- **learned** a raw photogrammetry scan (the graffiti'd wagon) went in by hand: Blender import, join,
  floater crop, gentle decimation, lit material, real size, then Vehicles conventions (root prim,
  kind, semantics, catalog, licence). Baking onto a fresh unwrap failed (a scan is too noisy for
  smart or lightmap UVs: 1-6% coverage); cutting along UV islands before decimating left cracks.
  Plain decimation to 40% was clean. Worth an `envirogen asset scan` command if scans keep coming.
- **added** `stockpile(crown=)`.

## Open

- **Blended ground material** (most worth doing next): a scene that paints layers with one
  material per face (`ops.paint`) shows stepped edges where grass meets soil (visible in the test
  course's previews). forestgen solved this for itself with ForestGround.mdl blending scans
  through a site-map texture, and trenchgen with Cycles bakes. A generic version (layer weights →
  RGBA mask PNG + an MDL blending up to four texture sets, faces still grouped for lidar) would give
  every scene smooth ground without a bake.
- **fixed** A/B previews: `envirogen ab A B` renders B through a layer carrying A's cameras (B's own
  of those names switched off) and writes a labelled side-by-side mosaic; renders that came out
  saturated red (a failed MDL) or flat are said, by `preview` too.
- **`Occupancy.near` reach**: forestgen's subclass tracks `max_crown` itself to widen its search;
  callers should be able to ask for a reach from per-disc data.
- **Density from a field**: `by_density(rng, lo, hi, lambda P: rate * (hf.sample(P, field=m) > .99))`
  is common enough for a helper that takes the field.
- **One Blender for all**: config has one `blender`; trenchgen pins 4.2 and forestgen 4.5. Both
  ports pass their own path (`BlenderJob.run(blender=...)`). Per-project config, or one version,
  would remove that.
- **forestgen's plan drawing** (`plan.py`) was left as is: it draws many feature kinds `PlanSheet`
  does not know. `PlanSheet` covers the base; scenes add their own marks on `sheet.draw`.
- **Surround detail**: past the site's edge the ground is one coarse mesh with its cover material:
  no grass tufts, stones or relief finer than tens of metres. A ring of mid-detail ground (a coarser
  grid with scatter) would let sites stay small.

## The worksite's ground, made to read as worked (A/B rounds B to B8)

- **fixed** Dirt shone white in low sun: GroundBlend's specular layer had a grazing reflectivity of 1
  (glass). Now 0.3, an Oren-Nayar diffuse (roughness 1), hollows darker by the scans' height.
- **fixed** A broken MDL rendered the ground red and nothing said so (a `let` block reassigned a
  variable). `preview` and `ab` now flag red renders.
- **fixed** Surface relief was Blender displacement after the dressing was placed on the planned
  heights: deeper relief would have floated the gravel. Relief (`Surface.relief`, layers) is in the
  heights now, before anything is set on the ground; Blender only meshes it.
- **added** Ground with a past, as components: `worked`, `history`, `scrape`, `old_run`, `pushed_up`,
  `weather` (rills and crumbling from trenchgen's weathering). Marks are weathered by their own age.
- **fixed** Painting a fifth surface (fresh soil as `dark_soil`) where four blend showed as flat grey
  blocks: `build` now says where a surface is cut off (`blend_losses`), and fresh soil is `dirt`.
- **fixed** The face budget decimated the ground by default; it is as fine as its grid unless a
  `budget` is given (a 100 x 76 m site at 5 cm renders in 7.5 GB).
- **fixed** Cameras' truth held heights over the ground, not world positions; it holds where they
  are now (and their focal length).
- **kept** strider at arm's length: `envirogen.export.strider` writes its ready-made `walks.json`
  (area, survey marks as points of interest, viewpoints) from a build's truth, files only; nothing
  in envirogen imports or runs strider, and walks are strider's to plan. The forestgen port's
  strider steps (navmesh, map, survey walk, library import) are gone.

## Build speed (2026-11-06)

A scene script took minutes, almost all of it before `build()`: every small feature (a 3 m scrape, a
filled hole, a tipped load, a pile) worked out its noise, blurs and masks over the whole site's grid
(100 x 76 m at 5 cm: 3 million cells), and `history` makes about a hundred of them. `bench/bench.py`
now times each scene's features and kernels and checks a faster build makes the same scene (heights
and paint layers saved and compared, `summarise` and the truth diffed).

| Scene (full size, default seed) | Before | After | Heights against before |
|---|---|---|---|
| `scenes/worksite.py` | 214–254 s | 24 s | within 0.3 mm everywhere, mean 0.01 mm |
| `scenes/trench_by_forest.py` | 66 s | 10 s | within 0.1 mm |
| `scenes/curb.py` | 31 s | 8 s | within 0.9 mm |

The worksite rendered from all its cameras (`envirogen ab`) looks the same. The ground's material
groups are numbered differently: a tile's four surfaces are listed by weight, and where two weigh
the same to a few decimals they swap, which makes a new group of the same four.

- **fixed** Features change the part of the grid they reach, not the whole: `Site._local(lo, hi)` gives
  them that part as the site's grid (heights, layers, held, rut depths) and puts it back. `scrape`,
  `old_run`, `history`'s marks, `stockpile` and `drive` use it (history 1.6 s from 112, worksite).
- **fixed** `relief_field("VORONOI")` centred its lumps on the max and min of the grid it was given, so
  a part and the whole differed by up to a millimetre or so. It centres on the lumps' own range (0..1)
  now: the same anywhere (0.4 mm from what it was).
- **fixed** `fbm3`/`fbm2` and `cells2` run on the GPU (`field/gpu.py`, NVIDIA Warp) for big inputs:
  30–50x on a full grid, the same to float32 rounding. Without Warp or a device (Blender's Python) they
  are numpy, in pieces on a thread pool (`ENVIROGEN_THREADS`; about 4x). `ENVIROGEN_GPU=0` turns it off.
  `Grid.at` (bilinear sampling) is split on threads too.
- **fixed** `corridor` built three whole-grid fields and a copy of the heights per call; `tracks.drive`
  calls it per strip per pass. `ops.corridor_cells` gives the cells near the path alone, and `drive`
  writes them into its own heights (`worked`: 4.6 s from 20).
- **fixed** The build waited on Blender, then wrote the dressing: `BlenderJob.start`/`wait` let the
  dressing be written while Blender models the ground (only the scatter needs its pieces). The
  ground's blend maps are written on threads at zlib level 1 (made new every build), rows packed by
  numpy, not a Python loop. Build stage 18 s → 6 s.
- **fixed** forestgen rebuilt everything every time (97 s a season), though most of it had not
  changed: Blender's terrain, track, ruin and chapel (38 s) and the stained glass (the Minion alone
  ~15 s). `BlenderJob.run(cache=True, code=...)` takes back what Blender wrote for the same job (its
  parts, arrays, meta, scripts and Blender; the last `KEEP` kept, `ENVIROGEN_BLENDER_CACHE=0` to
  skip), and each pane of glass is kept by `envirogen.cache`. A rebuild that changes the trees or the
  season, not what Blender makes, is 26 s; the same scene, prim for prim.
- **open** What is left (worksite, 24 s): `traffic` and `worked`'s passes measuring distances to their
  paths (`polyline_dist_near`), `weather` across the whole site (it is whole-site work), the build's
  own 6 s, and about 3 s of imports and Isaac/Warp start-up.

## The photo lab (rangegen photolab, 2026-11-29)

A lab recreated from one photo needed props no pack here has (instruments, monitors, cases, a
Thorlabs table) and lab fittings nothing in the library made. Now in it:

- **fixed** `assets.central`: SimReady Central (NVIDIA's public search over SimReady assets on
  Hugging Face) as a library under `/opt/omniverse/data/assets/SimReadyCentral` (config `central`):
  a package per commit, read-only, its licence, package id, root USDs (up axis, units, size) and
  each file's sha256 in `asset.json`; each file's bytes once in `.store/sha256` (packages ship
  their textures twice, and NVIDIA's share tile textures: 18 packages, 4.3 GB as published, 1.4 GB
  kept). A scene names its assets by role in a TOML file of pinned refs (`picks`), and each prop it
  references says in its assetInfo which asset, commit and licence it is (`used` lists them).
- **fixed** NVIDIA's packages carry 4K tiling textures on things a hand across: the lab's 25
  props came to 10 GB of texture memory (`summarise` refused it). `central.reduce` keeps a
  version with textures at most 1024 px beside the original, saying what it came from: 0.9 GB.
- **fixed** Recolouring a bought-in prop (black bin, yellow cases) without touching the library:
  `central.paint` binds a material stronger than the asset's own on the referencing prim, with
  instancing off on it and inside it (the packages instance their own parts, and a binding
  outside an instance does not reach inside it).
- **fixed** `Parts.extrude` (a profile along any axis, its ends from convex pieces), `Parts.sphere`,
  `Parts.picture` (one picture over a face) and `assets.labkit`: Vention-style 45 mm extrusion,
  frames, portals, hangers, rails, benches, signs, lights, a cove, a room, clutter, each group with
  a default material and lidar tag (`labkit.materials`), `labkit.write` for a labelled mesh. The
  scene file is then tables and calls only: no geometry or maths of its own.
- **fixed** Cables drawn as curves looked like scribbles, and Blender's cloth would not hold a strip
  a cable's width (it jittered and blew apart). `assets.rope` settles them as ropes in numpy
  (links that do not stretch, tethers to the pins, a resistance to kinking, friction, the floor,
  boxes and each other); `labkit.cabling` takes a place's runs, tangles and loops as tables. The
  same cables on the same things are kept (`envirogen.cache`): 50 s the first time, at once after.
- **fixed** Looking at a scene needed Isaac Sim: `tools.look` renders its cameras in headless
  Blender (Cycles, the materials' UsdPreviewSurface), in seconds, and puts a render beside a
  reference photo on a grid to dial it in a cell at a time.
- **fixed** The photo's ceiling is not level (it rises about 7 cm a metre towards the back, as
  the line where it meets the left wall climbs against the level trunking): a level ceiling made
  things up there sit at different heights to land on their pixels. `labkit.Ceiling` (a ceiling
  rising along y, `at(y)`, its `plane`) for `labkit.room(height=...)`, and `photomatch.Match.on_plane`
  to cast pixels onto it.
- **fixed** Backdrop paper hung from the top of a wall to a stand sags like a rope, not a cove:
  `labkit.sag` (the curve anything hung between two points takes, to a lowest height) and
  `labkit.hung_strip` (a strip along it, level across).
- **fixed** Lamps lit only for Omniverse: their glow (`glow` nits of their colour) is now in the
  UsdPreviewSurface fallback too (`emissiveColor`), so Blender's look shows which are on;
  `globe_light`/`strip_light(lit=False)`.
- **fixed** Blender put every light 1.55 m too high (above the ceiling, lighting nothing): it reads
  a light under an untyped prim as if that prim and all above it were not there, so the lab's
  shift to its floor was lost. `usd.lights.rect_light` makes its folders Xforms. `look` renders
  with no tone mapping (Blender's Standard view): AgX's curve had lifted every black to mid grey.
- **fixed** Lighting by eye went round in circles (too dark, too white, too yellow). A render is
  linear in each light's brightness, so `look.fit_lights` renders each light alone once (linear,
  averaged over blocks, `render(only_lights=, emission=, blocks=)`) and `solve_lights` finds the
  brightness of each, and their tint, whose sum looks most like the photo (non-negative least
  squares; what the photo clipped left out). The photo lab's lamps are as it found them (one
  hidden behind the pillar's boxes three times a panel, one behind the camera twice), 6500 K
  tinted (1, 1, 0.93) (`rect_light(colour=)`), walls `BoneWhite`, floor `EpoxyFloor`, its exit
  sign lit in the preview too (a picture's glow): the whole picture then within 2 levels of the
  photo's mean in each channel at exposure -6.57.
- **fixed** Clutter landed in things already on a table (the keyboard): `labkit.clutter(avoid=)`
  keeps its pieces out of given boxes; the photo lab passes every prop's bounds and a short table
  of its own fittings. Tangles and cables lying loose on an open floor, connecting nothing, looked
  wrong: the photo lab keeps cables that hang from something, and tangles on tables.
- **fixed** Isaac Sim (6.2, the full app) aborted opening the photo lab ("Used null prim"),
  though headless renders and ovrtx were fine: Kit cannot take curves inside an instance, and
  several SimReady assets carry a hidden BasisCurves grasp marker. Found by switching halves of
  the props off in a layer over the scene. `usd.refs.reference` now leaves a file that holds
  curves un-instanced (`has_curves`).
- **fixed** Things up near the ceiling (boxes on a high ledge) got no light: a panel's light
  shines only down. `rect_light(sides=, tilt=)` lights its fitting's frosted sides too, tilted
  down so they do not paint a halo on the ceiling beside it; `fit_lights` takes a lamp and its
  sides as one. A wall that is not square to the room (the photo lab's pillar, its side turned
  out of the camera's sight): `Parts.prism`, an upright solid on any convex footprint.
- **fixed** A lit sign glowed evenly across its whole face, brighter than the lamps: a backlit sign
  is brightest in its middle. `looks.procedural.centre_glow` (a picture dimmed from its middle out)
  as `picture_look(glow_picture=)`; the exit sign at 80 nits. Checked in ovrtx too (darkroom's
  `stills`, the photo's own ISO 100, 1/50 s, f/1.6 on its camera): the same lamps give the photo's
  look there with no fitting of their own, a little darker overall (103 against 120).
- **fixed** A worn metal box: `looks.procedural.scuffed_metal_set` (brushed, scuffed, tape residue)
  as a generated texture set, `labkit.metal_box` in it.
