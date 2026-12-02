# envirogen

From an idea to an Isaac Sim / Omniverse scene in seconds: say what is on the site, in features, and
envirogen plans it, has Blender model it, writes instanced USD and checks it.

```python
from envirogen.site import Site

site = Site((70, 50), seed=3)
site.ground(cover="grass", relief=1.0, patches={"sparse_grass": 0.12, "dry_grass": 0.15})
site.road([(-35, -20), (0, -18), (35, -21)], width=6.5, kerb=True, lines="dashed")
site.pad([(6, -2), (22, -2), (22, 12), (6, 12)], surface="gravel")
site.driveway([(10, -15), (11, -8), (12, -2)], width=3.4, surface="concrete")
site.stockpile((17, 7), height=2.4, surface="road_gravel")
site.track([(6, 5), (-6, 8), (-20, 14), (-33, 13)], ruts=True)
site.fence([(-34, 2), (-8, 2), (4, -4), (4, -14)])
site.moss(amount=0.6, edges=True)
site.rocks(18, size=(0.4, 1.4), moss=0.6, area=((-34, 16), (-5, 24)))
site.trees("conifer", 10, area=((-34, 17), (-8, 24)), height=(10, 16))
site.props("drum", 6, near=(10, 9))
site.grass(density=6)
site.build(name="yard", preview=True)  # /opt/omniverse/data/scenes/yard/, remade in place
```

Ground that has been worked, for any scene (generic tools on `Site`, in the heights so everything set
on the ground sits on it; the envirogen-scenes repo's `scenes/worksite.py` uses them all):

```python
# Years of it: old passes weathered into churned soil, old tilling, clods, swales.
site.worked()
# The weeks before, each weathered by its age: a dozer's run, holes filled in, blade scrapes
# with windrows, bucket loads tipped, dried puddles.
site.history()
# How a pile got there: dozer push lanes converging on it from all round, weathered.
site.pushed_up(pile, weeks=7)
# Rain and wind on what has stood a while: edges crumbled, rills down every slope.
site.weather()
# The sun, and where on Earth: a /World/Site prim (OmniWGS84ReferencePositionAPI) GNSS reads.
site.location(39.74, -104.99, altitude=1609)
```

Each surface's own relief (`Surface.relief`, layers of soft lumps, clods and crusty ridges) goes
into the heights at build too.

That is `examples/farm_yard.py`: planned in about 3 s, built (Blender included) in about 5 s, rendered
in about 30 s. Each feature does its whole job: shapes the terrain, paints its surface (blended
softly by `GroundBlend.mdl` in RTX, grouped per face for lidar), keeps other things off it, records
ground truth, and queues what Blender models:

| Blender does | for |
|---|---|
| the ground's mesh, as fine as its grid (Decimate only to a `budget` when one is given); its relief is in the planned heights already, so all that is set on it sits on it | the ground |
| curves with bevel-object profiles | kerbs, edging boards, fence wires, road edge lines |
| array + curve modifiers | dashed road markings |
| icosphere → Voronoi/clouds displacement → voxel remesh → smooth → decimate | boulders, cobbles |
| geometry nodes (distribute on up-facing faces, instance, realise) | moss on the boulders |
| bevel modifier | fence posts |

and USD instances everything repeated (grass, gravel, stones, posts, SimReady props, NVIDIA trees),
so it runs well in Omniverse. `summarise` reports unique triangles, texture memory, materials and
MDL shaders against a budget.

```bash
uv sync
make                                            # lint, format, tests: seconds (one small Blender build)
uv run envirogen new yard "a gravel yard..."    # scenes/yard.py from the template
uv run python scenes/yard.py                    # /opt/omniverse/data/scenes/yard/scene.usda, plan.png, plan.json
uv run envirogen preview /opt/omniverse/data/scenes/yard/scene.usda   # render every camera; sheet.jpg
uv run envirogen open /opt/omniverse/data/scenes/yard/scene.usda      # Isaac Sim
```

The `scene` skill (`.claude/skills/scene/SKILL.md`) is the idea → scene loop for Claude, with the
feature and catalog reference.

Catalogs: `envirogen.surfaces` (ground surfaces: scan, tile, tint, lidar tag, relief in layers),
`envirogen.assets.simready` (props by kind with sizes, grime, shared textures),
`envirogen.assets.vegetation` (the whole NVIDIA Vegetation pack by habit, measured: height, crown,
walking reach, `scale_for(name, height)`).

## What is in it

| Module | What it gives a scene |
|---|---|
| `config` | Where everything outside the repo is (Omniverse packs, Blender, Isaac Sim, simtools, strider): `config.path("vegetation")`, `config.need("blender")`. `ENVIROGEN_<NAME>` or `~/.config/envirogen.toml` override. `envirogen config` lists them. |
| `seeds` | `Seeds(seed).rng("gravel")`: a random stream per feature, so adding one does not change the others. |
| `run` | `RunDir.replace(scenes, "yard")`: the scene's folder remade in place (the old one kept until the new is done, put back if the build fails); `RunDir.replacing(folder)` for a builder that makes its own; `RunDir.new("out")`: a fresh `out/funky_lizard/`; `build.log`, timed stages, `run.json`, `write_json` that takes numpy. |
| `field` | `Grid` (any fields on one plan grid) and `Heightfield` (heights, normals, slope, `lift`, `to_mesh`); `noise` (`perlin3`, `fbm3`, `fbm2`, `cells2` (cellular: clods), `ValueNoise`, `smoothstep`, `smin`, `box_blur`); `ops`: `corridor` with `trapezoid`/`vee`/`dish`/`road`/`bund` profiles (trenches, drains, tracks, swales, bunds), `mound`, `pad`, `thermal_erode`, `paint` (material layers to GeomSubsets). |
| `geom2d` | Polylines: `resample`, `smooth_path`, `offset`, `polyline_dist` (signed), `simplify`, `inside_polygon`, `contours`. |
| `scatter` | `Occupancy` (discs and capsules kept a gap apart, spatial hash), `by_density`, `poisson_disk`, `spaced`, `throw` (dart throwing), `settle` (onto the ground), `WalkGrid` (blocked/free, `route`, `distances_from`, reachability). |
| `meshdata` | `MeshData`: a mesh as numpy arrays with per-face groups, no USD needed (planning, Blender jobs). |
| `usd` | `new_stage`, `layer_stack`, `save_atomic`, `write_mesh` (st, normals, GeomSubsets with materials), `write_instancer`, `mesh_prototype`/`reference_prototype`, `reference` (units scaled to metres, instanceable), `fit_model`, `place`, `quat` (orientations on slopes), `look_at` and `pointed` cameras with RTX exposure, `rect_light`, `nonvisual` (SimReady lidar tags), `semantics`, `custom` attributes. |
| `looks` | `Looks`: a scene's materials made once each: `preview` (UsdPreviewSurface, textured from a set by name), `mdl` (with a UsdPreviewSurface fallback), `omnipbr`, `pack` (NVIDIA Base Materials). `textures`: one shared store of Poly Haven sets, hard-linked into each build. |
| `assets` | `grass` (12 tuft kinds, blade texture, `write_grass`), `stones` (crushed gravel, field stones, `write_gravel`), `Parts` (boxes, posts, tubes, sweeps, ribbons, signs, extrusions, spheres, each face in a material group), `labkit` (lab fittings from those: Vention-style 45 mm T-slot extrusion, frames, portals, ceiling hangers, linear rails on granite, benches, notice boards, cabinets, monitors, metal boxes (scuffed), camera bodies, pillow blocks, vents, globe and strip lights, ceiling signs, spheres on posts, a studio cove, a room's shell, small clutter, and cables: `drape`, `heap` and `cabling` let them fall under gravity onto boxes standing in for what they lie on, `rope` the physics (position-based dynamics in numpy), each group with a default material and lidar tag; `write` writes one as a labelled mesh), `central` (SimReady Central: `search` NVIDIA's index in words; `fetch` a package into the library at `/opt/omniverse/data/assets/SimReadyCentral`, pinned to its commit, every file's sha256 and the licence on record, each file stored once; `reduce` a version with smaller textures beside it; `reference` it into a scene with its assetInfo saying which asset, commit and licence, `paint` it there, `used` lists what a stage uses; `envirogen central search|fetch|list|verify`). |
| `site` | `Site`: the feature vocabulary above, and worked ground (`worked`, `history`, `weather`, `relief_field`, `surface_relief`); `site_build` writes it, `blender_site.py` is the Blender side. |
| `plan` | `PlanSheet`: a top-down PNG of the layout (relief, contours, lines, discs, cameras, scale bar), in seconds. |
| `tools` | `look.render` (every camera rendered in headless Blender, Cycles: no Omniverse app needed), `look.compare` / `look.cell` (a render beside a reference photo on a labelled grid, a cell enlarged), `look.fit_lights` (each light's brightness and their tint so a render looks like a photo: each rendered alone, then a least-squares sum), `photomatch.Match` (a photo's pixel cast through the matched camera onto a floor, wall or any plane), `isaac.preview` (render every camera headless, contact sheet), `isaac.open_in_isaac`, `blender.BlenderJob` (hand meshes to headless Blender, take back a USD layer with materials bound by name), `summary` (what is in a USD and what looks wrong: missing files, unbound meshes, bindings to missing materials, untagged materials, blank bakes). |
| `cache` | `cache_key` + `cached`: generated files made once per input and code version. |

## Conventions

- Z up, metres, everywhere. Angles in radians.
- Plain functions with keyword arguments that take and return numpy arrays; classes only where
  state is the point (`Occupancy`, `Looks`, `RunDir`, `BlenderJob`).
- The core needs only numpy, Pillow and usd-core, plus NVIDIA Warp (`warp-lang`): with a CUDA GPU
  the noise over a whole site runs on it (`field/gpu.py`; `ENVIROGEN_GPU=0` to keep it on the
  CPU, where it is split across threads). Blender and Isaac Sim are run as subprocesses,
  never imported. The parts a Blender script uses (`usd`, `meshdata`, `assets`, `looks`, `field`,
  `cache`) run on Blender 4.2's Python 3.11, numpy 1.24, without Pillow.
- Never write a texture path by hand: name the set (`looks.preview("Mud", texset="brown_mud_02")`)
  so it is linked into the build.

## Generators

`generators/forestgen` (`uv run forestgen build --season all`: a forest edge for a surveyor, with a
chapel deep in it, in summer, autumn and snowy winter) and `generators/trenchgen` (`uv run trenchgen
build <drawing>`: a construction-site trench from a drawing) are built on envirogen, as members of
its uv workspace: `uv sync` installs their commands with it. They were separate repos, moved onto
the library to find where it did not fit (`FRICTION.md`); same seed, same output structure
(`envirogen diff` against `generators/baselines`), forestgen's package about 860 lines shorter,
trenchgen's about 540.
