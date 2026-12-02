---
name: scene
description: Turn an idea or prompt for an outdoor environment (a yard, a road, a quarry, a forest edge, a construction site, a farm, a survey course) into a USD scene for Isaac Sim / Omniverse with envirogen's Site features, Blender and a rendered check. Use whenever the user describes a scene to make or change.
---

# Idea → scene

The loop is: **features → plan (1 s) → build (5–10 s, Blender included) → render (≈35 s) → look → adjust**.
Do not hand-model what a feature already does; add a feature to `envirogen/site.py` when one is missing.

## 1. Start the file

```bash
uv run envirogen new <name> "<the idea, one line>"     # scenes/<name>.py from the template
```

## 2. Say what is there, in features

Coordinates are metres, the site centred on the origin, x east, y north, z up. `area=((x0, y0), (x1, y1))`.

| Feature | What it does |
|---|---|
| `Site((w, d), seed=, cell=0.1)` | the site; `cell` is the ground grid (0.1 m good to ~80 m sites; 0.2 m for bigger) |
| `ground(cover=, relief=, scale=, roughness=, slope=(sx, sy), patches={surface: share})` | rolling ground, its cover, patches of others |
| `road(path, width=, surface="asphalt", kerb=, lines="dashed"/"solid"/"both"/None, shoulder=)` | formed, crowned road; kerbs (Blender sweep), markings (Blender array along curve) |
| `driveway(path, width=, surface="concrete", edging=True)` | slab following the ground, timber edging boards |
| `track(path, width=, surface="road_gravel", ruts=True, centre="sparse_grass")` | farm/haul track with ruts and grass up the middle |
| `ruts(path, gauge=1.8, depth=0.08, surface="mud", puddles=0.35)` | wheel ruts anywhere, puddles in the deep bits |
| `drain(path, width=, depth=, batter=, fall=)` | open drain / trench |
| `curb(path, gutter=0.6, height=0.15, joints=3.0, side="left", behind=)` | North American cast concrete curb and gutter: pan, vertical curb, sections with filled joints, each pour its own tone; ground held just under the concrete (what lies on the pan sits on it); returns a record |
| `gutter_wash(curb, mounds=, mound_height=, scour=, scoured=, grit=, band=)` | gravel washed into a curb's gutter: heaped against the face, grit over the pan, the road beside the lip scoured so the pan's edge shows, a band of washed gravel |
| `stockpile(at, height=, length=, width=, heading=, angle=34, ramps=None/deg/(a, b), surface=, lumps=, toe_stones=, stone_size=, stone_look="Rock"/"DirtRock", clods=)` | cone, windrow, or flat-topped heap rectangular from above with ramped ends; stones at the toe; volume and footprint recorded |
| `drive(path, vehicle="dozer"/"excavator"/"loader"/"truck"/"ute"/"roller", strength=, fade=(a, b), groove_surface="dirt")` | where a vehicle drove: its tracks or tyres pressed in, tread printed (grouser bars, chevron lugs, blocks, smooth drum), stones in the way cleared; up ramps and over piles too. `envirogen.field.tracks` has the vehicles and works on any height grid. `dozer_tracks(path)` is drive(vehicle="dozer") |
| `dozer_work(pile, passes=6, side_passes=4, strength=(.5, 1))` | a dozer working a stockpile (the record `stockpile` returns): up a ramp and along the top many times, some over and down the far end, some backing off; pushing up its sides. Churns the pile without traffic from the yard crossing it |
| `stones(density, size=(.04, .18), on=(surfaces), look="DirtRock")` | loose stones and clods lying about (Blender cobbles, instanced); lay before traffic, whose tracks clear them |
| `traffic(trips, to=[spots], vehicles={"dozer": .5, "loader": .3}, lanes=3, clearance=2.5)` | vehicles coming and going: routed round piles and pads (A*), sharing a few haul lanes, to the work spots and off the site again; older trips fainter. Use this, not scattered marks: tracks never just stop |
| `gravel(on=, density=, size=, colours=, below=)` | loose stones or pebbles, instanced: soil-coloured pebbles on fill make the ground read as ground close up |
| `border(surface, width)` + `build(surround_cover=surface)` | the site's edge grading into what is around it (dry grass), carried on to the horizon |
| `skyline_trees(names, n, ring=(40, 300))` | tree clumps out beyond the site: a horizon that is a place |
| `lay(kind, points, yaw=)` | tools lying on the ground, flat on its slope: "shovel", "range_pole" (surveyor's red and white) |
| `solar(area, columns=, rows=, tilt=, spacing=)` | a ground-mounted solar farm (fixed-tilt tables facing south), on the site or beyond it, instanced |
| `fairway(path, width=, green=, bunkers=, roll=, stripes=)` | a golf hole: mown turf in stripes, a crowned green with a flagstick, sand bunkers |
| `cones(points, yaw=None)` | traffic cones: the Warehouse pack's orange 71 cm heavy-duty cone when the pack is there, else a procedural 700 mm cone |
| `place(asset, points, yaw=None, variant={"Color": "Orange"}, scale=1)` | any ready-made asset on the ground: a .usd file, or a name looked up in the Warehouse pack (`envirogen.assets.packs.find("pallet")`, `packs.catalog("warehouse", "Safety")`): pallets, crates, bins, signs, barriers |
| `location(lat, lon, date=, hour=, sky="CumulusLight")` | the dynamic sky with the sun right for the place and time (simtools.weather); Denver 39.74, -104.99 |
| `horizon_mountains(bearing=270, width=, angle=(lo, hi), distance=)` | a range on the horizon at a compass bearing (y is north); ground and camera clipping reach it |
| `model(file, at, yaw=, length=None, scale=1, level=True, bury=0)` | any model file standing on its lowest point on the ground (machines: `/opt/omniverse/data/assets/machines/*.usdc`; cars: `/opt/omniverse/data/assets/Vehicles/*/*.usd`). `bury=0.25` m: abandoned, soil drifted against it and it sunk in (wheel tops showing) |
| `pad(polygon, surface=, raise_=, edge=None)` | yard, slab, hardstand |
| `moss(amount=, patch=, edges=True)` | moss in hollows and along kerbs and edgings |
| `rocks(n, size=(a, b), area=, moss=)` | Blender boulders (displaced, remeshed, moss by geometry nodes), instanced |
| `trees(habit or names, n, area=, height=(a, b))` | NVIDIA trees, instanceable |
| `props(kind, n, near=, radius= / area=)` | SimReady props, grimed, instanced prototypes |
| `fence(path, spacing=, height=, wires=)` | Blender posts (instanced) and swept wires |
| `grass(density=)`, `gravel(density=)` | tufts and loose stones on their surfaces, instanced |
| `worked(passes=60, tilled=0.35, clods=, swales=)` | years of work on the soil surfaces: old passes weathered into churned soil, old tilling's furrows in patches, clods, swales. Call right after `ground` |
| `history(weeks=(1, 30), passes=, filled=, scrapes=, dumps=, puddles=)` | the weeks before, per 1000 m²: a dozer's run, holes filled in, blade scrapes, bucket loads, dried puddles; each weathered by its own age, fresh soil darker |
| `scrape(start, end, width=, depth=, weeks=)`, `old_run(path, vehicle=, weeks=)` | one blade scrape (cut, windrows, a heap where the blade lifted) / one machine's run, aged: the pieces `history` and `pushed_up` are made of |
| `pushed_up(pile, weeks=7)` | how a stockpile got there: dozer push lanes converging on it from all round, cut into the ground the soil came from, aged; the pile itself untouched |
| `weather(rills=, talus=)` | rain and wind on what has stood a while: edges crumbled past the angle soil stands at, rills down every slope. Call after the pile and `pushed_up`, before fresh tracks (`dozer_work`, `traffic`) |
| `targets(points, size=0.6)`, `pegs(points, height=, string=True)`, `trig(at, height=, refs=3)` | survey marks: checkerboard ground control targets, painted pegs with a string line, a trig pillar under a beacon mast with reference marks. Their exact positions on the final ground are the truth (`plan.json`) |
| `camera(name, eye=(x, y, h), target=(x, y, h))` | h is height over the ground there; none given: four orbit views |
| `build(name="<scene>", blender=None, preview=False, budget=None, surround=1500)` | everything, into `/opt/omniverse/data/scenes/<scene>/` (config `scenes`), remade in place each build; the ground as fine as its grid unless a `budget` (faces) is given; returns scene.usda |

Components layer: each is a call on the site, later ones over earlier ones, so a scene is the
components it is made of in the order things happened (ground, its years of work, its history, the
pile, how it was pushed up, weather, then the newest tracks). Keep each concept its own component.

For strider (a separate tool; one way, files only): `envirogen.export.strider.write(scene_usda)` writes
`<scene>/strider/walks.json`: the walk area, the survey marks as points of interest at their exact
positions, the cameras as viewpoints. envirogen never imports or runs strider; strider plans the walks.

Order matters where features overlap: later ones win (a driveway over a road verge, ruts in a track).
`site.paint(surface, weight)` and `site.hf.z` are there for anything custom; `site.truth` collects
ground truth (plan.json).

Catalogs (also in code: `envirogen.surfaces.SURFACES`, `envirogen.assets.simready.kinds()`, `envirogen.assets.vegetation.names(habit)`):

- surfaces: grass, sparse_grass, dry_grass, dirt, mud, topsoil, gravel, road_gravel, sand, asphalt, concrete, cobbles, forest_floor, leaves, rock, riverbed, snow, fill (compacted site fill), loose_fill (the same soil heaped loose: stockpiles), dark_soil (dark stony topsoil), sandy_fill, farm_soil, moss
- tread needs ~4 grid cells per pitch: `Site(cell=0.05)` for dozer grousers and loader lugs; a 100 x 76 m site at 5 cm is 3 M ground faces, about 7.5 GB of GPU memory in a render (fine on 16 GB)
- the ground blends at most 4 surfaces where they meet: painting a fifth into the same place shows as flat blocks. Darken fresh soil with `dirt` (already there on a worked site), not a new surface
- SimReady props: drum, jerrican, pail, tin, ibc, pallet, drumpallet, crate, carton
- trees: "conifer", "broadleaf", "shrub", "palm", or names (Douglas_Fir, Black_Oak, Gray_Birch, Norway_Spruce, Sugar_Maple, ...)

## 3. Check the plan, build, look

```bash
uv run python scenes/<name>.py            # prints /opt/omniverse/data/scenes/<name>/scene.usda
```

- Read `/opt/omniverse/data/scenes/<name>/plan.png` (layout, surfaces, cameras) and `build.log` (`problem:` lines).
- `uv run envirogen preview /opt/omniverse/data/scenes/<name>/scene.usda` (or `--preview` on the script), then **Read the
  sheet.jpg** before saying it looks right. Path traced: `--pt`.
- `uv run envirogen open /opt/omniverse/data/scenes/<name>/scene.usda` opens it in Isaac Sim.

## 4. Keep it running well in Omniverse

- Repeated things are instanced (the features do this). Don't write many copies of a mesh.
- `run.json`'s `perf`: unique triangles (budget 4 M), texture MB (3,000), materials (400), MDL
  shaders (150). `summarise` flags anything over.
- Lower `build(budget=)` or raise `Site(cell=)` for big sites; fewer kinds of tree and prop mean fewer
  prototypes on the GPU.

## Adding a feature

A `Site` method that (1) shapes `self.hf.z` (usually `ops.corridor` / `mound` / `pad`), (2) paints its
surface with `self.paint`, (3) keeps others off it (`self.occ`), (4) records `self.truth`, and (5)
queues what Blender makes (`self.sweeps`, `self.dashes`, `self._piece`) or USD instances
(`self.scatters`). New Blender work goes in `envirogen/blender_site.py`. New surfaces are one line
in `envirogen/surfaces.py`. Add a test in `tests/test_site.py`.

## Lessons from the first test (an earthworks site from photos)

- Dark faces in reference photos are often shadow: match the material to the lit faces.
- Tracks must come from somewhere and go somewhere (`traffic`, or `drive` with a path that runs off
  the site); stones never sit on top of tracks; only one pass where one pass happened.
- Stones that rolled off a pile spread out (bigger ones further); a pile's toe is an apron, not a crease.
- Models stand on their lowest point (`model` does this): check machines' tracks are not buried.
- Close-up detail (pebbles, clods) and a horizon with things on it do more for realism than anything else.
- A track crossing a slope must tilt with it, not bench into it: `drive` uses corridor mode "add"
  (relative to the ground), never "set", or a ramp gets a gash where another vehicle crossed it.
- Make the site bigger than the views need (100 m and more): a small site meets the plain beyond it
  within a few metres of every camera. The surround now rolls gently, but has no detail of its own.
- Graded ground is not smooth: add swells and scrapes a few metres across (`0.08 * site.noise(.., 6)`)
  and loose stones (`stones`); dry grass tufts on the edge (`grass(on=("dry_grass",), tint=0.12)`).
- Check machine models' poses before using them (an excavator with its arm stretched straight out
  looks wrong); the Liebherr R924 and Volvo EWR170 are parked poses.
- Photogrammetry scans (Sketchfab "raw scan" downloads) need cleaning before use: their texture often
  feeds emission (unlit in RTX: move it to base colour), they are often the wrong size, and they
  carry floaters. Decimate gently (to about 40%): their atlas is thousands of tiny islands, and hard
  decimation smears neighbouring islands into every face (it looks like gravel sprinkled over it).
  `/opt/omniverse/data/assets/Vehicles/_sources/clean_scan_*.py` is the Blender script that does it.
- `stockpile(..., crown=0.5)` heaps the top up its middle; a flat-topped pile looks cut, not tipped.

