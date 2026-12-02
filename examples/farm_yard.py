"""A farm yard, from one line: "rolling paddock, sealed road with kerbs along the bottom, concrete
driveway up to a gravel yard with a stockpile and drums, a rutted farm track off into the paddock, a
fence line, mossy boulders, conifers".

    uv run python examples/farm_yard.py [--seed 3] [--no-blender] [--preview]
"""

import argparse

from envirogen.site import Site

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=3)
ap.add_argument("--no-blender", action="store_true")
ap.add_argument("--preview", action="store_true")
a = ap.parse_args()

site = Site((70, 50), seed=a.seed)
site.ground(cover="grass", relief=1.0, patches={"sparse_grass": 0.12, "dry_grass": 0.15})
site.road([(-35, -20), (0, -18), (35, -21)], width=6.5, kerb=True, lines="dashed")
site.pad([(6, -2), (22, -2), (22, 12), (6, 12)], surface="gravel", raise_=0.05)
site.driveway([(10, -15), (11, -8), (12, -2)], width=3.4, surface="concrete")
site.stockpile((17, 7), height=2.4, surface="road_gravel")
site.track([(6, 5), (-6, 8), (-20, 14), (-33, 13)], ruts=True)
site.fence([(-34, 2), (-8, 2), (4, -4), (4, -14)], spacing=2.5)
site.moss(amount=0.6, edges=True)
site.rocks(18, size=(0.4, 1.4), moss=0.6, area=((-34, 16), (-5, 24)))
site.trees("conifer", 10, area=((-34, 17), (-8, 24)), height=(10, 16))
site.props("drum", 6, near=(10, 9), radius=2.5)
site.props("pallet", 3, near=(20, 0), radius=2.0)
site.grass(density=6)
site.gravel(density=30)
site.camera("yard", eye=(-2, -6, 3.0), target=(14, 5, 1.0))
site.camera("track", eye=(-12, 4, 1.7), target=(-28, 14, 0.5))
site.camera("road", eye=(-25, -16, 1.8), target=(10, -19, 0.0))
site.camera("overview", eye=(-30, -40, 25), target=(0, 0, 0))
site.camera("rocks", eye=(-14, 13, 1.6), target=(-24, 20, 0.2))
print(site.build("out", blender=not a.no_blender, preview=a.preview, tag="farm"))
