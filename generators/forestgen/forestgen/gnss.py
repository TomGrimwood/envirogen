"""The build's GNSS layer: what a GNSS antenna's sky is rendered without (`gnss.usda`, beside the
build; walks.json's `gnss_layer`), so each sky view renders in a fraction of the time.

    gnss_layer(folder)       # gnss.usda: overs deactivating what blocks no satellite
"""

from __future__ import annotations

from pathlib import Path

#: The GNSS layer's file, beside the build (environment.json's `gnss_layer`).
GNSS_LAYER = "gnss.usda"
#: What a GNSS antenna's sky is rendered without: all that stands lower than an antenna on its pole
#: (grass, clumps and ground cover, logs, rocks, the track, stream, fence, gate, pegs and targets) and
#: the sky dome with its lights, a ray that hits nothing being open sky. Trees, the chapel, the ruin,
#: the trig, the power line, the stockpile and the snow on them stay: they block satellites.
GNSS_WITHOUT = (
    "/Environment",
    "/Forest/Opening", "/Forest/Floor", "/Forest/Deadwood", "/Forest/Rocks",
    "/Forest/Features/Track", "/Forest/Features/Culvert", "/Forest/Features/Stream",
    "/Forest/Features/Footbridge", "/Forest/Features/Fence", "/Forest/Features/Gate",
    "/Forest/Features/Control", "/Forest/Features/Pegs", "/Forest/Features/Benchmark",
    "/Forest/Features/Snow/SnowDeadwood",
)


def gnss_layer(folder: Path) -> Path:
    """Write the build's GNSS layer: an over deactivating each of GNSS_WITHOUT the build has, which
    strider puts over the scene only while it renders GNSS receivers' skies, so that each renders
    in a fraction of the time. Returns the file."""
    from pxr import Sdf, Usd

    folder = Path(folder)
    stage = Usd.Stage.Open(str(folder / f"{folder.name}.usda"), Usd.Stage.LoadNone)
    file = folder / GNSS_LAYER
    layer = Sdf.Layer.CreateNew(str(file)) if not file.exists() else Sdf.Layer.FindOrOpen(str(file))
    layer.Clear()
    for path in GNSS_WITHOUT:
        if stage.GetPrimAtPath(path):
            Sdf.CreatePrimInLayer(layer, path).active = False
    layer.documentation = ("What a GNSS antenna's sky is rendered without (forestgen.strider.GNSS_WITHOUT): "
                           "strider puts this over the scene for its GNSS sky views only.")
    layer.Save()
    return file
