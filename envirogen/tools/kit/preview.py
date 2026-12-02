"""Render every camera of a USD scene in headless Isaac Sim, and a contact sheet. Runs under Isaac
Sim's python.sh (`envirogen preview` starts it):

    ~/isaac-sim-6-2/python.sh preview.py <Name>/<Name>.usda [--pt] [--samples 96] [--only a b] [--sky default]

Merges trenchgen's and forestgen's preview.py. Cameras are every UsdGeom.Camera under --cameras
(default: anywhere in the stage). Each camera may carry hints (envirogen.usd.camera):
``preview:iso``, ``preview:pathTraced``, ``preview:settings`` (forestgen's ``forest:preview*`` are
read too). Cameras are rendered in batches sharing the same exposure and mode. Writes PNGs and
sheet.jpg into a new preview_<when>/ beside the scene (or --out).

The scene's root layer's ``customLayerData["renderSettings"]`` are applied as carb settings.
"""

import argparse
import os
import threading
import time
from pathlib import Path

from isaacsim import SimulationApp

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("usd", type=Path)
ap.add_argument("--pt", action="store_true", help="path trace every camera; default real-time RTX")
ap.add_argument("--mode", default="RealTimePathTracing", help="real-time render mode (RaytracedLighting is faster)")
ap.add_argument("--samples", type=int, default=128, help="path-traced samples per pixel (denoised)")
ap.add_argument("--all-realtime", action="store_true", help="ignore cameras' preview:pathTraced")
ap.add_argument("--res", type=int, nargs=2, default=[1280, 720])
ap.add_argument("--only", nargs="*", help="just these cameras (by name)")
ap.add_argument("--cameras", default="", help="prim path the cameras are under (default: the whole stage)")
ap.add_argument("--frames", type=int, default=90, help="real-time frames before capture (lets lighting settle)")
ap.add_argument("--timeout", type=float, default=900, help="give up (and free the GPU) after this many seconds")
ap.add_argument("--iso", type=float, default=100.0, help="film ISO for cameras without preview:iso")
ap.add_argument("--exposure", type=float, default=1.0, help="times each camera's ISO")
ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="extra carb settings, after the scene's own")
ap.add_argument("--hide", nargs="*", default=[], help="prims to deactivate, e.g. /World/Atmosphere")
ap.add_argument("--ext", nargs="*", default=[], help="Kit extensions to enable first, e.g. omni.volume for VDBs")
ap.add_argument("--sky", default="", help="a sky layer to sublayer under the scene: a file, or 'default'")
ap.add_argument("--out", type=Path, help="default: a new preview_<when>/ beside the scene")
ap.add_argument("--tag", default="", help="added to the preview folder's name")
ap.add_argument(
    "--app",
    default=os.environ.get("ENVIROGEN_KIT_APP", ""),
    help="Kit app to render in (e.g. simtools' headless.kit); default Isaac Sim's own",
)
args, _ = ap.parse_known_args()
T0 = time.time()


def _give_up():
    print(f"render timed out after {args.timeout:.0f}s", flush=True)
    os._exit(3)


threading.Thread(target=lambda: (time.sleep(args.timeout), _give_up()), daemon=True).start()
app = SimulationApp({"headless": True}, experience=args.app if args.app and Path(args.app).exists() else "")
if args.ext:  # before the stage loads: what reads its volumes, say
    import omni.kit.app

    manager = omni.kit.app.get_app().get_extension_manager()
    manager.add_path(str(HERE.parents[2] / "exts"))  # envirogen's own (envirogen.window_lights)
    for _ in range(2):  # the new folder scanned before asking for what is in it (else a registry sync)
        app.update()
    for name in args.ext:
        manager.set_extension_enabled_immediate(name, True)
        print(f"extension {name}: {'on' if manager.is_extension_enabled(name) else 'NOT on'}", flush=True)

import carb  # noqa: E402
import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from pxr import Sdf, Usd, UsdGeom  # noqa: E402

usd = args.usd.resolve()
stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
out = (
    args.out
    or usd.parent / (f"{'preview_pt' if args.pt else 'preview'}_{stamp}" + (f"_{args.tag}" if args.tag else ""))
).resolve()
out.mkdir(parents=True, exist_ok=True)
src = Sdf.Layer.FindOrOpen(str(usd))

opened = usd
sky = str(HERE / "preview_sky.usda") if args.sky == "default" else args.sky
if args.hide or sky:
    # A layer over the scene, read as the stage opens: edits after opening are not always seen.
    wrap = Sdf.Layer.CreateNew(str(out / "stage.usda"))
    wrap.subLayerPaths.append(str(usd))
    if sky:
        wrap.subLayerPaths.append(sky)
    wrap.customLayerData = src.customLayerData
    wrap.defaultPrim = src.defaultPrim
    # The scene's own units: without them the renderer takes the stage for centimetres, Y up.
    for key, default in (("metersPerUnit", 1.0), ("upAxis", "Z")):  # HasInfo first: see envirogen.usd.layer_info
        wrap.pseudoRoot.SetInfo(key, src.pseudoRoot.GetInfo(key) if src.pseudoRoot.HasInfo(key) else default)
    for path in args.hide:
        Sdf.CreatePrimInLayer(wrap, path).active = False
    wrap.Save()
    opened = out / "stage.usda"

ctx = omni.usd.get_context()
ctx.open_stage(str(opened))
for _ in range(50):
    app.update()
while ctx.get_stage_loading_status()[2] > 0:
    app.update()
print(f"loaded ({time.time() - T0:.0f}s)", flush=True)

settings = carb.settings.get_settings()
for key, value in (("/rtx/post/histogram/enabled", False), ("/rtx/indirectDiffuse/enabled", True),
                   ("/rtx/indirectDiffuse/maxBounces", 2), ("/rtx/translucency/enabled", True),
                   ("/rtx/rendermode", args.mode)):  # fmt: skip
    settings.set(key, value)
for key, value in (src.customLayerData.get("renderSettings") or {}).items():
    if hasattr(value, "__len__") and not isinstance(value, str):
        value = [float(v) for v in value]
    settings.set("/" + key.replace(":", "/"), value)


def _value(text: str):
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    if text.lower() in ("true", "false"):
        return text.lower() == "true"
    if "," in text:
        return [_value(t) for t in text.split(",")]
    return text


for item in args.set:
    key, _, text = item.partition("=")
    settings.set(key, _value(text))
SPP = 8


def mode(pt: bool) -> int:
    """Set the renderer for path tracing or real time; how many frames to render."""
    if pt:
        settings.set("/rtx/pathtracing/maxBounces", 6)
        settings.set("/rtx/rendermode", "PathTracing")
        settings.set("/rtx/pathtracing/spp", SPP)
        settings.set("/rtx/pathtracing/totalSpp", args.samples)
        settings.set("/rtx/pathtracing/optixDenoiser/enabled", True)
        return args.samples // SPP + 8
    settings.set("/rtx/rendermode", args.mode)
    return args.frames


def hint(prim, *names):
    for n in names:
        a = prim.GetAttribute(n)
        if a and a.HasAuthoredValue():
            return a.Get()
    return None


stage = ctx.get_stage()
root = stage.GetPrimAtPath(args.cameras) if args.cameras else stage.GetPseudoRoot()
cams = [
    p for p in Usd.PrimRange(root) if p.IsA(UsdGeom.Camera) and not p.GetPath().pathString.startswith("/OmniverseKit")
]
if args.only:
    cams = [p for p in cams if p.GetName() in args.only]
groups = {}
for p in cams:
    iso = hint(p, "preview:iso", "forest:previewIso") or args.iso
    marked = hint(p, "preview:pathTraced", "forest:previewPathTraced")
    pt = args.pt or (bool(marked) and not args.all_realtime)
    extra = hint(p, "preview:settings", "forest:previewSettings") or ""
    groups.setdefault((pt, float(iso) * args.exposure, extra), []).append(p)
# At most two render products at once: each holds its own buffers, and the GPU is shared.
batches = [(key, m[k : k + 2]) for key, m in sorted(groups.items()) for k in range(0, len(m), 2)]
images = {}
T1 = time.time()
for (pt, iso, extra), members in batches:
    frames = mode(pt)
    restore = {}
    for item in extra.split():
        key, _, text = item.partition("=")
        restore[key] = settings.get(key)
        settings.set(key, _value(text))
    settings.set("/rtx/post/tonemap/filmIso", iso)
    tb = time.time()
    print(f"rendering {', '.join(p.GetName() for p in members)} at ISO {iso:.0f}"
          f"{f', path traced, {args.samples} spp' if pt else ''}", flush=True)  # fmt: skip
    annots, products = {}, []
    for p in members:
        rp = rep.create.render_product(str(p.GetPath()), tuple(args.res))
        a = rep.AnnotatorRegistry.get_annotator("rgb")
        a.attach(rp)
        annots[str(p.GetPath())] = a
        products.append(rp)
    for _ in range(frames):
        app.update()
    for _ in range(3):  # the first capture of a fresh app can come back empty
        rep.orchestrator.step(rt_subframes=16)
        got = {name: a.get_data() for name, a in annots.items()}
        if all(getattr(img, "size", 0) for img in got.values()):
            break
    images.update(got)
    for a in annots.values():
        a.detach()
    for rp in products:
        rp.destroy()
    for key, value in restore.items():
        if value is not None:
            settings.set(key, value)
    print(f"  {time.time() - tb:.0f} s", flush=True)
T2 = time.time()

shots = []
for p in cams:
    img = images.get(str(p.GetPath()))
    if img is not None and getattr(img, "size", 0):
        im = Image.fromarray(np.asarray(img)[..., :3])
        im.save(out / f"{p.GetName()}.png")
        shots.append((p.GetName(), im))
        print("saved", out / f"{p.GetName()}.png", flush=True)

if shots:
    w, h = args.res[0] // 2, args.res[1] // 2
    rows = (len(shots) + 1) // 2
    sheet = Image.new("RGB", (2 * w, rows * h))
    draw = ImageDraw.Draw(sheet)
    for k, (name, im) in enumerate(shots):
        x, y = (k % 2) * w, (k // 2) * h
        sheet.paste(im.resize((w, h), Image.LANCZOS), (x, y))
        draw.rectangle((x, y, x + 8 * len(name) + 12, y + 22), fill="black")
        draw.text((x + 6, y + 5), name, fill="white")
    sheet.save(out / "sheet.jpg", quality=88)
    print("sheet", out / "sheet.jpg", flush=True)
print(f"render: start+load {T1 - T0:.0f}s, {len(batches)} batches {T2 - T1:.0f}s, {len(cams)} cameras", flush=True)
app.close()
