"""Materials: UsdPreviewSurface (every renderer), MDL with a UsdPreviewSurface fallback (RTX, plus
everything else), OmniPBR and NVIDIA pack materials, each tagged for lidar.

`Looks` keeps a scene's materials under one scope and makes each only once:

    looks = Looks(stage, "/World/Looks")
    mud = looks.preview("Mud", texset=textures.use("brown_mud_02", out), tile=2.0, tag="dirt")
    water = looks.mdl("Water", config.path("vmaterials") / "Liquids/Water_Murky_Perlinwaves.mdl",
                      fallback=dict(colour=(0.2, 0.18, 0.12), rough=0.1), tag="water")
    usd.bind(mesh, mud)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdShade

from .. import config
from ..usd.mesh import bind
from ..usd.stage import ensure_parent
from ..usd.tags import nonvisual
from .textures import TextureSet

__all__ = ["Tex", "Looks", "preview_material", "preview_shader", "mdl_material", "bind"]


@dataclass(frozen=True)
class Tex:
    """A texture file for a shader input; `raw` for data (normals, roughness, height, masks), else sRGB."""

    path: str
    raw: bool = False


def _typed(value):
    """(Sdf type, value) for a shader input from a Python value."""
    if isinstance(value, Tex):
        return Sdf.ValueTypeNames.Asset, Sdf.AssetPath(value.path)
    if isinstance(value, Sdf.AssetPath):
        return Sdf.ValueTypeNames.Asset, value
    if isinstance(value, bool):
        return Sdf.ValueTypeNames.Bool, value
    if isinstance(value, int):
        return Sdf.ValueTypeNames.Int, value
    if isinstance(value, float):
        return Sdf.ValueTypeNames.Float, value
    if isinstance(value, str):
        return Sdf.ValueTypeNames.Token, value
    if isinstance(value, tuple | list) and len(value) == 3:
        return Sdf.ValueTypeNames.Color3f, Gf.Vec3f(*map(float, value))
    if isinstance(value, tuple | list) and len(value) == 2:
        return Sdf.ValueTypeNames.Float2, Gf.Vec2f(*map(float, value))
    raise TypeError(f"no shader input type for {value!r}")


def set_input(shader: UsdShade.Shader, name: str, value) -> UsdShade.Input:
    kind, v = _typed(value)
    inp = shader.CreateInput(name, kind)
    inp.Set(v)
    if isinstance(value, Tex):
        inp.GetAttr().SetColorSpace("raw" if value.raw else "sRGB")
    return inp


def _preview_shader(
    stage: Usd.Stage, path: str, mat: UsdShade.Material, *, colour=(0.5, 0.5, 0.5), rough: float = 0.9,
    metal: float = 0.0, opacity: float | None = None, diffuse: str | None = None, normal: str | None = None,
    roughness: str | None = None, tile: float = 1.0, wrap: str = "repeat", name: str = "Preview", emissive=None,
    glow: str | None = None,
) -> UsdShade.Shader:  # fmt: skip
    sh = UsdShade.Shader.Define(stage, f"{path}/{name}")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metal))
    if emissive is not None and not diffuse:  # it gives off light (a lamp's diffuser)
        sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, emissive)))
    if opacity is not None:
        sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(opacity))
    if diffuse or normal or roughness:
        reader = UsdShade.Shader.Define(stage, f"{path}/{name}_st")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        st_out = reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        if tile != 1.0:  # repeats per unit of st: forestgen took `tile` and ignored it
            xf = UsdShade.Shader.Define(stage, f"{path}/{name}_tile")
            xf.CreateIdAttr("UsdTransform2d")
            xf.CreateInput("in", Sdf.ValueTypeNames.Float2).ConnectToSource(st_out)
            xf.CreateInput("scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(float(tile), float(tile)))
            st_out = xf.CreateOutput("result", Sdf.ValueTypeNames.Float2)

        def texture(key: str, file: str, raw: bool, out: str, out_type):
            tex = UsdShade.Shader.Define(stage, f"{path}/{name}_{key}")
            tex.CreateIdAttr("UsdUVTexture")
            set_input(tex, "file", Tex(file, raw))
            tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_out)
            tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set(wrap)
            tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set(wrap)
            if raw:
                tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
            return tex, tex.CreateOutput(out, out_type)

        if diffuse:
            tex, out = texture("diffuse", diffuse, False, "rgb", Sdf.ValueTypeNames.Float3)
            tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*map(float, colour), 1))  # tint
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(out)
            if emissive is not None:  # its picture (or `glow`'s) gives off light (a lit sign), `emissive` times
                tex, out = texture("emissive", glow or diffuse, False, "rgb", Sdf.ValueTypeNames.Float3)
                tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*map(float, emissive), 1))
                sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(out)
        if normal:
            tex, out = texture("normal", normal, True, "rgb", Sdf.ValueTypeNames.Float3)
            tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
            tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
            sh.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(out)
        if roughness:
            tex, out = texture("roughness", roughness, True, "r", Sdf.ValueTypeNames.Float)
            sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(out)
    if not diffuse:
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, colour)))
    if not roughness:
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(rough))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return sh


def preview_material(
    stage: Usd.Stage, path: str, *, colour=(0.5, 0.5, 0.5), rough: float = 0.9, metal: float = 0.0,
    opacity: float | None = None, texset: TextureSet | None = None, diffuse: str | None = None,
    normal: str | None = None, roughness: str | None = None, tile: float = 1.0, wrap: str = "repeat",
    tag: str | None = None, coating: str = "none", maps: tuple[str, ...] = ("diff", "nor_gl", "rough"),
) -> UsdShade.Material:  # fmt: skip
    """A UsdPreviewSurface material: one colour, or textured by the mesh's `st` from a texture set
    (those of its diff, nor_gl and rough maps named in `maps`; `colour` tints the diffuse, and
    `rough` stands in for a roughness map not used) or from named files, `tile` repeats per unit of
    st. `tag` is its SimReady non-visual base (what lidar sees)."""
    ensure_parent(stage, path)
    mat = UsdShade.Material.Define(stage, path)
    if texset is not None:
        diffuse = diffuse or (texset.asset("diff") if "diff" in maps and texset.has("diff") else None)
        normal = normal or (texset.asset("nor_gl") if "nor_gl" in maps and texset.has("nor_gl") else None)
        roughness = roughness or (texset.asset("rough") if "rough" in maps and texset.has("rough") else None)
    _preview_shader(stage, path, mat, colour=colour, rough=rough, metal=metal, opacity=opacity, diffuse=diffuse,
                    normal=normal, roughness=roughness, tile=tile, wrap=wrap)  # fmt: skip
    if tag:
        nonvisual(mat.GetPrim(), tag, coating)
    return mat


def mdl_material(
    stage: Usd.Stage, path: str, mdl: str | Path, *, sub_id: str | None = None, inputs: dict | None = None,
    fallback: dict | None = None, tag: str | None = None, coating: str = "none", all_outputs: bool = False,
) -> UsdShade.Material:  # fmt: skip
    """An MDL material (`mdl`: a file path, an asset path relative to the layer such as
    "./assets/Ground.mdl", or a built-in such as "OmniPBR.mdl"), its sub-identifier defaulting to the
    file's stem. `inputs` are set by Python type (float, int, bool, 3-tuple colour, 2-tuple, `Tex`
    for a texture). `fallback` makes a UsdPreviewSurface beside it (preview_material's keywords) for
    renderers without MDL. `all_outputs` also connects displacement and volume (water, glass)."""
    ensure_parent(stage, path)
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
    sh.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    sh.SetSourceAsset(Sdf.AssetPath(str(mdl)), "mdl")
    sh.SetSourceAssetSubIdentifier(sub_id or Path(str(mdl)).stem, "mdl")
    for k, v in (inputs or {}).items():
        set_input(sh, k, v)
    out = sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput("mdl").ConnectToSource(out)
    if all_outputs:
        mat.CreateDisplacementOutput("mdl").ConnectToSource(out)
        mat.CreateVolumeOutput("mdl").ConnectToSource(out)
    if fallback is not None:
        fb = dict(fallback)
        if "texset" in fb:
            ts = fb.pop("texset")
            fb.setdefault("diffuse", ts.asset("diff"))
            if ts.has("nor_gl"):
                fb.setdefault("normal", ts.asset("nor_gl"))
        _preview_shader(stage, path, mat, **fb)
    if tag:
        nonvisual(mat.GetPrim(), tag, coating)
    return mat


def preview_shader(material: UsdShade.Material) -> UsdShade.Shader | None:
    """The UsdPreviewSurface a material's (universal) surface output is connected to, to change an
    input after it is made: don't reach for it by prim name (forestgen's code looked for ".../Surface")."""
    out = material.GetSurfaceOutput()
    if not out or not out.HasConnectedSource():
        return None
    source = out.GetConnectedSources()[0][0].source
    return UsdShade.Shader(source.GetPrim())


class Looks:
    """A scene's materials under one scope (default ``<default prim>/Looks``), each made once: asking
    again for a name returns the material already made.

    Given the build's folder (`out_dir`), texture sets can be named by id: ``texset="brown_mud_02"``
    links the set into the build (textures.use) and points the material at it."""

    def __init__(self, stage: Usd.Stage, root: str | None = None, out_dir: str | Path | None = None):
        self.stage = stage
        self.root = root or f"{stage.GetDefaultPrim().GetPath()}/Looks"
        self.out_dir = Path(out_dir) if out_dir is not None else None
        self.made: dict[str, UsdShade.Material] = {}

    def texset(self, name: str | TextureSet) -> TextureSet:
        """A texture set by id, linked into the build folder."""
        if isinstance(name, TextureSet):
            return name
        if self.out_dir is None:
            raise ValueError(f"texture set {name!r} named by id: give Looks the build folder (out_dir)")
        from . import textures

        return textures.use(name, self.out_dir)

    def _sets(self, kw: dict) -> dict:
        if isinstance(kw.get("texset"), str):
            kw = {**kw, "texset": self.texset(kw["texset"])}
        if isinstance(kw.get("fallback"), dict) and isinstance(kw["fallback"].get("texset"), str):
            kw = {**kw, "fallback": {**kw["fallback"], "texset": self.texset(kw["fallback"]["texset"])}}
        return kw

    def path(self, name: str) -> str:
        return f"{self.root}/{name}"

    def get(self, name: str) -> UsdShade.Material | None:
        if name in self.made:
            return self.made[name]
        prim = self.stage.GetPrimAtPath(self.path(name))
        return UsdShade.Material(prim) if prim and prim.IsA(UsdShade.Material) else None

    def _keep(self, name, make):
        have = self.get(name)
        if have is None:
            have = self.made[name] = make()
        return have

    def preview(self, name: str, **kw) -> UsdShade.Material:
        """preview_material(**kw) under the scope."""
        return self._keep(name, lambda: preview_material(self.stage, self.path(name), **self._sets(kw)))

    def mdl(self, name: str, mdl: str | Path, **kw) -> UsdShade.Material:
        """mdl_material(**kw) under the scope."""
        return self._keep(name, lambda: mdl_material(self.stage, self.path(name), mdl, **self._sets(kw)))

    def omnipbr(self, name: str, *, inputs: dict | None = None, **kw) -> UsdShade.Material:
        """OmniPBR (built into Kit). Inputs as OmniPBR's: diffuse_texture, diffuse_tint,
        reflection_roughness_constant, normalmap_texture, ..."""
        return self.mdl(name, "OmniPBR.mdl", inputs=inputs, **kw)

    def pack(self, name: str, material: str, *, colour=(0.5, 0.5, 0.5), rough: float = 0.85, **kw) -> UsdShade.Material:
        """One of NVIDIA's Base Materials pack (e.g. "Masonry/Concrete_Smooth"), read in place, with
        a plain colour for renderers without MDL (forestgen's `_pack_material`)."""
        mdl = config.path("base_materials") / f"{material}.mdl"
        return self.mdl(name, str(mdl), sub_id=material.split("/")[-1], fallback=dict(colour=colour, rough=rough), **kw)

    def bind(self, prim, name_or_material) -> None:
        bind(prim, self.get(name_or_material) if isinstance(name_or_material, str) else name_or_material)
