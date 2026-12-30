"""Locked source-pixel decisions. No detector is imported while validating or rendering."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from clipping import gaming_split as gaming
from clipping.contracts import DEFAULT_TOP_RATIO, parse_facecam_roi, validate_layout
from clipping.render_layout_core import ASPECT_RATIOS, dimensions


class View(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    mode: Literal["original", "center", "manual", "auto", "gaming-split"] = "center"
    crop: str | None = Field(None, max_length=27)
    facecam_roi: str = Field("auto", max_length=27)
    detected: str | None = Field(None, max_length=27)
    top_ratio: float = DEFAULT_TOP_RATIO
    auto_facecam_height: bool = False
    game_crop: Literal["1:1", "3:4"] = "1:1"


class Framing(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    ratio: Literal["9:16", "16:9", "1:1", "3:4", "4:5"]
    render_height: str = Field(pattern=r"^(source|[1-9][0-9]{1,3})$")
    source_width: int = Field(gt=0)
    source_height: int = Field(gt=0)
    default: View = Field(default_factory=View)
    overrides: dict[str, View] = Field(default_factory=dict, max_length=128)

    def recut(self, cuts, copies):
        views = {c.id: self.overrides[copies.get(c.id, c.id)] for c in cuts
                 if copies.get(c.id, c.id) in self.overrides}
        return self.model_copy(update={"overrides": views})

    def resolve(self, meta, cuts):
        source = oriented(meta)
        if source != (self.source_width, self.source_height):
            raise ValueError("Ukuran bingkai berbeda dari sumber setelah rotasi.")
        edge = source[1] if self.render_height == "source" else int(self.render_height)
        output = dimensions(self.ratio, edge, ties_up=True)
        if min(output) < 16 or max(output) > 8192 or output[0]*output[1] > 8192*4320:
            raise ValueError("Ukuran ekspor di luar batas. Pilih resolusi lain.")
        if not cuts or self.overrides.keys() - {cut.id for cut in cuts}:
            raise ValueError("Bagian bingkai tidak ditemukan.")
        common = resolve_view(self.default, self.ratio, source, output)
        views = {key: resolve_view(view, self.ratio, source, output)
                 for key, view in self.overrides.items()}
        return output, {cut.id: views.get(cut.id, common) for cut in cuts}


def oriented(meta):
    rotation = meta.get("rotation", 0)
    if rotation % 90:
        raise ValueError("Rotasi sumber harus kelipatan 90 derajat.")
    w, h = meta["width"], meta["height"]
    return (h, w) if rotation % 180 else (w, h)


def rectangle(value, source):
    box = parse_facecam_roi(value)
    if not box:
        raise ValueError("Tentukan kotak dalam piksel sumber.")
    gaming.check_bounds(box, source)
    return gaming.Rect(*box)


def resolve_view(view, ratio, source, output):
    split = view.mode == "gaming-split"
    validate_layout("gaming-split" if split else "standard", ratio, view.facecam_roi,
                    view.top_ratio, view.game_crop, auto_facecam_height=view.auto_facecam_height)
    if (view.crop is not None) != (view.mode == "manual"):
        raise ValueError("Kotak crop hanya untuk mode manual.")
    if view.detected is not None and not (view.mode == "auto" or split and view.facecam_roi == "auto"):
        raise ValueError("Hasil deteksi hanya untuk mode otomatis.")
    detected = rectangle(view.detected, source) if view.detected else None
    if split:
        auto = view.facecam_roi == "auto"
        roi = detected if auto else rectangle(view.facecam_roi, source)
        return gaming.plan(source, output, roi, view.top_ratio, view.game_crop,
                           fit_camera=auto, auto_height=view.auto_facecam_height)
    if view.mode == "original":
        return None  # keep already rendered split screen, speaker changes and effects
    rw, rh = ASPECT_RATIOS[ratio]
    crop = gaming.Rect(0, 0, *source).center_crop(rw, rh)
    if view.mode == "manual":
        crop = rectangle(view.crop, source)
        if min(crop.width, crop.height) < 16 or abs(crop.width*rh-crop.height*rw) > max(rw, rh):
            raise ValueError("Crop minimal 16 piksel dan harus mengikuti rasio hasil.")
    elif detected:
        x = detected.x + (detected.width-crop.width)//2
        y = detected.y + (detected.height-crop.height)//2
        crop = crop._replace(x=max(0, min(source[0]-crop.width, x)),
                             y=max(0, min(source[1]-crop.height, y)))
    return gaming.Layout(None, crop, 0)


def geometry(layout):
    if layout is None:
        return None
    return dict(camera=layout.camera, game=layout.game, top=layout.top, target=layout.camera_target)
