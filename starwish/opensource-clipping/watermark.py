"""Watermark settings shared by the harness and FFmpeg renderer."""

from pathlib import Path
import re
import runpy
from types import SimpleNamespace
import warnings

POSITIONS = ("top-left", "top-center", "top-right", "center-left", "center",
             "center-right", "bottom-left", "bottom-center", "bottom-right")
DEFAULT_POSITION = "top-right"
DEFAULT_OPACITY = 70
DEFAULT_SCALE = 15


def normalize_watermark(value, *, short_edge=None):
    if (not isinstance(value, dict) or ("text" in value) == ("image" in value)
            or value.keys() - {"text", "image", "position", "opacity", "scale", "padding", "font_size"}):
        raise ValueError("Supply exactly one of watermark.text or watermark.image.")
    position = value.get("position", DEFAULT_POSITION)
    if position not in POSITIONS:
        raise ValueError("Unknown watermark.position.")
    opacity = value.get("opacity", DEFAULT_OPACITY)
    if type(opacity) is not int or not 1 <= opacity <= 100:
        raise ValueError("watermark.opacity must be an integer between 1 and 100.")
    settings = {"position": position, "opacity": opacity}
    # An omitted margin follows the output resolution on reuse. Zero is flush.
    if "padding" in value:
        padding = value["padding"]
        if type(padding) is not int or padding < 0:
            raise ValueError("watermark.padding must be a non-negative integer in pixels.")
        # In source mode the renderer checks the actual edge after probing the MP4.
        if short_edge not in (None, "source") and 2 * padding >= short_edge:
            raise ValueError("watermark.padding must be less than half the shorter output edge.")
        settings["padding"] = padding
    if "image" in value:
        if "font_size" in value:
            raise ValueError("watermark.font_size only applies to text.")
        name = value["image"]
        if not isinstance(name, str) or not re.fullmatch(r"[\w-][\w .-]*\.[pP][nN][gG]", name):
            raise ValueError("watermark.image must be a PNG attachment basename.")
        scale = value.get("scale", DEFAULT_SCALE)
        if type(scale) is not int or not 1 <= scale <= 100:
            raise ValueError("watermark.scale must be an integer between 1 and 100.")
        return {"image": name, **settings, "scale": scale}
    if "scale" in value:
        raise ValueError("watermark.scale only applies to an image.")
    text = value["text"]
    if not isinstance(text, str) or not text.strip() or len(text) > 80 or not text.isprintable():
        raise ValueError("watermark.text must contain 1 to 80 printable characters on one line.")
    if "font_size" in value:
        size = value["font_size"]
        if type(size) is not int or size < 0:
            raise ValueError("watermark.font_size must be a non-negative integer in pixels.")
        settings["font_size"] = size
    return {"text": text.strip(), **settings}


def _padding(settings, width, height):
    return settings.get("padding", round(min(width, height) * 0.02))


def load_png(path):
    """Decode one static PNG in the workspace. Never pass an attachment path to a filter."""
    from PIL import Image

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path, formats=["PNG"]) as image:
                if image.is_animated:
                    raise ValueError("watermark.image must be a static PNG.")
                image.verify()
            with Image.open(path, formats=["PNG"]) as image:
                rgba = image.convert("RGBA")
    except (OSError, SyntaxError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ValueError("Cannot decode watermark.image. Supply a valid static PNG.") from exc
    if not rgba.getchannel("A").getbbox():
        raise ValueError("watermark.image is completely transparent.")
    return rgba


def take_logo(files, root, name):
    """Remove the named logo from the source candidates before video selection."""
    matches = [p for p in files if p.name == name]
    if (len(matches) != 1 or matches[0].is_symlink() or not matches[0].is_file()
            or not matches[0].resolve().is_relative_to(root.resolve())):
        raise ValueError("Attach exactly one PNG matching watermark.image.")
    files.remove(matches[0])
    return load_png(matches[0])


def image_overlay(settings, rgba, stage, width, height, input_index):
    """Prepare the Studio logo once, then let FFmpeg repeat it on the video clock."""
    from PIL import Image

    agent = Path(__file__).resolve().parent
    root = agent if (agent / "clipping").is_dir() else agent.parents[1]
    studio = runpy.run_path(str(root / "clipping" / "studio" / "watermark.py"))
    padding = _padding(settings, width, height)
    # The attachment was decoded above. Reuse Studio's sizing and anchor math.
    renderer = studio["ImageWatermarkRenderer"](SimpleNamespace(
        watermark_scale=settings["scale"], watermark_opacity=settings["opacity"],
        watermark_position=settings["position"], watermark_padding=padding))
    max_w, max_h = width - 2 * padding, height - 2 * padding
    target_h = max(8, int(height * settings["scale"] / 100))
    if target_h > max_h or target_h * rgba.width > max_w * rgba.height:
        # Limit oversized logos before resizing to avoid clipping wide wordmarks.
        factor = min(max_w / rgba.width, max_h / rgba.height)
        size = (max(1, int(rgba.width * factor)), max(1, int(rgba.height * factor)))
        scaled = rgba.resize(size, Image.Resampling.LANCZOS)
    else:
        scaled = renderer._scale_image(rgba, height)
    x, y = renderer._calculate_position(width, height, *scaled.size)
    scaled.putalpha(scaled.getchannel("A").point(lambda alpha: int(alpha * renderer.opacity)))
    scaled.info.clear()
    path = stage / "watermark.png"
    scaled.save(path)
    args = ["-protocol_whitelist", "file", "-f", "image2", "-pattern_type", "none",
            "-framerate", "30", "-c:v", "png", "-i", str(path.resolve())]
    graph = (f"[picture];[picture][{input_index}:v:0]overlay=x={x}:y={y}:"
             "eof_action=repeat:repeatlast=1:alpha=straight")
    return args, graph


def drawtext_filter(settings, stage, width, height):
    # FFmpeg reads literal UTF-8 text, including %, quotes and filter punctuation.
    (stage / "watermark.txt").write_text(settings["text"], encoding="utf-8")
    position = settings["position"]
    vertical, _, horizontal = position.partition("-")
    padding = _padding(settings, width, height)
    x = {"left": str(padding), "right": f"w-tw-{padding}"}.get(horizontal, "(w-tw)/2")
    y = {"top": str(padding), "bottom": f"h-th-{padding}"}.get(vertical, "(h-th)/2")
    requested = settings.get("font_size") or round(height * 0.03)
    size = min(requested, height - 2 * padding, int((width - 2 * padding) / (1.25 * len(settings["text"]))))
    if size < 1:
        raise ValueError("Reduce watermark.padding or use shorter watermark.text to fit the output.")
    alpha = settings["opacity"] / 100
    # Keep the original contrast: 70% lettering has a 50% outline.
    border_alpha = alpha * 5 / 7
    return (f"drawtext=textfile=watermark.txt:expansion=none:font='DejaVu Sans':fontsize={size}:"
            f"fontcolor=white@{alpha:g}:borderw=1:bordercolor=black@{border_alpha:g}:x={x}:y={y}")
