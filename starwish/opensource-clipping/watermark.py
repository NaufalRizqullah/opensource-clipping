"""Text watermark settings shared by the harness and FFmpeg renderer."""

POSITIONS = ("top-left", "top-center", "top-right", "center-left", "center",
             "center-right", "bottom-left", "bottom-center", "bottom-right")
DEFAULT_POSITION = "top-right"
DEFAULT_OPACITY = 70


def normalize_watermark(value):
    if not isinstance(value, dict) or "text" not in value or value.keys() - {"text", "position", "opacity"}:
        raise ValueError("watermark requires text and accepts optional position and opacity.")
    text = value["text"]
    if not isinstance(text, str) or not text.strip() or len(text) > 80 or not text.isprintable():
        raise ValueError("watermark.text must contain 1 to 80 printable characters on one line.")
    position = value.get("position", DEFAULT_POSITION)
    if position not in POSITIONS:
        raise ValueError("Unknown watermark.position.")
    opacity = value.get("opacity", DEFAULT_OPACITY)
    if type(opacity) is not int or not 1 <= opacity <= 100:
        raise ValueError("watermark.opacity must be an integer between 1 and 100.")
    return {"text": text.strip(), "position": position, "opacity": opacity}


def drawtext_filter(settings, stage, width, height):
    # FFmpeg reads literal UTF-8 text, including %, quotes and filter punctuation.
    (stage / "watermark.txt").write_text(settings["text"], encoding="utf-8")
    position = settings["position"]
    vertical, _, horizontal = position.partition("-")
    padding = round(min(width, height) * 0.02)
    x = {"left": str(padding), "right": f"w-tw-{padding}"}.get(horizontal, "(w-tw)/2")
    y = {"top": str(padding), "bottom": f"h-th-{padding}"}.get(vertical, "(h-th)/2")
    size = min(round(height * 0.03), int((width - 2 * padding) / (1.25 * len(settings["text"]))))
    alpha = settings["opacity"] / 100
    # Keep the original contrast: 70% lettering has a 50% outline.
    border_alpha = alpha * 5 / 7
    return (f"drawtext=textfile=watermark.txt:expansion=none:font='DejaVu Sans':fontsize={size}:"
            f"fontcolor=white@{alpha:g}:borderw=1:bordercolor=black@{border_alpha:g}:x={x}:y={y}")
