"""Shared watermark layout and RGBA operations for Studio and Starwish."""

# Row-major order also defines the choices exposed by the CLI and agent.
POSITIONS = (
    "top-left", "top-center", "top-right",
    "center-left", "center", "center-right",
    "bottom-left", "bottom-center", "bottom-right",
)
DEFAULT_OPACITY = 70
DEFAULT_SCALE = 15
AUTO_FONT_RATIO = 0.03


def anchor_values(position, horizontal, vertical):
    """Select left/center/right and top/center/bottom pixels or filter expressions."""
    row, column = divmod(POSITIONS.index(position), 3)
    return horizontal[column], vertical[row]


def coordinates(position, padding, frame_size, overlay_size):
    """Center on unpadded axes, otherwise inset from the selected edge."""
    def offsets(frame, overlay):
        space = frame - overlay
        return padding, max(0, space // 2), max(0, space - padding)

    return anchor_values(position, offsets(frame_size[0], overlay_size[0]),
                         offsets(frame_size[1], overlay_size[1]))


def scale_logo(rgba, frame_height, scale, *, bounds=None):
    """Resize once, optionally fitting the whole logo inside the padded frame."""
    from PIL import Image

    if rgba.height <= 0:
        return rgba.copy()
    height = max(8, int(frame_height * scale / 100))
    width = max(1, int(rgba.width * (height / rgba.height)))
    if bounds is not None:
        max_width, max_height = bounds
        # Check the unrounded aspect ratio before allocating the resized image.
        if height > max_height or height * rgba.width > max_width * rgba.height:
            factor = min(max_width / rgba.width, max_height / rgba.height)
            width = max(1, int(rgba.width * factor))
            height = max(1, int(rgba.height * factor))
    return rgba.resize((width, height), Image.Resampling.LANCZOS)


def apply_opacity(overlay, opacity):
    """Scale existing alpha on a newly prepared RGBA overlay, before caching it."""
    if opacity < 1.0:
        overlay.putalpha(overlay.getchannel("A").point(lambda value: int(value * opacity)))
