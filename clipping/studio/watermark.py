"""
clipping.studio.watermark — Watermark Overlay Engine

Modul modular untuk menambahkan watermark pada frame video.
Mendukung watermark teks dan watermark gambar (PNG, JPG, JPEG, WEBP)
dengan auto-scaling, transparansi, dan 9 posisi anchor.

Usage (dipanggil per-frame dari renderer):
    from clipping.studio.watermark import apply_watermark
    frame = apply_watermark(frame, cfg)
"""

import os
from abc import ABC, abstractmethod

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from clipping import watermark_core


# ==============================================================================
# CONSTANTS & VALIDATION
# ==============================================================================

VALID_POSITIONS = list(watermark_core.POSITIONS)
DEFAULT_OPACITY = watermark_core.DEFAULT_OPACITY
DEFAULT_POSITION = "center-right"
DEFAULT_PADDING = 0
DEFAULT_FONT_SIZE = 0  # 0 = auto (3% of frame height)


def validate_watermark_config(cfg):
    """
    Validasi parameter watermark di config.
    Raise ValueError jika ada yang tidak valid.
    """
    if not getattr(cfg, "watermark_enabled", False):
        return

    wm_text = getattr(cfg, "watermark_text", None)
    wm_image = getattr(cfg, "watermark_image", None)

    if not wm_text and not wm_image:
        raise ValueError(
            "❌ --watermark membutuhkan --text atau --image. "
            "Contoh: --watermark --text \"Nama Watermark\""
        )

    opacity = getattr(cfg, "watermark_opacity", DEFAULT_OPACITY)
    if not (1 <= opacity <= 100):
        raise ValueError(
            f"❌ --opacity harus antara 1-100, diberikan: {opacity}"
        )

    position = getattr(cfg, "watermark_position", DEFAULT_POSITION)
    if position not in VALID_POSITIONS:
        raise ValueError(
            f"❌ --position '{position}' tidak valid. "
            f"Pilihan: {', '.join(VALID_POSITIONS)}"
        )

    padding = getattr(cfg, "watermark_padding", DEFAULT_PADDING)
    if padding < 0:
        raise ValueError(
            f"❌ --padding tidak boleh negatif, diberikan: {padding}"
        )

    font_size = getattr(cfg, "watermark_font_size", DEFAULT_FONT_SIZE)
    if font_size < 0:
        raise ValueError(
            f"❌ --watermark-font-size tidak boleh negatif, diberikan: {font_size}"
        )

    if wm_image:
        if not os.path.exists(wm_image):
            raise ValueError(
                f"❌ File watermark image tidak ditemukan: {wm_image}"
            )
        valid_exts = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff")
        if not wm_image.lower().endswith(valid_exts):
            raise ValueError(
                f"❌ Format file watermark tidak didukung: {wm_image}. "
                f"Format yang didukung: {', '.join(valid_exts)}"
            )

    scale = getattr(cfg, "watermark_scale", watermark_core.DEFAULT_SCALE)
    if not (1 <= scale <= 100):
        raise ValueError(
            f"❌ --watermark-scale harus antara 1-100, diberikan: {scale}"
        )


# ==============================================================================
# BASE CLASS
# ==============================================================================


class WatermarkRenderer(ABC):
    """Abstract base class untuk semua jenis watermark renderer."""

    def __init__(self, cfg):
        self.opacity = getattr(cfg, "watermark_opacity", DEFAULT_OPACITY) / 100.0
        self.position = getattr(cfg, "watermark_position", DEFAULT_POSITION)
        self.padding = getattr(cfg, "watermark_padding", DEFAULT_PADDING)
        self._overlay_cache = {}

    def _calculate_position(self, frame_w, frame_h, wm_w, wm_h):
        return watermark_core.coordinates(self.position, self.padding, (frame_w, frame_h), (wm_w, wm_h))

    def _cache_overlay(self, frame_size, overlay):
        watermark_core.apply_opacity(overlay, self.opacity)
        x, y = self._calculate_position(*frame_size, *overlay.size)
        self._overlay_cache[frame_size] = overlay, x, y

    def _composite(self, frame, frame_size):
        overlay, x, y = self._overlay_cache[frame_size]
        frame_w, frame_h = frame_size
        w, h = min(overlay.width, frame_w - x), min(overlay.height, frame_h - y)
        if w <= 0 or h <= 0:
            return frame
        if (w, h) != overlay.size:
            overlay = overlay.crop((0, 0, w, h))
        region = frame[y:y + h, x:x + w]
        background = Image.fromarray(cv2.cvtColor(region, cv2.COLOR_BGR2RGBA))
        result = Image.alpha_composite(background, overlay)
        region[:] = cv2.cvtColor(np.asarray(result), cv2.COLOR_RGBA2BGR)
        return frame

    @abstractmethod
    def render(self, frame):
        """
        Apply watermark ke frame OpenCV (BGR).

        Args:
            frame: numpy array BGR dari OpenCV.

        Returns:
            numpy array BGR dengan watermark ter-overlay.
        """
        pass


# ==============================================================================
# TEXT WATERMARK (Fase 1)
# ==============================================================================


class TextWatermarkRenderer(WatermarkRenderer):
    """
    Render watermark teks menggunakan PIL untuk kualitas font yang baik.
    Font di-cache setelah load pertama untuk performa per-frame.
    """

    def __init__(self, cfg):
        super().__init__(cfg)
        self.text = getattr(cfg, "watermark_text", "")
        self.font_size_setting = getattr(cfg, "watermark_font_size", DEFAULT_FONT_SIZE)
        self._font_cache = {}  # Cache font per size

        # Cari font Montserrat dari project (sudah digunakan oleh subtitle system)
        base_dir = getattr(cfg, "base_dir", os.getcwd())
        font_dir = getattr(cfg, "font_dir", os.path.join(base_dir, "custom_fonts"))

        self._font_path = None
        # Prioritas: Montserrat-Black > Montserrat-Regular > fallback
        for font_file in ["Montserrat-Black.ttf", "Montserrat-Regular.ttf"]:
            candidate = os.path.join(font_dir, font_file)
            if os.path.exists(candidate):
                self._font_path = candidate
                break

    def _get_font(self, size):
        """Get PIL font object, cached per size."""
        if size not in self._font_cache:
            if self._font_path and os.path.exists(self._font_path):
                self._font_cache[size] = ImageFont.truetype(self._font_path, size)
            else:
                # Fallback to PIL default
                try:
                    self._font_cache[size] = ImageFont.truetype("arial.ttf", size)
                except OSError:
                    self._font_cache[size] = ImageFont.load_default()
        return self._font_cache[size]

    def _compute_font_size(self, frame_h):
        """Hitung font size: gunakan setting jika > 0, atau auto (3% tinggi frame, min 16px)."""
        if self.font_size_setting > 0:
            return self.font_size_setting
        return max(16, int(frame_h * watermark_core.AUTO_FONT_RATIO))

    def render(self, frame):
        """Apply text watermark ke frame BGR."""
        if not self.text:
            return frame

        frame_h, frame_w = frame.shape[:2]
        cache_key = (frame_w, frame_h)

        if cache_key not in self._overlay_cache:
            font_size = self._compute_font_size(frame_h)
            font = self._get_font(font_size)

            # Ukur teks menggunakan PIL
            dummy_img = Image.new("RGBA", (1, 1), (0, 0, 0, 0))
            draw = ImageDraw.Draw(dummy_img)
            bbox = draw.textbbox((0, 0), self.text, font=font)
            text_w = bbox[2] - bbox[0]
            text_h = bbox[3] - bbox[1]

            # Tambah sedikit margin internal
            margin = max(4, font_size // 8)
            wm_w = text_w + margin * 2
            wm_h = text_h + margin * 2

            # Render teks ke RGBA overlay
            overlay_rgba = Image.new("RGBA", (wm_w, wm_h), (0, 0, 0, 0))
            overlay_draw = ImageDraw.Draw(overlay_rgba)

            # Teks putih dengan shadow halus untuk readability
            shadow_offset = max(1, font_size // 30)
            # Shadow
            overlay_draw.text(
                (margin + shadow_offset, margin + shadow_offset - bbox[1]),
                self.text,
                font=font,
                fill=(0, 0, 0, 180),
            )
            # Main text
            overlay_draw.text(
                (margin, margin - bbox[1]),
                self.text,
                font=font,
                fill=(255, 255, 255, 255),
            )

            self._cache_overlay(cache_key, overlay_rgba)

        return self._composite(frame, cache_key)


# ==============================================================================
# IMAGE WATERMARK (Fase 2)
# ==============================================================================


class ImageWatermarkRenderer(WatermarkRenderer):
    """
    Render watermark gambar (PNG, JPG, JPEG, WEBP, dll).

    Fitur:
    - Memuat gambar watermark dan meng-convert ke RGBA (mendukung transparansi PNG).
    - Auto-scale berdasarkan --watermark-scale (persentase tinggi frame).
    - Alpha compositing dengan opacity yang bisa diatur.
    - Cache per ukuran frame untuk performa per-frame yang optimal.
    """

    DEFAULT_SCALE = watermark_core.DEFAULT_SCALE

    def __init__(self, cfg):
        super().__init__(cfg)
        self.image_path = getattr(cfg, "watermark_image", None)
        self.scale_pct = getattr(cfg, "watermark_scale", self.DEFAULT_SCALE)

        # Load source image sebagai RGBA saat inisialisasi
        self._source_rgba = None
        if self.image_path and os.path.exists(self.image_path):
            try:
                with Image.open(self.image_path) as img:
                    self._source_rgba = img.convert("RGBA")
            except Exception as e:
                print(f"⚠️ Gagal memuat watermark image: {self.image_path} — {e}")
                self._source_rgba = None

    def _scale_image(self, source_rgba, target_h):
        return watermark_core.scale_logo(source_rgba, target_h, self.scale_pct)

    def render(self, frame):
        """Apply image watermark ke frame BGR."""
        if self._source_rgba is None:
            return frame

        height, width = frame.shape[:2]
        key = (width, height)
        if key not in self._overlay_cache:
            self._cache_overlay(key, self._scale_image(self._source_rgba, height))
        return self._composite(frame, key)


# ==============================================================================
# FACTORY & PUBLIC API
# ==============================================================================


def create_watermark_renderer(cfg):
    """
    Factory function: buat renderer yang tepat berdasarkan config.

    Returns:
        WatermarkRenderer | None: Renderer instance, atau None jika watermark tidak aktif.
    """
    if not getattr(cfg, "watermark_enabled", False):
        return None

    wm_text = getattr(cfg, "watermark_text", None)
    wm_image = getattr(cfg, "watermark_image", None)

    if wm_text:
        return TextWatermarkRenderer(cfg)
    elif wm_image:
        return ImageWatermarkRenderer(cfg)

    return None


# Module-level cached renderer instance per cfg identity
_renderer_cache = {}


def apply_watermark(frame, cfg):
    """
    Apply watermark ke frame OpenCV (BGR).
    Dipanggil per-frame dari renderer. Renderer di-cache untuk performa.

    Args:
        frame: numpy array BGR dari OpenCV.
        cfg: Config namespace dengan watermark settings.

    Returns:
        numpy array BGR (modified in-place jika watermark aktif).
    """
    if not getattr(cfg, "watermark_enabled", False):
        return frame

    # Cache renderer per cfg object identity
    cfg_id = id(cfg)
    if cfg_id not in _renderer_cache:
        _renderer_cache[cfg_id] = create_watermark_renderer(cfg)

    renderer = _renderer_cache[cfg_id]
    if renderer is None:
        return frame

    return renderer.render(frame)
