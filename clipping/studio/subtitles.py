import html
import importlib.util
import json
import math
import os
import random
import re
import shutil
import string
import subprocess
import textwrap
import time
import urllib.parse
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
import requests
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from PIL import Image, ImageDraw, ImageFont
from yt_dlp import YoutubeDL
from clipping import render_layout_core, subtitle_core, typography_core

def _load_studio_internal_module(file_name: str, module_alias: str):
    module_path = os.path.join(os.path.dirname(__file__), file_name)
    spec = importlib.util.spec_from_file_location(module_alias, module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

FIREFOX_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:148.0) Gecko/20100101 Firefox/148.0"


_helpers = _load_studio_internal_module("helpers.py", "clipping_studio_helpers")
_ffmpeg_utils = _load_studio_internal_module("ffmpeg_utils.py", "clipping_studio_ffmpeg_utils")
format_seconds = _helpers.format_seconds
escape_ffmpeg_filter_value = _helpers.escape_ffmpeg_filter_value
detect_video_encoder = _ffmpeg_utils.detect_video_encoder
get_ts_encode_args = _ffmpeg_utils.get_ts_encode_args
get_mp4_encode_args = _ffmpeg_utils.get_mp4_encode_args
open_ffmpeg_video_writer = _ffmpeg_utils.open_ffmpeg_video_writer
build_ffmpeg_progress_cmd = _ffmpeg_utils.build_ffmpeg_progress_cmd
run_ffmpeg_with_progress = _ffmpeg_utils.run_ffmpeg_with_progress
utils = _load_studio_internal_module("utils.py", "clipping_studio_utils")
_resize_frame = utils._resize_frame
_get_cv2_interpolation = utils._get_cv2_interpolation
_get_render_dims = utils._get_render_dims
_is_vertical_ratio = utils._is_vertical_ratio
typography = _load_studio_internal_module("typography.py", "clipping_studio_typography")
download_google_font = typography.download_google_font
register_fonts_for_libass = typography.register_fonts_for_libass
siapkan_font_tipografi = typography.siapkan_font_tipografi

def buat_file_ass(
    data_segmen,
    start_clip,
    end_clip,
    nama_file_ass,
    rasio,
    cfg,
    typography_plan=None,
    gunakan_advanced=True,
    get_x_func=None,
    source_dim=None,
    *,
    gaming_split_y=None,
):
    """
    Build and write an Advanced SubStation Alpha (ASS) subtitle file for a video clip.

    Args:
        data_segmen (list): A list of dictionaries containing transcript segments and their timing.
        start_clip (float): The starting timestamp of the clip in the original video (in seconds).
        end_clip (float): The ending timestamp of the clip in the original video (in seconds).
        nama_file_ass (str): The destination file path to save the generated ASS file.
        rasio (str): The target aspect ratio ('9:16' or '16:9').
        cfg: Runtime configuration object specifying styling, fonts, and render settings.
        typography_plan (list, optional): A list of dictionaries specifying emphasis and animation for specific words. Defaults to None.
        gunakan_advanced (bool, optional): Whether to use advanced positioning and animations. Defaults to True.
        get_x_func (callable, optional): A function taking a timestamp and returning the X-coordinate for dynamic tracking.
        source_dim (tuple, optional): Source video dimension tuple `(width, height)`.
        gaming_split_y (int, optional): Webcam/gameplay boundary in output pixels.

    Returns:
        None

    Side Effects:
        Writes formatting and subtitle event data to the local file specified by `nama_file_ass`.

    Raises:
        FileNotFoundError: If advanced mode is used and the configured font files are missing from the font directory.
    """
    if typography_plan is None:
        typography_plan = []

    typo_dict = {}
    for plan in typography_plan:
        clean_word = plan.get("kata_utama", "").lower().strip(string.punctuation)
        typo_dict[clean_word] = plan

    pakai_advanced = cfg.use_advanced_text and gunakan_advanced
    pakai_karaoke = cfg.use_karaoke_effect

    outline_val = 3 if pakai_karaoke else 0.2
    shadow_val = 2.5 if pakai_karaoke else 0.2

    daftar_font = cfg.daftar_font
    gaya = cfg.gaya_font_aktif
    font_dir = cfg.font_dir

    faces = daftar_font[gaya]
    font_utama = faces["utama"]["nama"]

    vertical = _is_vertical_ratio(rasio)
    scales = render_layout_core.emphasis_scales(
        cfg.scale_kata_khusus_916 if vertical else cfg.scale_kata_khusus_169
    )
    warna_khusus = cfg.warna_kata_khusus

    def fmt_time(d):
        return f"{int(d // 3600)}:{int((d % 3600) // 60):02d}:{int(d % 60):02d}.{int((d - int(d)) * 100):02d}"

    play_res_x, play_res_y = _get_render_dims(cfg, rasio, source_h=source_dim[1] if source_dim else 1080)
    
    if vertical:
        size, alignment, bottom = cfg.ass_font_916, cfg.ass_align_916, cfg.ass_margin_916
    elif rasio == "split":
        size, alignment, bottom = cfg.ass_font_169, 5, 0
    else:
        size, alignment, bottom = cfg.ass_font_169, cfg.ass_align_169, cfg.ass_margin_169
    font_sz, align, margin_v, margin_lr = render_layout_core.caption_layout(
        rasio, play_res_y, font_size=size, align=alignment, margin=bottom,
    )
    # Only a real split supplies a boundary. Center the whole caption at that
    # height, leaving room for the text even for extreme manual panel sizes.
    split_caption = gaming_split_y is not None and 0 < gaming_split_y < play_res_y
    if split_caption:
        align, margin_v = 5, 0

    header = (
        f"[Script Info]\n"
        f"PlayResX: {play_res_x}\n"
        f"PlayResY: {play_res_y}\n"
        f"WrapStyle: 1\n"
        f"ScriptType: v4.00+\n"
        f"ScaledBorderAndShadow: yes\n\n"
        f"[V4+ Styles]\n"
        f"Format: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{font_utama},{font_sz},&H00FFFFFF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,{outline_val},{shadow_val},{align},{margin_lr},{margin_lr},{margin_v},1\n\n"
        f"[Events]\n"
        f"Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    def cek_font_di_folder(nama_file, min_valid_size=1000):
        path = os.path.join(font_dir, nama_file)
        return os.path.exists(path) and os.path.getsize(path) > min_valid_size

    if not pakai_advanced:
        placement = ""
        if split_caption:
            half = (font_sz + 1) // 2
            center_y = max(half, min(gaming_split_y, play_res_y - half))
            placement = rf"{{\pos({play_res_x // 2},{center_y})}}"
        with open(nama_file_ass, "w", encoding="utf-8") as f:
            f.write(header)
            for seg in data_segmen:
                seg_s = max(0, seg["start"] - start_clip)
                seg_e = min(end_clip - start_clip, seg["end"] - start_clip)
                if seg_s >= seg_e:
                    continue

                times = [(w["start"] - start_clip, w["end"] - start_clip) for w in seg["words"]]
                windows = subtitle_core.karaoke_windows(times, 0, end_clip - start_clip, hold_until_next=True)
                for i, (w_s, w_e) in enumerate(windows):
                    if w_s < w_e:
                        text_parts = []
                        for j, x in enumerate(seg["words"]):
                            if pakai_karaoke:
                                if j == i:
                                    text_parts.append(
                                        f"{{\\c&H00FFFF&}}{x['word']}{{\\c&HFFFFFF&}}"
                                    )
                                else:
                                    text_parts.append(x["word"])
                            else:
                                if j <= i:
                                    text_parts.append(x["word"])
                                else:
                                    text_parts.append(
                                        f"{{\\alpha&HFF&}}{x['word']}{{\\alpha&H00&}}"
                                    )

                        f.write(
                            f"Dialogue: 0,{fmt_time(w_s)},{fmt_time(w_e)},Default,,0,0,0,,{placement}{' '.join(text_parts)}\n"
                        )
        return

    # Advanced typography mode
    font_cache = {}

    def get_cached_font(f_info, scale_val):
        key = (f_info["file"], scale_val)
        if key not in font_cache:
            f_file = f_info["file"]
            f_path = os.path.join(font_dir, f_file)

            if not cek_font_di_folder(f_file):
                raise FileNotFoundError(f"Font tidak ditemukan: {f_path}")

            font_cache[key] = ImageFont.truetype(
                f_path,
                int(font_sz * (scale_val / 100.0)),
            )
        return font_cache[key]

    def measure_words(words):
        for index, word in enumerate(words):
            text = word["word"]
            item = typo_dict.get(text.lower().strip(string.punctuation))
            style = typography_core.emphasis(item, faces, scales)
            font = get_cached_font(style.face, style.scale)
            raw_width = font.getlength(text) if hasattr(font, "getlength") else len(text) * (20 if item else 15)
            yield typography_core.WordBox(index, text, style, raw_width * 0.95,
                                          font_sz * (style.scale / 100.0), font_sz * 0.25)

    max_line_width = play_res_x - (margin_lr * 2)
    line_spacing = 15
    anchor = 5 if split_caption else 2
    with open(nama_file_ass, "w", encoding="utf-8") as f:
        f.write(header)
        for seg in data_segmen:
            seg_s = max(0, seg["start"] - start_clip)
            seg_e = min(end_clip - start_clip, seg["end"] - start_clip)
            if seg_s >= seg_e:
                continue

            times = [(w["start"] - start_clip, w["end"] - start_clip) for w in seg["words"]]
            windows = list(subtitle_core.karaoke_windows(times, seg_s, seg_e)) if pakai_karaoke else times
            lines = list(typography_core.wrap_words(measure_words(seg["words"]), max_line_width))
            stack_height = sum(line.height for line in lines) + (len(lines) - 1) * line_spacing
            if split_caption:
                current_y = max(0, min(gaming_split_y - stack_height / 2, play_res_y - stack_height))
            elif rasio == "split":
                current_y = (play_res_y - stack_height) / 2
            else:
                current_y = play_res_y - margin_v - stack_height

            for line in lines:
                center = play_res_x / 2
                if not split_caption and get_x_func and cfg.dev_mode and source_dim:
                    ref = max(0, windows[line.first_index][0]) + start_clip
                    center = get_x_func(ref) * (play_res_x / source_dim[0])
                start_x = center - line.width / 2
                line_y = current_y + (line.height / 2 if split_caption else line.height)
                for box, offset in line.words:
                    x, y = int(start_x + offset + box.width / 2), int(line_y)
                    begin, stop = windows[box.index]
                    start_ms = int((max(0, begin) - seg_s) * 1000)
                    style = box.emphasis
                    color = rf"\c&H{typography_core.WHITE}&"
                    if pakai_karaoke:
                        end_ms = int((min(end_clip - start_clip, stop) - seg_s) * 1000)
                        pos = typography_core.position(x, y)
                        tags = typography_core.karaoke_tags(style.scale, start_ms, end_ms)
                    else:
                        if style.is_keyword:
                            color = rf"\c{warna_khusus}"
                        pos, tags = typography_core.plain_tags(style, x, y, rise=30, delay_ms=start_ms)

                    event = rf"{{\an{anchor}{pos}{style.font_tag()}{color}{tags}}}{box.text}"
                    f.write(f"Dialogue: 0,{fmt_time(seg_s)},{fmt_time(seg_e)},Default,,0,0,0,,{event}\n")
                current_y += line.height + line_spacing
