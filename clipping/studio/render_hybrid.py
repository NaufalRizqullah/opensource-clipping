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

import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont
from yt_dlp import YoutubeDL

from clipping import framing_core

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
_get_cv2_interpolation = utils._get_cv2_interpolation
_resize_frame = utils._resize_frame
_get_render_dims = utils._get_render_dims
_is_vertical_ratio = utils._is_vertical_ratio
RATIO_MAP = utils.RATIO_MAP

broll = _load_studio_internal_module("broll.py", "clipping_studio_broll")
crop_center_broll = broll.crop_center_broll
face_detection = _load_studio_internal_module("face_detection.py", "clipping_studio_face_detection")
get_face_detector = face_detection.get_face_detector


def _draw_facecam(panel, camera, target, cfg):
    """Center the undistorted camera and extend its colors into any unused space."""
    height, width = panel.shape[:2]
    if target.width != width or target.height != height:
        # Blur a tiny copy so the padding stays inexpensive even at 1080p.
        small = cv2.resize(camera, (48, 32), interpolation=cv2.INTER_AREA)
        background = cv2.GaussianBlur(small, (0, 0), 3)
        cv2.resize(background, (width, height), dst=panel)
    target.pixels(panel)[:] = _resize_frame(camera, (target.width, target.height), cfg)


def _gaming_preview(frame, plan, output_height, cfg, samples, source_time):
    """Show the exact source crops and the nearest sampled detections, without re-running inference."""
    face, camera, game = (65, 210, 255), (155, 236, 65), (255, 192, 67)
    h, w = frame.shape[:2]
    scale = min(1920 / w, 1008 / h)
    width, height = round(w * scale), round(h * scale)
    left, top = (1920 - width) // 2, (1008 - height) // 2
    preview = np.full((1080, 1920, 3), (27, 19, 14), dtype=np.uint8)
    canvas = preview[top:top + height, left:left + width]
    source = cv2.resize(frame, (width, height))
    cv2.convertScaleAbs(source, dst=canvas, alpha=0.32)

    def bounds(box):
        x, y, bw, bh = box
        return (max(0, round(x * scale)), max(0, round(y * scale)),
                min(width, round((x + bw) * scale)), min(height, round((y + bh) * scale)))

    regions = [(plan.game, game)]
    if plan.camera:
        regions.append((plan.camera, camera))
    for rect, color in regions:
        x, y, right, bottom = bounds(rect)
        canvas[y:bottom, x:right] = source[y:bottom, x:right]
        cv2.rectangle(canvas, (x, y), (right - 1, bottom - 1), color, 6)

    detector = "Manual" if cfg.facecam_roi != "auto" else (
        "YOLO" if cfg.face_detector == "yolo" else "MediaPipe")
    if samples:
        timestamp, boxes = min(samples, key=lambda sample: abs(source_time - sample[0]))
        detector += f"   {timestamp:.2f}s"
        for box in boxes:
            x, y, right, bottom = bounds(box)
            cv2.rectangle(canvas, (x, y), (right - 1, bottom - 1), face, 4)

    share = plan.top / output_height
    roi = ":".join(map(str, plan.camera)) if plan.camera else "--"
    crop = cfg.game_crop if plan.camera else "9:16"
    for x, color, text in (
        (76, face, detector),
        (595, camera, f"Facecam  {share:.1%}    {roi}"),
        (1390, game, f"Gameplay  {1 - share:.1%}    {crop}"),
    ):
        cv2.rectangle(preview, (x, 1031), (x + 8, 1057), color, -1)
        cv2.putText(preview, text, (x + 25, 1055), cv2.FONT_HERSHEY_SIMPLEX, 0.96, color, 2, cv2.LINE_AA)
    return preview


def dev_video_path(path):
    stem, ext = os.path.splitext(path)
    return stem + "_dev" + ext


def buat_video_hybrid(
    input_video,
    output_video,
    start_clip,
    end_clip,
    rasio,
    cfg,
    broll_data=None,
    label="Hybrid",
    *,
    gaming_plan=None,
    gaming_samples=None,
    video_encoder=None,
):
    """
    Render a hybrid video combining main footage and b-roll with dynamic panning based on face tracking.

    Args:
        input_video (str): Source video file path.
        output_video (str): Output video file path.
        start_clip (float): Start timestamp in seconds.
        end_clip (float): End timestamp in seconds.
        rasio (str): Output ratio string ('9:16' or '16:9').
        cfg: Configuration object for parameters like deadzones and smoothing factors.
        broll_data (list, optional): Metadata dicts of B-roll timing to overlay.
        label (str, optional): The UI label used for rendering progress output.
        gaming_plan: Fixed source crops shared by the clip's hook and main segments.
        video_encoder: Reuse a previously selected encoder for multiple render passes.

    Returns:
        callable: A lambda `get_x_final(t)` which returns the dynamic X crop position given a timestamp `t`.

    Side Effects:
        Reads frames, runs face detection (YOLO or Mediapipe), and writes processed frames via FFMPEG.
        Loads B-Roll clips and composites them automatically.

    Raises:
        Exceptions are typically handled and may cause a hard exit if critical video rendering fails.
    """
    # =======================================================
    # 🎛️ PARAMETER TUNING KAMERA
    # =======================================================
    STEP_DETEKSI     = cfg.track_step if cfg.track_step is not None else 0.25   # AI mengecek wajah tiap 0.25 detik
    # STEP_DETEKSI     = 0.5   # AI mengecek wajah tiap 0.5 detik
    # STEP_DETEKSI     = max(0.5, (end_clip - start_clip) / 60.0)   # [OLD] AI mengecek wajah tiap max 0.5 atau sepanjang durasi (end_clip - start_clip) detik per menit

    DEADZONE_RATIO = cfg.track_deadzone if cfg.track_deadzone is not None else framing_core.DEFAULT_DEADZONE
    SMOOTH_FACTOR = cfg.track_smooth if cfg.track_smooth is not None else framing_core.DEFAULT_SMOOTHING

    JITTER_THRESHOLD = cfg.track_jitter if cfg.track_jitter is not None else 5     # Abaikan pergeseran di bawah 5 pixel (Anti-getar/Micro-jitter)
    # JITTER_THRESHOLD = 4     # [OLD] Abaikan pergeseran di bawah 4 pixel (Anti-getar/Micro-jitter)

    SNAP_THRESHOLD   = cfg.track_snap if cfg.track_snap is not None else 0.25  # Jika wajah lompat > 25% lebar layar, anggap ganti orang (Hard Cut)
    # SNAP_THRESHOLD   = 0.30  # [NEW; NOT USED] Jika wajah lompat > 30% lebar layar, anggap ganti orang (Hard Cut)
    # =======================================================

    if video_encoder is None:
        video_encoder = detect_video_encoder(cfg)

    skip_tracking = gaming_plan is not None or (
        getattr(cfg, "static_crop", False) and rasio in ["1:1", "3:4", "4:5"]
    )
    if not skip_tracking:
        detector = face_detection.load_yolo(cfg) if cfg.face_detector == "yolo" else get_face_detector(cfg)

    cap = cv2.VideoCapture(input_video)
    orig_fps = cap.get(cv2.CAP_PROP_FPS)
    if math.isnan(orig_fps) or orig_fps == 0:
        orig_fps = 30.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Dynamic crop dimensions based on target ratio
    w_part, h_part = RATIO_MAP.get(rasio, (16, 9))
    if _is_vertical_ratio(rasio):
        crop_w = int(height * w_part / h_part)
        crop_h = height
    else:
        crop_w = width
        crop_h = height
    default_cx = width // 2
    default_cy = height // 2
    duration = end_clip - start_clip

    # FASE 1: DETEKSI WAJAH
    raw_data = []
    current_time = 0.0
    last_detect_percent = -1

    if skip_tracking:
        print(f"🧠 {label} - Static Crop aktif (tanpa face tracking)...", flush=True)
    else:
        print(f"🧠 {label} - Analisa wajah dimulai...", flush=True)

    while current_time <= duration and not skip_tracking:
        cap.set(cv2.CAP_PROP_POS_MSEC, (start_clip + current_time) * 1000)
        ret, frame = cap.read()
        if not ret:
            break

        face_box = None
        largest = max(face_detection.face_boxes(frame, detector, cfg.face_detector),
                      key=lambda box: box[2] * box[3], default=None)
        if largest is not None:
            x, y, w, h = largest
            center_x, center_y = x + w / 2, y + h / 2
            face_box = (x, y, x + w, y + h)

        raw_data.append(
            {
                "time": current_time,
                "cx": center_x if face_box else default_cx,
                "cy": center_y if face_box else default_cy,
                "box": face_box,
            }
        )

        detect_percent = (
            min(100, int((current_time / duration) * 100)) if duration > 0 else 100
        )
        if detect_percent != last_detect_percent:
            print(f"⏳ {label} - Analisa wajah: {detect_percent:3d}%", flush=True)
            last_detect_percent = detect_percent

        current_time += STEP_DETEKSI

    # FASE 2: SMOOTH CAMERA
    smooth_data = framing_core.smooth_track(
        raw_data, radius=crop_w * DEADZONE_RATIO, smoothing=SMOOTH_FACTOR,
        snap_distance=width * (SNAP_THRESHOLD if SNAP_THRESHOLD < 0.1 else 0.08),
    )

    def get_x(t):
        return _get_pos(t)[0]

    def get_box(t):
        if not raw_data:
            return None
        if t <= raw_data[0]["time"]:
            return raw_data[0]["box"]
        if t >= raw_data[-1]["time"]:
            return raw_data[-1]["box"]
        for i in range(len(raw_data) - 1):
            if raw_data[i]["time"] <= t <= raw_data[i + 1]["time"]:
                return raw_data[i]["box"]
        return None

    def _get_pos(t):
        return utils.track_position(smooth_data, t, (default_cx, default_cy))

    def format_seconds(s):
        mins = int(s) // 60
        secs = int(s % 60)
        return f"{mins:02d}:{secs:02d}"

    # FASE 3: RENDER FRAME
    base_out_w, base_out_h = _get_render_dims(cfg, rasio, source_h=height)
    
    # DEV MODE: Force 16:9 to show context or 2648 ultrawide for merge
    gaming = getattr(cfg, "layout", "standard") == "gaming-split"
    dual_output = gaming and getattr(cfg, "dev_mode_with_output", False)
    dev_visualize = _is_vertical_ratio(rasio) and (
        cfg.dev_mode or dual_output or (gaming and getattr(cfg, "dev_mode_with_output_merge", False))
    )
    merge_output = dev_visualize and getattr(cfg, "dev_mode_with_output_merge", False)
    
    if merge_output:
        writer_w, writer_h = 2648, 1220
    elif dev_visualize and not dual_output:
        writer_w, writer_h = 1920, 1080
    else:
        writer_w, writer_h = base_out_w, base_out_h

    writer = open_ffmpeg_video_writer(
        output_video, writer_w, writer_h, orig_fps, video_encoder
    )

    dev_writer = None
    broll_caps = []
    try:
        if dual_output:
            dev_writer = open_ffmpeg_video_writer(
                dev_video_path(output_video), 1920, 1080, orig_fps, video_encoder
            )
        broll_caps.extend(broll.open_overlays(broll_data, start_clip, end_clip))
        cap.set(cv2.CAP_PROP_POS_MSEC, start_clip * 1000)
        frame_count = 0
        last_render_percent = -1

        print(f"🎬 {label} - Render frame dimulai...", flush=True)

        while True:
            ret, frame_utama = cap.read()
            if not ret:
                break

            t = frame_count / orig_fps
            if t > duration:
                break

            # --- 1. ALWAYS CREATE CROPPED OUTPUT ---
            if gaming_plan is not None:
                top = gaming_plan.top
                frame_normal = np.empty((base_out_h, base_out_w, 3), dtype=frame_utama.dtype)
                if top:
                    _draw_facecam(frame_normal[:top], gaming_plan.camera.pixels(frame_utama),
                                  gaming_plan.camera_target, cfg)
                frame_normal[top:] = _resize_frame(
                    gaming_plan.game.pixels(frame_utama), (base_out_w, base_out_h - top), cfg)
            elif _is_vertical_ratio(rasio):
                # Vertical/square ratios: face-tracked crop
                cx_base, cy_base = _get_pos(t)
                x1_crop = int(max(0, min(cx_base - crop_w // 2, width - crop_w)))
                y1_crop = int(max(0, min(cy_base - crop_h // 2, height - crop_h)))
                cropped = frame_utama[y1_crop : y1_crop + crop_h, x1_crop : x1_crop + crop_w]
                frame_normal = _resize_frame(cropped, (base_out_w, base_out_h))
            else:
                # 16:9 landscape: fit-to-height with letterbox (no stretch)
                cx_base, cy_base = default_cx, default_cy
                src_h, src_w = frame_utama.shape[:2]
                src_ratio = src_w / src_h
                out_ratio = base_out_w / base_out_h

                if abs(src_ratio - out_ratio) < 0.01:
                    # Source already matches target ratio — direct resize
                    frame_normal = _resize_frame(frame_utama, (base_out_w, base_out_h))
                else:
                    # Fit source into target canvas, maintaining aspect ratio
                    frame_normal = np.zeros((base_out_h, base_out_w, 3), dtype=np.uint8)
                    if src_ratio > out_ratio:
                        # Source is wider — fit to width, pad top/bottom
                        fit_w = base_out_w
                        fit_h = int(base_out_w / src_ratio)
                        if fit_h % 2 != 0:
                            fit_h += 1
                        resized = _resize_frame(frame_utama, (fit_w, fit_h))
                        y_off = (base_out_h - fit_h) // 2
                        frame_normal[y_off : y_off + fit_h, :] = resized
                    else:
                        # Source is taller (e.g. 9:16 source) — fit to height, pad left/right
                        fit_h = base_out_h
                        fit_w = int(base_out_h * src_ratio)
                        if fit_w % 2 != 0:
                            fit_w += 1
                        resized = _resize_frame(frame_utama, (fit_w, fit_h))
                        x_off = (base_out_w - fit_w) // 2
                        frame_normal[:, x_off : x_off + fit_w] = resized

            # Base target for filtering (e.g. B-Roll applies to the normal output)
            frame_terpilih = frame_normal

            # --- 2. CREATE DEV CONTEXT FRAME IF ACTIVE ---
            frame_dev = None
            if dev_visualize and gaming_plan is not None:
                frame_dev = _gaming_preview(
                    frame_utama, gaming_plan, base_out_h, cfg, gaming_samples, start_clip + t,
                )
            elif dev_visualize:
                frame_base = _resize_frame(frame_utama, (1920, 1080))
                frame_dev = (frame_base * 0.35).astype(np.uint8)
                
                scale_x = 1920 / width
                scale_y = 1080 / height
                
                cx_dev = int(cx_base * scale_x)
                cy_dev = int(cy_base * scale_y)
                cw_dev = int(crop_w * scale_x)
                ch_dev = int(crop_h * scale_y)
                
                x1 = int(max(0, min(cx_dev - cw_dev // 2, 1920 - cw_dev)))
                y1_dev = int(max(0, min(cy_dev - ch_dev // 2, 1080 - ch_dev)))
                
                # Bright focal crop
                frame_dev[y1_dev : y1_dev + ch_dev, x1 : x1 + cw_dev] = frame_base[y1_dev : y1_dev + ch_dev, x1 : x1 + cw_dev]
                
                # Frame borders
                cv2.rectangle(frame_dev, (x1, y1_dev), (x1+cw_dev, y1_dev+ch_dev), (255, 255, 255), 2)
                
                # Face tracking box & target lines
                if cfg.box_face_detection or cfg.track_lines or True:
                    box = get_box(t)
                    if box:
                        bx1, by1 = int(box[0] * scale_x), int(box[1] * scale_y)
                        bx2, by2 = int(box[2] * scale_x), int(box[3] * scale_y)
                        cv2.rectangle(frame_dev, (bx1, by1), (bx2, by2), (0, 255, 255), 2)
                        
                        if cfg.track_lines or cfg.dev_mode:
                            mid_x = (bx1 + bx2) // 2
                            mid_y = (by1 + by2) // 2
                            cv2.line(frame_dev, (x1, mid_y), (bx1, mid_y), (0, 255, 255), 2)
                            cv2.line(frame_dev, (bx2, mid_y), (x1 + cw_dev, mid_y), (0, 255, 255), 2)
                            cv2.line(frame_dev, (mid_x, y1_dev), (mid_x, by1), (0, 255, 255), 2)
                            cv2.line(frame_dev, (mid_x, by2), (mid_x, y1_dev + ch_dev), (0, 255, 255), 2)
                
                # Dev UI HUD Text

                hud_lines = [
                    f"MODE: HYBRID STANDARD (DEV)",
                    f"TIME: {format_seconds(t)}",
                    f"LAYOUT: FULL {rasio}",
                    f"ANCHOR CX: {int(cx_base)}"
                ]
                for i, line in enumerate(hud_lines):
                    cv2.putText(frame_dev, line, (40, 60 + i*35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            # --- 3. B-ROLL OVERLAY OVER NORMAL FRAME ---
            if broll_caps and gaming_plan is not None:
                game = frame_terpilih[gaming_plan.top:]
                game[:] = broll.composite(game, broll_caps, t)
            elif broll_caps:
                frame_terpilih = broll.composite(frame_terpilih, broll_caps, t)

            # --- 4. WATERMARK OVERLAY ---
            if getattr(cfg, "watermark_enabled", False):
                _wm_mod = _load_studio_internal_module("watermark.py", "clipping_studio_watermark")
                frame_terpilih = _wm_mod.apply_watermark(frame_terpilih, cfg)

            # --- 5. OUTPUT WRITING AND MERGING ---
            if dual_output:
                writer.stdin.write(frame_terpilih.tobytes())
                dev_writer.stdin.write(frame_dev.tobytes())
            elif merge_output:
                frm_normal_small = _resize_frame(frame_terpilih, (608, 1080))
                frm_merged = np.full((1220, 2648, 3), 30, dtype=np.uint8)
                
                title = "GAMING SPLIT   /   SOURCE" if gaming else "DIRECTOR'S CONSOLE (16:9 RAW)"
                result = "OUTPUT   /   9:16" if gaming else "FINAL OUTPUT (9:16 CROP)"
                cv2.putText(frm_merged, title, (40, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
                cv2.putText(frm_merged, result, (2000, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
                
                cv2.rectangle(frm_merged, (38, 98), (40+1920+2, 100+1080+2), (255, 255, 255), 4)
                cv2.rectangle(frm_merged, (1998, 98), (2000+608+2, 100+1080+2), (255, 255, 255), 4)
                
                frm_merged[100:1180, 40:1960] = frame_dev
                frm_merged[100:1180, 2000:2608] = frm_normal_small
                
                writer.stdin.write(frm_merged.tobytes())
            elif dev_visualize:
                writer.stdin.write(frame_dev.tobytes())
            else:
                writer.stdin.write(frame_terpilih.tobytes())
            frame_count += 1

            render_percent = (
                min(100, int((t / duration) * 100)) if duration > 0 else 100
            )
            if render_percent != last_render_percent:
                print(
                    f"⏳ {label} - Render frame: {render_percent:3d}% | "
                    f"{format_seconds(t)} / {format_seconds(duration)}",
                    flush=True,
                )
                last_render_percent = render_percent

        for stream in (writer, dev_writer):
            if stream is not None:
                stream.stdin.close()
                stderr_data = stream.stderr.read().decode("utf-8", errors="ignore")
                if stream.wait() != 0:
                    raise RuntimeError(f"FFmpeg writer gagal: {stderr_data[-1000:]}")

        print(f"✅ {label} selesai.", flush=True)

    finally:
        cap.release()
        for stream in (writer, dev_writer):
            if stream is not None and stream.poll() is None:
                stream.kill()
                stream.wait()
        for _, capture in broll_caps:
            capture.release()
            
    return get_x


