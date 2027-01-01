"""
Core Studio pipeline implementation extracted from clipping/studio.py.

This module acts as an orchestrator, importing from modularized subcomponents
to maintain original behavior while allowing clipping/studio.py to remain
a thin orchestration and compatibility entry point.
"""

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
import sys
import textwrap
import time
import urllib.parse
import urllib.request
from functools import partial

import cv2
import mediapipe as mp
import numpy as np
import requests
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from PIL import Image, ImageDraw, ImageFont
from yt_dlp import YoutubeDL
from clipping import gaming_split, hook_core, thumbnail_core, trim_core, video_effects_core, voiceover_core
from clipping.contracts import parse_facecam_roi
from clipping.render_context import scratch_path

def _load_studio_internal_module(file_name: str, module_alias: str):
    module_path = os.path.join(os.path.dirname(__file__), file_name)
    spec = importlib.util.spec_from_file_location(module_alias, module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

# Import modules to re-export for studio.py
utils = _load_studio_internal_module("utils.py", "clipping_studio_utils")
_get_cv2_interpolation = utils._get_cv2_interpolation
_resize_frame = utils._resize_frame
_get_render_dims = utils._get_render_dims
_is_vertical_ratio = utils._is_vertical_ratio
face_detection = _load_studio_internal_module("face_detection.py", "clipping_studio_face_detection")
get_face_detector = face_detection.get_face_detector
estimate_speaker_count_from_video = face_detection.estimate_speaker_count_from_video
typography = _load_studio_internal_module("typography.py", "clipping_studio_typography")
download_google_font = typography.download_google_font
register_fonts_for_libass = typography.register_fonts_for_libass
siapkan_font_tipografi = typography.siapkan_font_tipografi
audio_bgm = _load_studio_internal_module("audio_bgm.py", "clipping_studio_audio_bgm")
get_local_bgm_file = audio_bgm.get_local_bgm_file
build_bgm_filter = audio_bgm.build_bgm_filter
broll = _load_studio_internal_module("broll.py", "clipping_studio_broll")
download_pexels_broll = broll.download_pexels_broll
crop_center_broll = broll.crop_center_broll
subtitles = _load_studio_internal_module("subtitles.py", "clipping_studio_subtitles")
buat_file_ass = subtitles.buat_file_ass
effects = _load_studio_internal_module("effects.py", "clipping_studio_effects")
siapkan_glitch_video = effects.siapkan_glitch_video
transitions = _load_studio_internal_module("transitions.py", "clipping_studio_transitions")
download_transition_raw = transitions.download_transition_raw
download_all_transitions = transitions.download_all_transitions
get_random_transition = transitions.get_random_transition
prepare_transition_clip = transitions.prepare_transition_clip
TMP_TRANSITION_POOL = transitions.TMP_TRANSITION_POOL
thumbnail = _load_studio_internal_module("thumbnail.py", "clipping_studio_thumbnail")
buat_thumbnail = thumbnail.buat_thumbnail
render_hybrid = _load_studio_internal_module("render_hybrid.py", "clipping_studio_render_hybrid")
buat_video_hybrid = render_hybrid.buat_video_hybrid
render_split_screen = _load_studio_internal_module("render_split_screen.py", "clipping_studio_render_split_screen")
buat_video_split_screen = render_split_screen.buat_video_split_screen
render_camera_switch = _load_studio_internal_module("render_camera_switch.py", "clipping_studio_render_camera_switch")
buat_video_camera_switch = render_camera_switch.buat_video_camera_switch

# Helpers and ffmpeg_utils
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
v2_helpers = _load_studio_internal_module("v2_helpers.py", "clipping_studio_v2_helpers")
edge_glow_mod = _load_studio_internal_module("edge_glow.py", "clipping_studio_edge_glow")
generate_edge_glow_video = edge_glow_mod.generate_edge_glow_video


def _trace_render_failure(error, stage, rank, fallback=False):
    """Trace caught renderer errors only within an API worker's job context."""
    diagnostics = sys.modules.get("scripts.studio_logging")
    if diagnostics is None or diagnostics.job_context.get() is None:
        return
    diagnostics.log_event(
        "renderer_fallback" if fallback else "renderer_failed",
        component="renderer", stage=stage, clip_rank=rank,
        level="WARNING" if fallback else "ERROR", error=error,
    )


def _frame_timing(frames):
    """Keep the picture on the same 30 fps timeline as cuts and source audio."""
    return f"fps={trim_core.FPS},tpad=stop_mode=clone:stop=-1,trim=end_frame={frames}"


def _subtitle_filter(ass_path, cfg, gaming_merge):
    ass = escape_ffmpeg_filter_value(os.path.abspath(ass_path))
    fonts = escape_ffmpeg_filter_value(os.path.abspath(cfg.font_dir))
    subtitles = f"subtitles={ass}:fontsdir={fonts}"
    if gaming_merge:
        # Keep the detector view unobstructed. Caption only the 9:16 inset.
        return ("split[context][clip];[clip]crop=608:1080:2000:100,"
                f"{subtitles}[captioned];[context][captioned]overlay=2000:100")
    return subtitles


def _locked_facecam(cfg, source, start, end, samples, locate=None):
    """Detect the webcam once per source video and reuse it for every highlight.

    A livestream overlay does not move between highlights, so detecting again
    can only add jitter or replace a good area with a wrong one. An edited
    source is left alone as well: a fixed area is predictable, while following
    zooms and scene changes would lock onto whatever is on screen at that
    moment. A failed detection is retried on the next highlight, and the dev
    preview samples this clip's boxes without changing the locked crop.
    """
    locate = locate or face_detection.locate_facecam
    lock = getattr(cfg, "facecam_roi_lock", None)
    if lock is None:
        lock = {}
        cfg.facecam_roi_lock = lock
    key = os.path.normcase(os.path.abspath(cfg.file_video_asli))
    if key not in lock or samples is not None:
        try:
            kwargs = {"debug_samples": samples} if samples is not None else {}
            roi = locate(cfg, source, start, end, **kwargs)
        except Exception:
            if key not in lock:
                raise
            # An unavailable debug pass must not change the clean render.
            print("   ⚠️ Deteksi preview gagal. Tetap memakai area facecam terkunci.")
        else:
            if roi is not None:
                lock.setdefault(key, roi)
    return lock.get(key)


def _mux_gaming_preview(sources, audio_ts, output_ts, video_encoder):
    """Match the clean clip's trims and reuse its finished audio in the separate preview."""
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-i", audio_ts]
    filters, inputs = [], []
    for i, (path, frames) in enumerate(sources, 1):
        cmd += ["-threads", "2", "-i", render_hybrid.dev_video_path(path)]
        filters.append(f"[{i}:v]{_frame_timing(frames)},setpts=PTS-STARTPTS[v{i}]")
        inputs.append(f"[v{i}]")
    filters.append(f"{''.join(inputs)}concat=n={len(inputs)}:v=1:a=0[preview]")
    cmd += ["-filter_complex", ";".join(filters), "-map", "[preview]", "-map", "0:a:0",
            *video_encoder["args"], "-pix_fmt", "yuv420p", "-r", str(trim_core.FPS),
            "-c:a", "copy", "-f", "mpegts", output_ts]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def proses_klip(
    rank, clip, rasio, glitch_ts, data_segmen, cfg, video_encoder, diarization_data=None
):
    """
    Run full clip processing pipeline from render to final output files.

    Args:
        rank: Clip rank/index.
        clip: Clip metadata object.
        rasio: Target output ratio.
        glitch_ts: Optional prepared glitch transition path.
        data_segmen: Transcript segments.
        cfg: Runtime config object.
        video_encoder: Encoder descriptor dict.
        diarization_data: Optional speaker diarization metadata.

    Returns:
        Manifest dictionary describing processing result and output paths.
    """
    get_x_h = None
    get_x_main = None
    h_start = float(clip.get("hook_start_time", clip["start_time"]))
    h_end = float(
        clip.get(
            "hook_end_time",
            clip.get("hook_start_time", clip["start_time"]) + cfg.durasi_hook,
        )
    )
    
    # Custom Hook Override
    file_hook_src = cfg.file_video_asli
    custom_hook = clip.get("custom_hook_info")
    if custom_hook:
        file_hook_src = custom_hook["file_path"]
        h_start = getattr(cfg, "hook_source_start", 0.0)
        
        try:
            cap_h = cv2.VideoCapture(file_hook_src)
            fps = cap_h.get(cv2.CAP_PROP_FPS)
            frames = cap_h.get(cv2.CAP_PROP_FRAME_COUNT)
            if fps > 0:
                vid_duration = frames / fps
            else:
                vid_duration = float('inf')
            cap_h.release()
        except:
            vid_duration = float('inf')

        h_end = h_start + cfg.durasi_hook
        if h_end > vid_duration:
            h_end = vid_duration
    m_start = float(clip["start_time"])
    m_end = float(clip["end_time"])
    judul = clip.get("title_indonesia")
    judul_en = clip.get("title_inggris")
    
    gaming = getattr(cfg, "layout", "standard") == "gaming-split"
    gaming_preview = gaming and getattr(cfg, "dev_mode", False)
    out_vid = os.path.join(cfg.outputs_dir, f"highlight_rank_{rank}_ready.mp4")
    out_vid_dev = os.path.join(cfg.outputs_dir, f"highlight_rank_{rank}_dev_mode_ready.mp4")
    if getattr(cfg, "dev_mode_with_output_merge", False):
        out_vid = os.path.join(cfg.outputs_dir, f"highlight_rank_{rank}_dev_mode_merge_ready.mp4")
    elif gaming_preview:
        out_vid = out_vid_dev
        
    out_thm = os.path.join(cfg.outputs_dir, f"thumbnail_rank_{rank}.jpg")

    # Ambil resolusi video asli untuk perhitungan posisi subtitle di dev-mode
    cap_asli = cv2.VideoCapture(cfg.file_video_asli)
    sw = int(cap_asli.get(cv2.CAP_PROP_FRAME_WIDTH))
    sh = int(cap_asli.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap_asli.release()
    source_dim = (sw, sh)

    manifest_item = {
        "rank": rank,
        "status": "pending",
        "ratio": rasio,
        "video_path": out_vid,
        "thumbnail_path": out_thm,
        "thumbnail_text": judul_en or judul or f"Highlight {rank}",
        "youtube_title_final": clip.get(
            "youtube_title_final", clip.get("title_inggris", "")
        ),
        "youtube_description_final": clip.get("youtube_description_final", ""),
        "youtube_tags_final": clip.get("youtube_tags_final", []),
        "tiktok_caption_final": clip.get(
            "tiktok_caption_final", clip.get("hastag", "")
        ),
        "title_indonesia": clip.get("title_indonesia", ""),
        "title_inggris": clip.get("title_inggris", ""),
        "hastag": clip.get("hastag", ""),
        "start_time": m_start,
        "end_time": m_end,
        "hook_start_time": h_start,
        "hook_end_time": h_end,
        "duration": round(m_end - m_start, 2),
        "alasan": clip.get("alasan", ""),
        "broll_list": clip.get("broll_list", []),
        "typography_plan": clip.get("typography_plan", []),
    }

    print(f"\n{'=' * 70}")
    print(f"🔥 [Rank {rank}] Memproses clip")
    print(f"📝 [Judul Indo]   : '{clip.get('title_indonesia', '-')}'")
    print(f"📝 [Judul Inggris]: '{clip.get('title_inggris', '-')}'")
    print(f"#️⃣ [Hastag]      : '{clip.get('hastag', '-')}'")
    print(f"🧠 Encoder aktif  : {video_encoder['name']}")
    print(f"{'=' * 70}")

    typography_plan = clip.get("typography_plan", [])
    # Only the web worker supplies an editor sink. Diagnostics keep their own overlays.
    capture = getattr(cfg, "editor_capture", None)
    if (capture is not None and (not capture.ready or gaming_preview or getattr(cfg, "dev_mode", False)
                                 or getattr(cfg, "dev_mode_with_output", False)
                                 or getattr(cfg, "dev_mode_with_output_merge", False))):
        capture = None
    if not cfg.no_subs and capture is None:
        siapkan_font_tipografi(cfg)

    h_ts, m_ts, a_hook, a_main = (
        scratch_path(cfg, f"h_{rank}.ts"),
        scratch_path(cfg, f"m_{rank}.ts"),
        scratch_path(cfg, f"ah_{rank}.ass"),
        scratch_path(cfg, f"am_{rank}.ass"),
    )
    h_silent = scratch_path(cfg, f"h_silent_{rank}.mp4")
    m_silent = scratch_path(cfg, f"m_silent_{rank}.mp4")
    
    dev_dual = getattr(cfg, "dev_mode_with_output", False)
    gaming_dual = gaming and dev_dual
    gaming_merge = gaming and getattr(cfg, "dev_mode_with_output_merge", False)
    burn_subs = not cfg.no_subs and not gaming_preview and capture is None
    hook_spans = ()
    applied_overlays = []
    h_ts_dev = scratch_path(cfg, f"h_{rank}_dev.ts")
    m_ts_dev = scratch_path(cfg, f"m_{rank}_dev.ts")
    
    aktif_hook = cfg.use_hook_glitch


    # Determine if we should use split-screen mode
    if getattr(cfg, "use_split_screen", False) and _is_vertical_ratio(rasio):
        if cfg.split_trigger == "face":
            use_split = True
        else:
            use_split = (
                diarization_data is not None
                and len(set(s["speaker"] for s in diarization_data)) >= 2
            )
    else:
        use_split = False

    # Camera-switch mode (mutually exclusive: split-screen takes precedence)
    use_camera_switch = (
        not use_split
        and getattr(cfg, "use_camera_switch", False)
        and _is_vertical_ratio(rasio)
        and diarization_data
        and len(set(s["speaker"] for s in diarization_data)) >= 2
    )

    broll_list = clip.get("broll_list", [])
    broll_aktif = []
    if cfg.use_broll and broll_list:
        print(f"   🎥 Mendownload {len(broll_list)} video B-Roll dari Pexels...")
        for i, br in enumerate(broll_list):
            q = br.get("search_query", "nature")
            file_broll = scratch_path(cfg, f"temp_broll_{rank}_{i}.mp4")
            if download_pexels_broll(q, rasio, file_broll, cfg.pexels_api_key):
                br_copy = dict(br)
                br_copy["filepath"] = file_broll
                broll_aktif.append(br_copy)

    std_p = get_ts_encode_args(video_encoder, fps=30)
    segment_temps = []

    try:
        render_main = buat_video_hybrid
        write_clip_subtitles = buat_file_ass
        if gaming:
            render_stage = "facecam"
            samples = [] if gaming_preview or gaming_dual or gaming_merge else None
            roi = parse_facecam_roi(cfg.facecam_roi)
            if roi is None:
                try:
                    roi = _locked_facecam(cfg, source_dim, m_start, m_end, samples)
                except Exception as exc:
                    _trace_render_failure(exc, render_stage, rank, fallback=True)
                    print(f"   ⚠️ Detektor facecam gagal ({type(exc).__name__}).")
            if roi is None:
                print("   ⚠️ Facecam tidak meyakinkan. Menggunakan crop tengah 9:16. "
                      "Tentukan --facecam-roi X:Y:W:H untuk memilih area manual.")
            output = _get_render_dims(cfg, rasio, source_h=sh)
            auto_height = getattr(cfg, "auto_facecam_height", False)
            plan = gaming_split.plan(source_dim, output, roi, cfg.top_ratio, cfg.game_crop,
                                     fit_camera=cfg.facecam_roi == "auto", auto_height=auto_height)
            share = plan.top / output[1]
            if roi is not None:
                print(f"   🎮 Gaming split — facecam {':'.join(map(str, roi))} ({share:.1%}), "
                      f"gameplay {cfg.game_crop} ({1 - share:.1%})")
            render_main = partial(buat_video_hybrid, gaming_plan=plan, gaming_samples=samples,
                                  video_encoder=video_encoder)
            # Reuse the actual pixel boundary for the hook, trims and main clip.
            # A centered fallback has no webcam panel and keeps the normal margins.
            if plan.top:
                write_clip_subtitles = partial(buat_file_ass, gaming_split_y=plan.top)
            manifest_item.update(layout=cfg.layout, facecam_roi=roi, game_crop=cfg.game_crop,
                                 top_ratio=cfg.top_ratio, auto_facecam_height=auto_height,
                                 effective_top_ratio=share)
        # A custom hook has its own dimensions and may have no webcam at all.
        render_hook = buat_video_hybrid if custom_hook else render_main

        # HOOK
        render_stage = "hook"
        hook_v2_data = clip.get("hook_v2") or {}
        # Hook V2 is independent of --no-hook (which only disables v1 teaser)
        use_hook_v2 = getattr(cfg, "hook_v2", False)

        if use_hook_v2:
            print("   📸 [Hook V2] Rendering Multi-Hook Intro...")
            items = hook_v2_data.get("items")
            requested = getattr(cfg, "hook_v2_items", hook_core.DEFAULT_HOOK_V2_ITEMS)
            parts = hook_core.studio_excerpts(items, h_start, h_end, requested)
            if not items:
                print(f"   ⚠️ [Hook V2] AI tidak memberi items, fallback ke {len(parts)} potongan dari hook timing.")
            flash = hook_core.transition_frames(getattr(cfg, "white_flash_duration", hook_core.DEFAULT_FLASH_SECONDS))
            # AI picks are absolute timestamps. A custom hook uses a separate file.
            source_start, source_end = (m_start, m_end) if items else (h_start, h_end)
            if custom_hook:
                source_start, source_end = 0, vid_duration
            spans = hook_core.intro_spans(parts, flash_frames=flash, source_start=source_start, source_end=source_end)
            hook_spans = tuple(spans)
            trans_type = hook_v2_data.get("transition", {}).get("type", "white_flash")
            crops = []
            try:
                for i, span in enumerate(spans):
                    item_silent = scratch_path(cfg, f"h_v2_silent_{rank}_{i}.mp4")
                    crops.append(item_silent)
                    render_hook(
                        file_hook_src, item_silent, span.start, span.end, rasio, cfg,
                        label=f"Rank {rank} HookV2 Item {i}",
                    )
                intro_outputs = [(crops, h_ts)] if spans else []
                if gaming_dual and spans:
                    intro_outputs.append(([render_hybrid.dev_video_path(p) for p in crops], h_ts_dev))
                for pictures, target in intro_outputs:
                    cmd = v2_helpers.intro_command(
                        file_hook_src, pictures, spans, glitch="glitch" in trans_type, sharpen=cfg.video_sharpen,
                    )
                    rc, errors = run_ffmpeg_with_progress(
                        build_ffmpeg_progress_cmd(cmd + std_p, target), spans[-1].next_frame / hook_core.FPS,
                        label=f"Rank {rank} Hook V2",
                    )
                    if rc != 0:
                        raise RuntimeError("FFmpeg Hook V2 gagal:\n" + "\n".join(errors))
            finally:
                if gaming_dual:
                    crops += [render_hybrid.dev_video_path(crop) for crop in crops]
                for crop in crops:
                    if os.path.exists(crop):
                        os.remove(crop)

        elif aktif_hook:
            get_x_h = None
            if use_split:
                print("   📸 [Hook] Split-screen render (Custom Hook diabaikan untuk format ini saat ini atau digabung)...")
                get_x_h = buat_video_split_screen(
                    file_hook_src,
                    h_silent,
                    h_start,
                    h_end,
                    rasio,
                    diarization_data if not custom_hook else None,
                    cfg,
                    label=f"Rank {rank} Hook SplitScreen",
                )
            elif use_camera_switch:
                print("   📸 [Hook] Camera switch render...")
                get_x_h = buat_video_camera_switch(
                    file_hook_src,
                    h_silent,
                    h_start,
                    h_end,
                    rasio,
                    diarization_data if not custom_hook else None,
                    cfg,
                    label=f"Rank {rank} Hook CameraSwitch",
                )
            else:
                get_x_h = render_hook(
                    file_hook_src,
                    h_silent,
                    h_start,
                    h_end,
                    rasio,
                    cfg,
                    label=f"Rank {rank} Hook",
                )
            
            aktif_advanced_hook = cfg.use_advanced_text_on_hook
            if burn_subs and not custom_hook:
                write_clip_subtitles(
                    data_segmen,
                    h_start,
                    h_end,
                    a_hook,
                    rasio,
                    cfg,
                    typography_plan=typography_plan,
                    gunakan_advanced=aktif_advanced_hook,
                    get_x_func=get_x_h,
                    source_dim=source_dim,
                )

                print("   🎬 [Hook] FFmpeg burn subtitle + audio...")
                vf_hook_list = [_subtitle_filter(a_hook, cfg, gaming_merge)]
            else:
                print(f"   🎬 [Hook] Skip subtitle rendering {'(Custom Hook)' if custom_hook else ''}...")
                vf_hook_list = []
            
            if gaming and not custom_hook:
                vf_hook_list.insert(0, _frame_timing(trim_core.frame_count(h_end - h_start)))
            if cfg.video_sharpen:
                vf_hook_list.append(video_effects_core.SHARPEN)
            
            vf_hook = ",".join(vf_hook_list) if vf_hook_list else None

            cmd_h_base = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "verbose",
                "-y",
                "-i",
                h_silent,
                "-ss",
                str(h_start),
                "-to",
                str(h_end),
                "-i",
                file_hook_src,
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
            ]
            if vf_hook:
                cmd_h_base += ["-vf", vf_hook]
            cmd_h_base += std_p

            cmd_h = build_ffmpeg_progress_cmd(cmd_h_base, h_ts)
            rc_h, err_h = run_ffmpeg_with_progress(
                cmd_h, h_end - h_start, label=f"Rank {rank} Hook FFmpeg"
            )
            if rc_h != 0:
                raise RuntimeError("FFmpeg hook gagal:\n" + "\n".join(err_h))
            if gaming_dual:
                _mux_gaming_preview([(h_silent, trim_core.frame_count(h_end - h_start))],
                                    h_ts, h_ts_dev, video_encoder)

        # MAIN
        render_stage = "main"
        # Use cropped footage before ASS, hooks and narration are added.
        cover_sources = []
        spans = trim_core.studio_spans(clip, cfg, m_start, m_end)
        if spans:
            print(f"   📸 [Main] Rendering {len(spans)} segments (smart trim)...")
            segments = trim_core.source_segments(m_start, m_end, spans)
            cuts = trim_core.removed_spans(spans, trim_core.frame_count(m_end - m_start))
            kept_frames = sum(b - a for a, b in spans)
            seg_total_dur = kept_frames / trim_core.FPS
            seg_ts_parts = []

            for idx, (seg, (first, stop)) in enumerate(zip(segments, spans)):
                s_start, s_end = seg["start_time"], seg["end_time"]
                s_silent = scratch_path(cfg, f"m_seg_silent_{rank}_{idx}.mp4")
                s_ass = scratch_path(cfg, f"m_seg_ass_{rank}_{idx}.ass")
                s_ts = scratch_path(cfg, f"m_seg_ts_{rank}_{idx}.ts")
                segment_temps.extend((s_silent, s_ass, s_ts))
                if gaming_dual:
                    segment_temps.append(render_hybrid.dev_video_path(s_silent))
                cover_sources.append((s_silent, stop - first))

                # Render visual per segment
                overlays = broll.segment_broll(broll_aktif, m_start, first, stop, cuts)
                if capture:
                    applied_overlays.extend(overlays or [])
                if use_split:
                    get_x_main = buat_video_split_screen(
                        cfg.file_video_asli, s_silent, s_start, s_end,
                        rasio, diarization_data, cfg,
                        label=f"Rank {rank} Seg {idx} SplitScreen",
                        broll_data=overlays,
                    )
                elif use_camera_switch:
                    get_x_main = buat_video_camera_switch(
                        cfg.file_video_asli, s_silent, s_start, s_end,
                        rasio, diarization_data, cfg,
                        label=f"Rank {rank} Seg {idx} CameraSwitch",
                        broll_data=overlays,
                    )
                else:
                    get_x_main = render_main(
                        cfg.file_video_asli, s_silent, s_start, s_end,
                        rasio, cfg, overlays,
                        label=f"Rank {rank} Seg {idx} Hybrid",
                    )

                # Subtitle for this segment
                if burn_subs:
                    write_clip_subtitles(
                        trim_core.segment_dialogue(data_segmen, s_start, s_end), s_start, s_end, s_ass, rasio, cfg,
                        typography_plan=typography_plan, gunakan_advanced=True,
                        get_x_func=get_x_main, source_dim=source_dim,
                    )

                vf_seg_parts = [_frame_timing(stop - first)]
                if burn_subs:
                    vf_seg_parts.append(_subtitle_filter(s_ass, cfg, gaming_merge))
                if cfg.video_sharpen:
                    vf_seg_parts.append(video_effects_core.SHARPEN)

                # Encode each cropped picture independently. Joining AAC per
                # segment would insert a new encoder delay at every splice.
                cmd_s = [
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-i", s_silent, "-an", "-vf", ",".join(vf_seg_parts), *std_p,
                ]
                rc_s, err_s = run_ffmpeg_with_progress(
                    build_ffmpeg_progress_cmd(cmd_s, s_ts), (stop - first) / trim_core.FPS,
                    label=f"Rank {rank} Seg FFmpeg {idx}",
                )
                if rc_s != 0:
                    raise RuntimeError(f"FFmpeg segment {idx + 1} gagal:\n" + "\n".join(err_s))
                seg_ts_parts.append(s_ts)

            # Audio is cut on the same frame grid as Starwish, then encoded once.
            # Only the main clip enters this graph. The hook stays intact.
            _, audio = trim_core.trim_filters(cuts)
            samples = kept_frames * trim_core.AUDIO_RATE // trim_core.FPS
            cmd_join = [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-i", "concat:" + "|".join(seg_ts_parts),
                "-ss", str(m_start), "-t", str(m_end - m_start), "-i", cfg.file_video_asli,
                "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
                "-af", f"{audio},apad,atrim=end_sample={samples}", "-c:a", "aac", "-ac", "2",
                "-f", "mpegts", m_ts,
            ]
            subprocess.run(cmd_join, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

            # Skip the standard MAIN render + subtitle/BGM encoding loop
            # and go directly to BGM application on the concatenated result
            aktif_bgm = cfg.use_auto_bgm
            bgm_mood = clip.get("bgm_mood", "chill")
            if bgm_mood not in getattr(cfg, "bgm_moods", ["chill"]):
                bgm_mood = "chill"
            
            file_bgm = None
            if aktif_bgm:
                print(f"   🎵 Mencari file BGM lokal (Mood: {bgm_mood})...")
                file_bgm = get_local_bgm_file(bgm_mood, getattr(cfg, "bgm_dir", os.path.join(cfg.base_dir, "assets", "bgm")))
                if not file_bgm and bgm_mood != "chill":
                    print("   🔄 Fallback mencari BGM chill...")
                    file_bgm = get_local_bgm_file("chill", getattr(cfg, "bgm_dir", os.path.join(cfg.base_dir, "assets", "bgm")))
                
                if file_bgm:
                    print(f"   ✅ BGM siap: {file_bgm}")
                else:
                    print("   ⚠️ Folder BGM kosong atau file mp3 tidak ditemukan. Render lanjut tanpa BGM.")

            if aktif_bgm and file_bgm:
                print("   🎵 Applying BGM to segmented clip...")
                m_ts_bgm = scratch_path(cfg, f"m_bgm_{rank}.ts")
                bgm_mode = getattr(cfg, "bgm_mode", "ducking")
                filter_complex_seg = build_bgm_filter(
                    bgm_mode, cfg.bgm_base_volume,
                    audio_input_voc="[0:a]", audio_input_bgm="[1:a]"
                )
                cmd_bgm_seg = [
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-i", m_ts,
                    "-stream_loop", "-1", "-i", file_bgm,
                    "-filter_complex", filter_complex_seg,
                    "-map", "0:v:0", "-map", "[a_out]", "-shortest",
                ] + std_p
                run_ffmpeg_with_progress(
                    build_ffmpeg_progress_cmd(cmd_bgm_seg, m_ts_bgm),
                    seg_total_dur, label=f"Rank {rank} Seg BGM",
                )
                # Replace m_ts with the BGM version
                os.replace(m_ts_bgm, m_ts)

        else:
            # Standard MAIN render (full start_time → end_time)
            cover_sources.append((m_silent, trim_core.frame_count(m_end - m_start)))
            if use_split:
                print("   📸 [Main] Split-screen render (Visual)...")
                get_x_main = buat_video_split_screen(
                    cfg.file_video_asli,
                    m_silent,
                    m_start,
                    m_end,
                    rasio,
                    diarization_data,
                    cfg,
                    label=f"Rank {rank} Main SplitScreen",
                    broll_data=broll_aktif,
                )
            elif use_camera_switch:
                # Note: Camera Switch doesn't currently support dev_mode frames but we pass it anyway
                print("   📸 [Main] Camera switch render (Visual)...")
                get_x_main = buat_video_camera_switch(
                    cfg.file_video_asli,
                    m_silent,
                    m_start,
                    m_end,
                    rasio,
                    diarization_data,
                    cfg,
                    label=f"Rank {rank} Main CameraSwitch",
                    broll_data=broll_aktif,
                )
            else:
                get_x_main = render_main(
                    cfg.file_video_asli,
                    m_silent,
                    m_start,
                    m_end,
                    rasio,
                    cfg,
                    broll_aktif,
                    label=f"Rank {rank} Main",
                )

            if burn_subs:
                write_clip_subtitles(
                    data_segmen,
                    m_start,
                    m_end,
                    a_main,
                    rasio,
                    cfg,
                    typography_plan=typography_plan,
                    gunakan_advanced=True,
                    get_x_func=get_x_main,
                    source_dim=source_dim,
                )

            print(f"   🎬 [Main] FFmpeg {'burn subtitle' if burn_subs else 'skip subtitle'}...")

            # SMART BGM
            aktif_bgm = cfg.use_auto_bgm
            bgm_mood = clip.get("bgm_mood", "chill")
            if bgm_mood not in getattr(cfg, "bgm_moods", ["chill"]):
                bgm_mood = "chill"
                
            file_bgm = None
            if aktif_bgm:
                print(f"   🎵 Mencari file BGM lokal (Mood: {bgm_mood})...")
                file_bgm = get_local_bgm_file(bgm_mood, getattr(cfg, "bgm_dir", os.path.join(cfg.base_dir, "assets", "bgm")))
                if not file_bgm and bgm_mood != "chill":
                    print("   🔄 Fallback mencari BGM chill...")
                    file_bgm = get_local_bgm_file("chill", getattr(cfg, "bgm_dir", os.path.join(cfg.base_dir, "assets", "bgm")))
                
                if file_bgm:
                    print(f"   ✅ BGM siap: {file_bgm}")
                else:
                    print("   ⚠️ Folder BGM kosong atau file mp3 tidak ditemukan. Render lanjut tanpa BGM.")

            # --- Subtitle & BGM Encoding Loop (Handles dual output files if needed) ---
            runs = [(m_silent, m_ts)]
            if dev_dual and not gaming:
                preview = render_hybrid.dev_video_path(m_silent) if use_split else m_silent
                runs.append((preview, m_ts_dev))
            
            for input_silent_ts, output_final_ts in runs:
                lbl_suffix = "" if input_silent_ts == m_silent else " (DEV)"
                
                v_filter_parts = [_subtitle_filter(a_main, cfg, gaming_merge)] if burn_subs else []
                if gaming:
                    v_filter_parts.insert(0, _frame_timing(trim_core.frame_count(m_end - m_start)))
                if cfg.video_sharpen:
                    v_filter_parts.append(video_effects_core.SHARPEN)
                
                v_filter = ",".join(v_filter_parts) if v_filter_parts else "null"

                # Initialize FFmpeg command
                cmd_m_base = [
                    "ffmpeg", "-hide_banner", "-loglevel", "verbose", "-y",
                    "-i", input_silent_ts,
                    "-ss", str(m_start), "-to", str(m_end),
                    "-i", cfg.file_video_asli
                ]

                # Map inputs
                input_idx_bgm = -1
                
                if aktif_bgm and file_bgm:
                    cmd_m_base.extend(["-stream_loop", "-1", "-i", file_bgm])
                    input_idx_bgm = 2
                    
                if input_idx_bgm != -1:
                    # Only BGM, no VO
                    bgm_mode = getattr(cfg, "bgm_mode", "ducking")
                    audio_filter = build_bgm_filter(
                        bgm_mode, cfg.bgm_base_volume,
                        audio_input_voc="[1:a]", audio_input_bgm=f"[{input_idx_bgm}:a]"
                    )
                    filter_complex = f"[0:v]{v_filter}[v_out]; {audio_filter}"
                    
                    cmd_m_base.extend([
                        "-filter_complex", filter_complex,
                        "-map", "[v_out]", "-map", "[a_out]", "-shortest"
                    ])
                    
                else:
                    # No BGM — just original audio with subtitles
                    cmd_m_base.extend(["-map", "0:v:0", "-map", "1:a:0"])
                    if v_filter != "null":
                        cmd_m_base.extend(["-vf", v_filter])
                        
                cmd_m_base += std_p

                cmd_m = build_ffmpeg_progress_cmd(cmd_m_base, output_final_ts)
                rc_m, err_m = run_ffmpeg_with_progress(
                    cmd_m, m_end - m_start, label=f"Rank {rank} Main FFmpeg{lbl_suffix}"
                )
                if rc_m != 0:
                    raise RuntimeError(f"FFmpeg main{lbl_suffix} gagal:\n" + "\n".join(err_m))

        if gaming_dual:
            _mux_gaming_preview(cover_sources, m_ts, m_ts_dev, video_encoder)

        # VOICE-OVER INTRO GENERATION
        render_stage = "voiceover"
        vo_ts = None
        vo_ts_dev = None
        vo_data = clip.get("voiceover")
        if vo_data and os.path.exists(vo_data["audio_path"]):
            vo_ts = os.path.join(cfg.outputs_dir, f"vo_intro_{rank}.ts")
            vo_ts_dev = os.path.join(cfg.outputs_dir, f"vo_intro_{rank}_dev.ts")
            print("   📸 [VO] Render voice-over intro (freeze frame + equalizer)...")
            
            # Extract first frame
            frame_path = os.path.join(cfg.outputs_dir, f"vo_bg_{rank}.jpg")
            try:
                subprocess.run([
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-ss", str(segments[0]["start_time"] if spans else m_start), "-i", cfg.file_video_asli,
                    "-vframes", "1", "-q:v", "2", frame_path
                ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            except subprocess.CalledProcessError as e:
                raise RuntimeError(f"Gagal mengekstrak frame awal untuk VO Intro:\n{e.stderr}")
            
            try:
                # Dapatkan durasi asli dari mp3 menggunakan ffprobe agar tidak terpotong
                res = subprocess.run([
                    "ffprobe", "-v", "error", "-show_entries", "format=duration",
                    "-of", "default=noprint_wrappers=1:nokey=1", vo_data["audio_path"]
                ], stdout=subprocess.PIPE, text=True, check=True)
                vo_frames = voiceover_core.studio_frames(float(res.stdout.strip()), ())
            except (OSError, subprocess.SubprocessError, ValueError) as e:
                _trace_render_failure(e, "voiceover_duration", rank, fallback=True)
                vo_frames = voiceover_core.studio_frames(None, vo_data.get("segments"))
            vo_duration = vo_frames / voiceover_core.FPS
            
            # Generate for both normal and dev dual if needed
            out_targets_vo = [vo_ts] if not dev_dual else [vo_ts, vo_ts_dev]
            
            for output_vo_ts in out_targets_vo:
                vo_w, vo_h = _get_render_dims(cfg, rasio, source_h=sh)
                if dev_dual and output_vo_ts == vo_ts_dev:
                    vo_w, vo_h = 1920, 1080
                elif getattr(cfg, "dev_mode_with_output_merge", False):
                    vo_w, vo_h = 2648, 1220
                elif getattr(cfg, "dev_mode", False) and not dev_dual:
                    vo_w, vo_h = 1920, 1080
                    
                ass_vo_filter = ""
                overlay_out = "[v_out]"
                
                # Buat file ASS subtitle khusus untuk VO intro jika ada segments
                if capture is None and not cfg.no_subs and vo_data.get("segments"):
                    ass_vo = os.path.join(cfg.outputs_dir, f"vo_subs_{rank}.ass")
                    buat_file_ass(
                        vo_data["segments"],
                        0.0, # Waktu relatif mulai dari 0 karena ini file terpisah
                        vo_duration,
                        ass_vo,
                        rasio,
                        cfg,
                        typography_plan=typography_plan,
                        gunakan_advanced=True,
                        get_x_func=get_x_main,
                        source_dim=(vo_w, vo_h) 
                    )
                    esc_ass_vo = escape_ffmpeg_filter_value(os.path.abspath(ass_vo))
                    esc_fontsdir_vo = escape_ffmpeg_filter_value(os.path.abspath(cfg.font_dir))
                    ass_vo_filter = f"; [v_over]subtitles={esc_ass_vo}:fontsdir={esc_fontsdir_vo}[v_out]"
                    overlay_out = "[v_over]"

                # Generate edge glow overlay video
                glow_path = os.path.join(cfg.outputs_dir, f"vo_glow_{rank}.mp4")
                glow_mode = getattr(cfg, "edge_glow_mode", "smooth")
                print(f"   ✨ [VO] Generating ambient edge glow (mode={glow_mode})...")

                vo_glow = video_effects_core.glow_plan(vo_duration, glow_mode)
                vo_glow.generate(generate_edge_glow_video, glow_path, vo_w, vo_h)

                # Build filter: bg_frame → overlay glow → overlay spectrum → [subtitles]
                
                # =========================
                # Manual Wave/Spectrum Config
                # =========================
                
                wave_enabled = True
                
                # Ukuran wave
                wave_w = 800
                wave_h = 260
                
                # Smoothness visual
                # Pakai 30 kalau render final 30fps
                # Pakai 60 kalau render final 60fps
                wave_rate = voiceover_core.FPS
                
                # Biar tidak terlalu ramai
                wave_lowpass = 300      # 250-400 cocok untuk VO
                wave_use_lowpass = True
                
                # Tampilan
                wave_mode = "cline"     # cline lebih halus, line lebih tegas
                wave_color = "0x00FFFF"
                wave_scale = "sqrt"     # sqrt lebih kalem dari linear
                # Alternatif scale:
                # "lin"  = linear/default, bentuk wave paling asli tapi bisa terlihat ramai/agresif
                # "sqrt" = lebih smooth dan seimbang, cocok untuk VO
                # "cbrt" = lebih kalem/soft dari sqrt, cocok jika wave masih terlalu ramai
                # "log"  = detail kecil lebih terlihat, tapi kadang malah terasa lebih aktif/ramai
                
                
                # Transparansi wave
                wave_alpha = 0.65       # 0.4-0.8, makin kecil makin soft
                
                # Posisi overlay wave
                wave_x = "(W-w)/2"
                wave_y = "(H-h)/2"
                
                # Colorkey untuk hilangkan background hitam dari showwaves
                wave_key_color = "0x000000"
                wave_key_similarity = 0.1
                wave_key_blend = 0.1
                

                if wave_use_lowpass:
                    wave_audio_filter = f"[vo_wave_in]lowpass=f={wave_lowpass}"
                else:
                    wave_audio_filter = "[vo_wave_in]anull"
                
                wave_filter = (
                    f"{wave_audio_filter},"
                    f"showwaves="
                    f"s={wave_w}x{wave_h}:"
                    f"mode={wave_mode}:"
                    f"colors={wave_color}:"
                    f"rate={wave_rate}:"
                    f"scale={wave_scale},"
                    f"format=rgba,"
                    f"colorkey={wave_key_color}:{wave_key_similarity}:{wave_key_blend},"
                    f"colorchannelmixer=aa={wave_alpha}"
                    f"[wave_v]; "
                )

                # Build filter: bg_frame → overlay glow → overlay spectrum → [subtitles]
                # Input 0: freeze frame (looped)
                # Input 1: VO audio
                # Input 2: edge glow video (stream_looped)
                # Input 3 (optional): BGM
                
                v_filter_vo = (
                    f"[0:v]scale={vo_w}:{vo_h}:force_original_aspect_ratio=increase,"
                    f"crop={vo_w}:{vo_h},"
                    f"colorchannelmixer=rr=0.3:gg=0.3:bb=0.3[v_bg]; "
                
                    f"[2:v]scale={vo_w}:{vo_h}[glow_scaled]; "
                
                    f"[v_bg][glow_scaled]{video_effects_core.SCREEN_BLEND}[v_glowed]; "
                
                    f"[1:a]{voiceover_core.narration_filter(vo_frames)},asplit=2[vo_a][vo_wave_in]; "
                
                    f"{wave_filter}"
                
                    f"[v_glowed][wave_v]overlay={wave_x}:{wave_y},trim=end_frame={vo_frames}{overlay_out}"
                    f"{ass_vo_filter}"
                )
                
                cmd_vo_base = [
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-loop", "1", "-framerate", "30", "-i", frame_path,
                    "-i", vo_data["audio_path"],
                ]
                if vo_glow.loop:
                    cmd_vo_base.extend(["-stream_loop", "-1", "-i", glow_path])
                else:
                    cmd_vo_base.extend(["-i", glow_path])
                
                # Audio mixing with BGM for VO intro
                # Input indices: 0=frame, 1=audio, 2=glow, 3=bgm (if present)
                if aktif_bgm and file_bgm:
                    cmd_vo_base.extend(["-stream_loop", "-1", "-i", file_bgm])
                    bgm_vol = cfg.bgm_base_volume
                    vo_vol = getattr(cfg, "voiceover_volume", 1.0)
                    audio_filter_vo = (
                        f"[3:a]volume={bgm_vol}[bgm_vol]; "
                        f"[vo_a]volume={vo_vol}[vo_loud]; "
                        f"[bgm_vol][vo_loud]amix=inputs=2:duration=shortest:dropout_transition=2[a_out]"
                    )
                    v_filter_vo += f"; {audio_filter_vo}"
                else:
                    vo_vol = getattr(cfg, "voiceover_volume", 1.0)
                    v_filter_vo += f"; [vo_a]volume={vo_vol}[a_out]"
                    
                cmd_vo_base.extend([
                    "-filter_complex", v_filter_vo,
                    "-map", "[v_out]", "-map", "[a_out]", "-t", str(vo_duration)
                ])
                cmd_vo_base += std_p
                cmd_vo_base.append(output_vo_ts)
                
                try:
                    subprocess.run(cmd_vo_base, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
                except subprocess.CalledProcessError as e:
                    raise RuntimeError(f"FFmpeg VO intro gagal (Rank {rank}):\nCommand: {' '.join(cmd_vo_base)}\nError:\n{e.stderr}")
                
            if os.path.exists(frame_path):
                os.remove(frame_path)
            if os.path.exists(glow_path):
                os.remove(glow_path)


        # FINAL CONCAT
        render_stage = "concat"
        print("   🔗 [Final] Menyelesaikan clip akhir...")
        
        # Calculate target dimensions for each run
        out_w_std, out_h_std = _get_render_dims(cfg, rasio, source_h=sh)
        if getattr(cfg, "dev_mode_with_output_merge", False):
            out_w_std, out_h_std = 2648, 1220
        elif getattr(cfg, "dev_mode", False) and not dev_dual:
            # Single stream pure dev mode
            out_w_std, out_h_std = 1920, 1080
            
        concat_runs = [(out_vid, m_ts, h_ts, (out_w_std, out_h_std))]
        if dev_dual:
            manifest_item["dev_video_path"] = out_vid_dev
            # Usually hook doesn't generate dual, so we fallback to standard hook for dev if missing
            h_dev_target = h_ts_dev if os.path.exists(h_ts_dev) else h_ts 
            concat_runs.append((out_vid_dev, m_ts_dev, h_dev_target, (1920, 1080)))
            
        for final_path, main_vid_ts, hook_vid_ts, dims in concat_runs:
            vo_vid_ts = vo_ts_dev if (dev_dual and final_path.endswith("_dev_mode_ready.mp4")) else vo_ts
            
            # Determine concat strategy
            parts = []
            
            # 1. Hook
            if use_hook_v2 and os.path.exists(hook_vid_ts):
                parts.append(hook_vid_ts)
            elif aktif_hook and os.path.exists(hook_vid_ts):
                parts.append(hook_vid_ts)
                cur_glitch = siapkan_glitch_video(rasio, cfg, video_encoder, source_h=sh, custom_dims=dims)
                if cur_glitch and os.path.exists(cur_glitch):
                    parts.append(cur_glitch)
                    
            # 2. Voice-Over Intro
            if vo_vid_ts and os.path.exists(vo_vid_ts):
                parts.append(vo_vid_ts)
                
            # 3. Main Clip
            parts.append(main_vid_ts)

            concat_str = "concat:" + "|".join(parts)

            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    concat_str,
                    "-c",
                    "copy",
                    "-bsf:a",
                    "aac_adtstoasc",
                    final_path,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        # EDGE GLOW POST-PROCESSING (full clip)
        render_stage = "edge_glow"
        if getattr(cfg, "edge_glow", False):
            print("   ✨ [Edge Glow] Applying ambient edge glow to full clip...")
            for final_path, _, _, dims in concat_runs:
                if not os.path.exists(final_path):
                    continue
                gw, gh = dims
                # Get video duration via ffprobe
                try:
                    dur_res = subprocess.run([
                        "ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "default=noprint_wrappers=1:nokey=1", final_path
                    ], stdout=subprocess.PIPE, text=True, check=True)
                    clip_dur = float(dur_res.stdout.strip())
                except Exception as e:
                    _trace_render_failure(e, "edge_glow_duration", rank, fallback=True)
                    clip_dur = 60.0

                glow_full_path = os.path.join(cfg.outputs_dir, f"glow_full_{rank}.mp4")
                glow_mode_fc = getattr(cfg, "edge_glow_mode", "smooth")

                full_glow = video_effects_core.glow_plan(clip_dur, glow_mode_fc)
                full_glow.generate(generate_edge_glow_video, glow_full_path, gw, gh)

                # Overlay via FFmpeg blend=screen
                tmp_glowed = final_path + ".glowed.mp4"
                cmd_glow = [
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-i", final_path,
                ] + (["-stream_loop", "-1"] if full_glow.loop else []) + [
                    "-i", glow_full_path,
                    "-filter_complex", video_effects_core.studio_glow_filter(gw, gh),
                    "-map", "[v_out]", "-map", "0:a?",
                    # Keep the existing timestamps and AAC. The segment preset would
                    # force a new 30 fps clock, re-encode audio and write MPEG-TS.
                    *video_encoder["args"], "-pix_fmt", "yuv420p",
                    "-fps_mode", "passthrough", "-enc_time_base", video_effects_core.STUDIO_TIME_BASE,
                    "-c:a", "copy",
                    "-t", str(clip_dur), "-movflags", "+faststart", tmp_glowed,
                ]

                try:
                    subprocess.run(cmd_glow, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
                    os.replace(tmp_glowed, final_path)
                    print(f"   ✅ [Edge Glow] Applied to {os.path.basename(final_path)}")
                except subprocess.CalledProcessError as e:
                    _trace_render_failure(e, "edge_glow", rank, fallback=True)
                    print(f"   ⚠️ [Edge Glow] Failed for {os.path.basename(final_path)}: {e.stderr[-300:]}")
                    if os.path.exists(tmp_glowed):
                        os.remove(tmp_glowed)
                finally:
                    if os.path.exists(glow_full_path):
                        os.remove(glow_full_path)

        if capture:
            render_stage = "editor"
            try:
                capture.finalize(
                    cfg, manifest_item, out_vid, parts, hook=h_ts, voice=vo_ts, main=m_ts,
                    hook_bounds=(h_start, h_end), hook_spans=hook_spans, custom_hook=bool(custom_hook),
                    voice_segments=(vo_data or {}).get("segments", []),
                    voice_file=(vo_data or {}).get("audio_path") if vo_ts else None,
                    bounds=(m_start, m_end), spans=spans, bgm=file_bgm,
                    overlays=applied_overlays if spans else broll_aktif,
                    speakers=diarization_data, split=use_split,
                )
            except Exception as exc:
                # Never publish an unintentionally uncaptioned clip on capture failure.
                _trace_render_failure(exc, render_stage, rank, fallback=True)
                from copy import copy
                fallback = copy(cfg)
                fallback.editor_capture = None
                return proses_klip(rank, clip, rasio, glitch_ts, data_segmen, fallback,
                                   video_encoder, diarization_data)

        render_stage = "thumbnail"
        judul_thumbnail = judul_en or judul or f"Highlight {rank}"
        part, frame = thumbnail_core.pick_frame([count for _, count in cover_sources])
        buat_thumbnail(cover_sources[part][0], out_thm, judul_thumbnail, cfg, frame / thumbnail_core.FPS)

        manifest_item["status"] = "success"
        manifest_item["video_exists"] = os.path.exists(out_vid)
        manifest_item["thumbnail_exists"] = os.path.exists(out_thm)

        print(f"✅ [Rank {rank}] Selesai.")
        return manifest_item

    except subprocess.CalledProcessError as e:
        _trace_render_failure(e, render_stage, rank)
        print(f"\n❌ ERROR: FFmpeg gagal. Error: {e}")
        manifest_item["status"] = "failed"
        manifest_item["error"] = str(e)
        manifest_item["video_exists"] = os.path.exists(out_vid)
        manifest_item["thumbnail_exists"] = os.path.exists(out_thm)
        return manifest_item

    except Exception as e:
        _trace_render_failure(e, render_stage, rank)
        print(f"\n❌ ERROR: Kegagalan tak terduga. Error: {e}")
        manifest_item["status"] = "failed"
        manifest_item["error"] = str(e)
        manifest_item["video_exists"] = os.path.exists(out_vid)
        manifest_item["thumbnail_exists"] = os.path.exists(out_thm)
        return manifest_item

    finally:
        files_to_remove = [h_ts, m_ts, a_hook, a_main, h_silent, m_silent, *segment_temps]
        if dev_dual:
            files_to_remove.extend([h_ts_dev, m_ts_dev])
            files_to_remove.extend(render_hybrid.dev_video_path(p) for p in [h_silent, m_silent])
            
        for br in broll_aktif:
            files_to_remove.append(br["filepath"])

        for f_path in files_to_remove:
            if os.path.exists(f_path):
                os.remove(f_path)
