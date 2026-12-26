"""
clipping.config — Master Configuration (Dashboard)

Menyimpan semua default value dan membangun config dari CLI args.
"""

import argparse
from copy import deepcopy
from dataclasses import replace
import hashlib
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

from clipping.contracts import DEFAULT_TOP_RATIO, validate_layout


def load_cli_environment():
    """Legacy CLI and Studio entry points opt in to reading .env."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv()


# ==============================================================================
# DEFAULT VALUES  (sama persis dengan Cell 0 notebook)
# ==============================================================================

BASE_DIR = os.getcwd()
FONT_DIR = os.path.abspath(os.path.join(BASE_DIR, "custom_fonts"))

# 1. PENGATURAN UTAMA
JUMLAH_CLIP = 7
PILIHAN_RASIO = "9:16"

# 2. PENGATURAN KONTEN & HOOK
MAX_KATA_PER_SUBTITLE = 5
DURASI_HOOK = 3
USE_BROLL = True
USE_HOOK_GLITCH = True
USE_SPLIT_SCREEN = False
USE_CAMERA_SWITCH = False
DIARIZATION_NUM_SPEAKERS = "auto"
SWITCH_HOLD_DURATION = 2.0
SWITCH_BLEND_DURATION = 0.0  # 0 = instant snap, >0 = smooth blend in seconds

# Source Platform
SOURCE_PLATFORM = "youtube"

# 3. PENGATURAN SUBTITLE & TIPOGRAFI (ASS STYLE)
USE_ADVANCED_TEXT = False
USE_ADVANCED_TEXT_ON_HOOK = False
USE_KARAOKE_EFFECT = True

GAYA_FONT_AKTIF = "HORMOZI"

DAFTAR_FONT = {
    "DEFAULT": {
        "utama": {
            "nama": "Montserrat Black",
            "file": "Montserrat-Black.ttf",
            "url": "https://raw.githubusercontent.com/JulietaUla/Montserrat/master/fonts/ttf/Montserrat-Black.ttf",
            "bold": 1,
        },
        "khusus": {
            "nama": "Montserrat Medium",
            "file": "Montserrat-Medium.ttf",
            "url": "https://raw.githubusercontent.com/JulietaUla/Montserrat/master/fonts/ttf/Montserrat-Medium.ttf",
            "bold": 0,
        },
    },
    "STORYTELLER": {
        "utama": {
            "nama": "Inter",
            "file": "Inter-Regular.ttf",
            "url": "https://cdn.jsdelivr.net/fontsource/fonts/inter@latest/latin-400-normal.ttf",
            "bold": 0,
        },
        "khusus": {
            "nama": "Lora",
            "file": "Lora-Bold.ttf",
            "url": "https://cdn.jsdelivr.net/fontsource/fonts/lora@latest/latin-700-normal.ttf",
            "bold": 1,
        },
    },
    "HORMOZI": {
        "utama": {
            "nama": "Montserrat",
            "file": "Montserrat-Regular.ttf",
            "url": "https://cdn.jsdelivr.net/fontsource/fonts/montserrat@latest/latin-400-normal.ttf",
            "bold": 0,
        },
        "khusus": {
            "nama": "Anton",
            "file": "Anton-Regular.ttf",
            "url": "https://cdn.jsdelivr.net/fontsource/fonts/anton@latest/latin-400-normal.ttf",
            "bold": 0,
        },
    },
    "CINEMATIC": {
        "utama": {
            "nama": "Roboto",
            "file": "Roboto-Regular.ttf",
            "url": "https://cdn.jsdelivr.net/fontsource/fonts/roboto@latest/latin-400-normal.ttf",
            "bold": 0,
        },
        "khusus": {
            "nama": "Bebas Neue",
            "file": "BebasNeue-Regular.ttf",
            "url": "https://cdn.jsdelivr.net/fontsource/fonts/bebas-neue@latest/latin-400-normal.ttf",
            "bold": 0,
        },
    },
}

# Khusus 9:16 (Vertikal)
ASS_ALIGN_916 = 2
ASS_MARGIN_916 = 450
ASS_FONT_916 = 90
SCALE_KATA_KHUSUS_916 = ASS_FONT_916 + 120

# Khusus 16:9 (Horizontal)
ASS_ALIGN_169 = 2
ASS_MARGIN_169 = 70
ASS_FONT_169 = 80
SCALE_KATA_KHUSUS_169 = ASS_FONT_169 + 120

# Warna Kata Khusus  (Format ASS: BGR -> &H[Blue][Green][Red]&)
WARNA_KATA_KHUSUS = "&HFFFFFF&"

# 4. PENGATURAN ASSET EKSTERNAL
NAMA_FONT_THUMBNAIL = "Montserrat-Black.ttf"
URL_FONT_THUMBNAIL = (
    "https://github.com/JulietaUla/Montserrat/raw/master/fonts/ttf/Montserrat-Black.ttf"
)

URL_GLITCH_VIDEO = "https://www.youtube.com/watch?v=5nBcNRYmjs0"
# Tasks FaceDetector in MediaPipe 0.10.21 uses the short-range 896-box graph.
# A distinct, versioned filename prevents reuse of the incompatible full-range cache.
MEDIAPIPE_MODEL_FILENAME = "blaze_face_short_range_v1.tflite"
URL_MEDIAPIPE_MODEL = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"

# 5. PENGATURAN Auto-BGM & Audio Ducking
USE_AUTO_BGM = True
BGM_BASE_VOLUME = 0.25
BGM_MODE = "ducking"  # 'ducking' = sidechain compress, 'background' = constant volume mix

# Daftar mood yang didukung (sesuai nama folder di assets/bgm/)
BGM_MOODS = ["chill", "epic", "sad", "upbeat", "suspense"]
BGM_DIR = os.path.abspath(os.path.join(BASE_DIR, "assets", "bgm"))

# Whisper
WHISPER_MODEL = "medium"
WHISPER_DEVICE = "auto"
WHISPER_COMPUTE_TYPE = "float16"
DOWNLOAD_SOURCE_HEIGHT = "max"
VIDEO_QUALITY_CQ = 23
VIDEO_QUALITY_CRF = 20
VIDEO_PRESET = "auto"
VIDEO_SCALE_ALGO = "lanczos"
RENDER_OUTPUT_HEIGHT = 1080

# AI Provider
AI_PROVIDER = "gemini"
NVIDIA_MODEL = "deepseek-ai/deepseek-v4-pro"
GEMINI_MODEL = "gemini-3-flash-preview"
GEMINI_FALLBACK_MODEL = "gemini-2.5-flash"


# ==============================================================================
# HELPERS
# ==============================================================================


def _make_url_slug(url: str, index: int) -> str:
    """Generate a short, filesystem-safe slug from a URL for output isolation."""
    video_id = ""
    if "youtube.com" in url or "youtu.be" in url:
        match = re.search(r'(?:v=|youtu\.be/)([a-zA-Z0-9_-]{11})', url)
        if match:
            video_id = match.group(1)
    elif "tiktok.com" in url:
        match = re.search(r'/video/(\d+)', url)
        if match:
            video_id = match.group(1)[:12]
    elif "instagram.com" in url:
        match = re.search(r'/(?:reel|p)/([a-zA-Z0-9_-]+)', url)
        if match:
            video_id = match.group(1)[:12]

    if video_id:
        return f"video_{index + 1}_{video_id}"
    else:
        short_hash = hashlib.md5(url.encode()).hexdigest()[:8]
        return f"video_{index + 1}_{short_hash}"


# ==============================================================================
# CLI PARSER
# ==============================================================================


def _parse_speakers(val: str) -> str | int:
    if val.lower() == "auto":
        return "auto"
    try:
        return int(val)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{val}' is not a valid integer or 'auto'")


def _parse_download_height(val: str) -> str | int:
    """
    Parse desired download source height.

    Accepts:
    - `max` to always prefer the highest available quality.
    - positive integers like 1080, 1440, 2160 to cap source resolution.
    """
    if val.lower() == "max":
        return "max"
    try:
        parsed = int(val)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"'{val}' is not valid. Use 'max' or an integer height (e.g. 1080, 1440, 2160)."
        ) from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("Download source height must be a positive integer.")
    return parsed


# The Python API uses these same defaults without constructing a parser.
_RUNTIME_DEFAULTS = dict(
    yt_cookies=None,
    source=SOURCE_PLATFORM,
    tiktok=False,
    clips=JUMLAH_CLIP,
    ratio=PILIHAN_RASIO,
    layout="standard",
    facecam_roi="auto",
    top_ratio=DEFAULT_TOP_RATIO,
    auto_facecam_height=False,
    game_crop="1:1",
    source_height=DOWNLOAD_SOURCE_HEIGHT,
    render_height=str(RENDER_OUTPUT_HEIGHT),
    words_per_sub=MAX_KATA_PER_SUBTITLE,
    hook_duration=DURASI_HOOK,
    hook_source=None,
    hook_source_start=0.0,
    no_broll=False,
    no_hook=False,
    cleanup_source=False,
    no_bgm=False,
    bgm_mode=BGM_MODE,
    no_karaoke=False,
    split_screen=USE_SPLIT_SCREEN,
    diarization_speakers=DIARIZATION_NUM_SPEAKERS,
    camera_switch=USE_CAMERA_SWITCH,
    switch_hold_duration=SWITCH_HOLD_DURATION,
    switch_blend_duration=SWITCH_BLEND_DURATION,
    no_subs=False,
    dynamic_split=False,
    split_trigger="diarization",
    split_zoom=1.0,
    split_v_align=0.5,
    split_auto_zoom=False,
    split_max_zoom=2.5,
    font_style=GAYA_FONT_AKTIF,
    advanced_text=USE_ADVANCED_TEXT,
    advanced_text_hook=USE_ADVANCED_TEXT_ON_HOOK,
    use_dlp_subs=False,
    use_replay_heatmap=True,
    whisper_model=WHISPER_MODEL,
    whisper_device=WHISPER_DEVICE,
    whisper_compute_type=WHISPER_COMPUTE_TYPE,
    face_detector="mediapipe",
    yolo_size="8m",
    ai_provider=AI_PROVIDER,
    nvidia_model=NVIDIA_MODEL,
    gemini_model=GEMINI_MODEL,
    litellm_model=None,
    vllm_model=None,
    vllm_chunk_transcript=False,
    vllm_shortlist=False,
    vllm_base_url=None,
    local_max_tokens=None,
    vllm_context_limit=None,
    vllm_timeout=None,
    gemini_fallback_model=GEMINI_FALLBACK_MODEL,
    load_gemini_json=False,
    box_face_detection=False,
    dev_mode=False,
    dev_mode_with_output=False,
    dev_mode_with_output_merge=False,
    track_lines=False,
    static_crop=False,
    track_step=None,
    track_deadzone=None,
    track_smooth=None,
    track_jitter=None,
    track_snap=None,
    track_conf=0.55,
    track_smooth_window=12,
    scene_cut_threshold=18,
    track_iou_threshold=0.2,
    video_bitrate="auto",
    video_sharpen=False,
    video_cq=VIDEO_QUALITY_CQ,
    video_crf=VIDEO_QUALITY_CRF,
    video_preset=VIDEO_PRESET,
    video_scale_algo=VIDEO_SCALE_ALGO,
    hook_v2=False,
    hook_v2_items=3,
    hook_v2_style="controversial_fast_glitch",
    white_flash_duration=0.12,
    no_segment_trim=False,
    silence_trim=False,
    voiceover=False,
    voiceover_voice="en-GB-MaisieNeural",
    voiceover_lang="en",
    voiceover_style="analysis",
    voiceover_length="short",
    voiceover_volume=1.0,
    original_volume=0.15,
    edge_glow=False,
    edge_glow_mode="smooth",
    watermark=False,
    text=None,
    image=None,
    opacity=70,
    position="center-right",
    padding=0,
    watermark_font_size=0,
    watermark_scale=15,
)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="🎬 OpenSource Clipping — AI Auto-Clipper & Teaser Generator",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog='Example: python main.py --url "VIDEO_URL" --layout gaming-split '
               '--facecam-roi 24:480:400:240 --game-crop 3:4',
    )

    # --- Pengaturan utama ---
    p.add_argument(
        "--url", "-u", required=False, nargs="+",
        help="One or more video URLs to process (space-separated). Supports YouTube, TikTok, Instagram, Google Drive.",
    )
    p.add_argument(
        "--reuse-source-video", type=Path, metavar="MP4",
        help="Read an existing MP4 instead of downloading --url. With --use-dlp-subs, also read adjacent YouTube JSON3 subtitles.",
    )
    p.add_argument(
        "--yt-cookies", type=str,
        help="Cookies from browser (e.g. 'chrome', 'firefox') or path to cookies.txt for yt-dlp",
    )
    p.add_argument(
        "--source",
        choices=["youtube", "tiktok", "instagram", "gdrive"],
        help="Video source platform. Determines download behavior and subtitle availability.",
    )
    p.add_argument(
        "--tiktok",
        action="store_true",
        help="[DEPRECATED] Use --source tiktok instead.",
    )
    p.add_argument(
        "--clips",
        "-n",
        type=int,
        help="Number of highlight clips to generate",
    )
    p.add_argument(
        "--ratio",
        "-r",
        choices=["9:16", "16:9", "1:1", "3:4", "4:5"],
        help="Output aspect ratio",
    )
    p.add_argument(
        "--source-height",
        type=_parse_download_height,
        help="Preferred source download max height. Use 'max' to fetch highest available quality.",
    )
    p.add_argument(
        "--render-height",
        help="Target output height for the render. Use 'source' to match the source video height, or a number (e.g. 1080, 1440).",
    )

    gaming = p.add_argument_group("Gaming split (9:16)")
    gaming.add_argument("--layout", choices=["standard", "gaming-split"],
                        help="Show the streamer above a center crop of the gameplay.")
    gaming.add_argument("--facecam-roi", metavar="auto|X:Y:W:H",
                        help="Detect a stable side webcam or crop this rectangle in source pixels.")
    gaming.add_argument("--top-ratio", type=float,
                        help="Facecam share of the canvas height (0 < fraction < 1). Gameplay gets the rest.")
    gaming.add_argument("--auto-facecam-height", action="store_true",
                        help="Match the top panel height to the selected webcam aspect ratio per clip.")
    gaming.add_argument("--game-crop", choices=["1:1", "3:4"],
                        help="Center crop of the source before filling the bottom panel.")

    # --- Konten & Hook ---
    p.add_argument(
        "--words-per-sub",
        type=int,
        help="Max words per karaoke subtitle group",
    )
    p.add_argument(
        "--hook-duration",
        type=int,
        help="Hook teaser duration in seconds",
    )
    p.add_argument(
        "--hook-source",
        help="Google Drive URL or local path for a single custom hook video (.mp4)",
    )
    p.add_argument(
        "--hook-source-start",
        type=float,
        help="Start time in seconds for the custom hook video",
    )
    p.add_argument("--no-broll", action="store_true", help="Disable B-roll footage")
    p.add_argument("--no-hook", action="store_true", help="Disable hook glitch teaser")
    p.add_argument(
        "--cleanup-source",
        action="store_true",
        help="Auto-delete the downloaded source video after rendering to save disk space (useful for batch runs).",
    )
    p.add_argument("--no-bgm", action="store_true", help="Disable background music")
    p.add_argument(
        "--bgm-mode",
        choices=["ducking", "background"],
        help="BGM mixing mode: 'ducking' (sidechain compress — BGM auto-lowers during speech) or 'background' (constant low volume mix)",
    )
    p.add_argument(
        "--no-karaoke",
        action="store_true",
        help="Disable karaoke highlight effect (use clean text instead)",
    )
    p.add_argument(
        "--split-screen",
        action="store_true",
        help="Enable split-screen mode for podcast with 2 speakers (9:16 only, requires HF_TOKEN for Pyannote)",
    )
    p.add_argument(
        "--diarization-speakers",
        type=_parse_speakers,
        help="Number of speakers for diarization, or 'auto' to auto-detect visually (used with --split-screen or --camera-switch)",
    )
    p.add_argument(
        "--camera-switch",
        action="store_true",
        help="Enable camera-switch mode for podcast (9:16 only, requires HF_TOKEN). "
        "Mutually exclusive with --split-screen; split-screen takes precedence if both are set.",
    )
    p.add_argument(
        "--switch-hold-duration",
        type=float,
        help="Minimum seconds to hold on the current speaker before switching cameras (camera-switch mode only)",
    )
    p.add_argument(
        "--switch-blend-duration",
        type=float,
        help="Blend duration when switching speakers (0 = instant snap, 0.2 = smooth 200ms transition). Default is 0 (instant snap).",
    )
    p.add_argument(
        "--no-subs",
        action="store_true",
        help="Disable all subtitle rendering (useful if you only want the video without text)",
    )
    p.add_argument(
        "--dynamic-split",
        action="store_true",
        help="Automatically switch between full-screen (1 speaker) and split-screen (2 speakers) based on who is talking. Only active with --split-screen.",
    )
    p.add_argument(
        "--split-trigger",
        choices=["diarization", "face"],
        help="The trigger used to decide when to split the screen. 'diarization' uses audio (who is talking), 'face' uses video (how many faces are visible).",
    )


    # --- Split Screen Optimizations ---
    p.add_argument(
        "--split-zoom",
        type=float,
        help="Zoom factor for split-screen panels (e.g. 1.2, 1.5). Default is 1.0 (no zoom).",
    )
    p.add_argument(
        "--split-v-align",
        type=float,
        help="Vertical alignment for split-screen panels (0.0=top, 0.5=center, 1.0=bottom). Default is 0.5 (center).",
    )
    p.add_argument(
        "--split-auto-zoom",
        action="store_true",
        help="Automatically zoom in each split-screen panel until only one person is visible in each frame.",
    )
    p.add_argument(
        "--split-max-zoom",
        type=float,
        help="Maximum zoom factor allowed for auto-zoom (default: 2.5).",
    )


    # --- Subtitle & Tipografi ---
    p.add_argument(
        "--font-style",
        choices=["DEFAULT", "STORYTELLER", "HORMOZI", "CINEMATIC"],
        help="Font style preset",
    )
    p.add_argument(
        "--advanced-text",
        action="store_true",
        help="Enable advanced kinetic typography",
    )
    p.add_argument(
        "--advanced-text-hook",
        action="store_true",
        help="Enable advanced typography on hook",
    )

    p.add_argument(
        "--no-replay-heatmap",
        dest="use_replay_heatmap",
        action="store_false",
        help="Disable YouTube replay hints for AI clip selection (enabled when available).",
    )

    # --- Whisper ---
    p.add_argument(
        "--use-dlp-subs",
        action="store_true",
        help="Use yt-dlp to download auto/manual subtitles to speed up process (skipping Whisper if found)",
    )
    p.add_argument(
        "--whisper-model", help="Faster-Whisper model size"
    )
    p.add_argument(
        "--whisper-device",
        choices=["cuda", "cpu", "auto"],
        help="Device for Whisper inference",
    )
    p.add_argument(
        "--whisper-compute-type",
        help="Compute type for Whisper (float16, int8, etc.)",
    )

    # --- Gemini & Face Detection ---
    p.add_argument(
        "--face-detector",
        choices=["mediapipe", "yolo"],
        help="AI model for face tracking (mediapipe is CPU, yolo uses GPU if available)",
    )
    p.add_argument(
        "--yolo-size",
        choices=["8n", "8s", "8m", "8n_v2", "9c"],
        help="YOLO face model version/size (8n, 8s, 8m, 8n_v2, 9c). Only active if --face-detector yolo",
    )
    p.add_argument(
        "--ai-provider",
        choices=["gemini", "nvidia", "vllm", "litellm"],
        help="AI provider for video analysis (gemini, nvidia, self-hosted vllm, or litellm).",
    )
    p.add_argument(
        "--nvidia-model",
        help="Model name for NVIDIA NIM API (e.g. deepseek-ai/deepseek-v3).",
    )
    p.add_argument("--gemini-model", help="Gemini model name")
    p.add_argument("--litellm-model",
                   help="LiteLLM model with provider prefix, e.g. anthropic/claude-sonnet-4-5 (default: LITELLM_MODEL).")
    p.add_argument("--vllm-model", help="vLLM served model/alias (default: VLLM_MODEL or Gemma 4 E2B QAT 4-bit).")
    p.add_argument("--vllm-chunk-transcript", action="store_true",
                   help="Legacy alias for --ai-chunk-mode always on any AI provider.")
    p.add_argument("--vllm-shortlist", action="store_true",
                   help="Score candidates across the full transcript, then generate metadata for one winning clip.")
    p.add_argument("--local-base-url", dest="vllm_base_url", help="vLLM service URL, with optional /v1 (default: VLLM_BASE_URL or http://127.0.0.1:8001).")
    p.add_argument("--local-max-tokens", type=int, help="vLLM output token budget (default: VLLM_MAX_TOKENS or 4096).")
    p.add_argument("--local-context-limit", dest="vllm_context_limit", type=int, help="Optional vLLM client context ceiling; cannot increase server capacity.")
    p.add_argument("--local-timeout", dest="vllm_timeout", type=float, help="vLLM request/retry deadline in seconds (default: VLLM_TIMEOUT or 900).")
    # --- Universal AI provider settings (shared by all analysis providers) ---
    p.add_argument("--ai-model", help="Unified AI model id; legacy provider model flags still work.")
    p.add_argument("--ai-chunk-mode", choices=["off", "auto", "always"],
                   help="Adaptive transcript chunking: off, auto (default; only when needed) or always.")
    p.add_argument("--ai-strategy", choices=["auto", "full", "shortlist"],
                   help="Chunk strategy: full metadata per window, shortlist then metadata, or auto.")
    p.add_argument("--ai-context-window", type=int,
                   help="Verified model context window in tokens (unknown stays unknown).")
    p.add_argument("--ai-request-budget", type=int,
                   help="Operational token cap for one complete request (prompt, schema, output, margin).")
    p.add_argument("--ai-max-output-tokens", type=int, help="Output token reservation for analysis requests.")
    p.add_argument("--ai-shortlist-max-tokens", type=int, help="Output budget for shortlist selection requests.")
    p.add_argument("--ai-chunk-overlap", type=int, help="Approximate overlap tokens between transcript windows.")
    p.add_argument("--ai-tpm", help="Tokens-per-minute quota (number or 'unlimited').")
    p.add_argument("--ai-rpm", help="Requests-per-minute quota (number or 'unlimited').")
    p.add_argument("--ai-tpd", help="Tokens-per-day quota (number or 'unlimited').")
    p.add_argument("--ai-rpd", help="Requests-per-day quota (number or 'unlimited').")
    p.add_argument("--ai-concurrency", type=int, help="Concurrent AI requests (default 1).")
    p.add_argument("--ai-request-timeout", type=float, help="Per-request timeout in seconds.")
    p.add_argument("--ai-job-timeout", type=float, help="Overall AI job deadline in seconds.")
    p.add_argument("--ai-resume", action="store_true", help="Resume compatible saved AI checkpoints.")
    p.add_argument("--ai-profile", help="Named provider/quota profile from clipping/providers/profiles.")
    p.add_argument("--ai-shortlist-candidates", type=int,
                   help="Candidate highlights requested per shortlist window.")
    p.add_argument("--ai-safety-margin", type=int,
                   help="Extra token safety margin added to every measured request (minimum 0).")
    p.add_argument("--ai-request-byte-limit",
                   help="Maximum serialized request bytes (number or 'unlimited'; unknown if unset).")
    p.add_argument(
        "--gemini-fallback-model",
        help="Fallback Gemini model for voiceover scripts and legacy clients. Shared clip analysis stays on the selected model.",
    )
    p.add_argument(
        "--load-gemini-json",
        action="store_true",
        help="Load the saved gemini_response.json from outputs dir to bypass the AI generation step (useful for debugging)",
    )
    p.add_argument(
        "--box-face-detection",
        action="store_true",
        help="Draw a yellow bounding box around the detected face for debugging/tracking visualization",
    )
    p.add_argument(
        "--dev-mode",
        action="store_true",
        help="Show the 9:16 tracking preview. In Gaming Split, show face detections and both crop regions.",
    )
    p.add_argument(
        "--dev-mode-with-output",
        action="store_true",
        help="Render BOTH the Dev Mode visualization AND the standard output video simultaneously.",
    )
    p.add_argument(
        "--dev-mode-with-output-merge",
        action="store_true",
        help="Render a merged side-by-side video of both Dev Mode and standard output.",
    )
    p.add_argument(
        "--track-lines",
        action="store_true",
        help="Draw crosshair tracking lines extending from the face box to the boundaries",
    )
    p.add_argument(
        "--static-crop",
        action="store_true",
        help="Disable face tracking and use static center crop for 1:1, 3:4, and 4:5 ratios",
    )

    # --- Smart Auto-Framing / Tracking ---
    p.add_argument(
        "--track-step",
        type=float,
        help="Face detection frequency in seconds (default: 0.25)",
    )
    p.add_argument(
        "--track-deadzone",
        type=float,
        help="Camera deadzone ratio (default: 0.15)",
    )
    p.add_argument(
        "--track-smooth",
        type=float,
        help="Camera smoothing speed (default: 0.30)",
    )
    p.add_argument(
        "--track-jitter",
        type=int,
        help="Pixel jitter threshold (default: 5)",
    )
    p.add_argument(
        "--track-snap",
        type=float,
        help="Face jump snap threshold (default: 0.25)",
    )
    p.add_argument(
        "--track-conf",
        type=float,
        help="[Experimental] Higher confidence threshold for face detection to prevent ghosts (default: 0.55)",
    )
    p.add_argument(
        "--track-smooth-window",
        type=int,
        help="[Experimental] Majority-vote window for layout stability (default: 12 frames)",
    )
    p.add_argument(
        "--scene-cut-threshold",
        type=int,
        help="[Experimental] Visibility change threshold to detect camera cuts and reset layout history (default: 18)",
    )
    p.add_argument(
        "--track-iou-threshold",
        type=float,
        help="[Experimental] Box overlap threshold to merge duplicate detections (default: 0.2)",
    )
    p.add_argument(
        "--video-bitrate",
        help="Target video bitrate (e.g. 8M, 12M, auto). 'auto' scales based on resolution.",
    )
    p.add_argument(
        "--video-sharpen",
        action="store_true",
        help="Apply a subtle sharpening filter for clearer output.",
    )
    p.add_argument(
        "--video-cq",
        type=int,
        help="NVENC constant quality value (lower is sharper, bigger file).",
    )
    p.add_argument(
        "--video-crf",
        type=int,
        help="libx264 CRF value (lower is sharper, bigger file).",
    )
    p.add_argument(
        "--video-preset",
        help="Override encoder preset for NVENC/libx264, or 'auto' to keep defaults.",
    )
    p.add_argument(
        "--video-scale-algo",
        choices=["lanczos", "bicubic", "bilinear", "area"],
        help="Resize algorithm for OpenCV scaling steps during rendering.",
    )

    # --- Hook V2 & Segment Trimming ---
    hook_v2_group = p.add_argument_group("Hook V2 & Segment Trimming")
    hook_v2_group.add_argument(
        "--hook-v2",
        action="store_true",
        help="Enable Multi-Hook Intro V2 mode (3-4 micro-hook clips with flash/glitch transitions).",
    )
    hook_v2_group.add_argument(
        "--hook-v2-items",
        type=int,
        help="Number of micro-hooks to generate in V2 mode.",
    )
    hook_v2_group.add_argument(
        "--hook-v2-style",
        help="Style prompt hint for AI to pick the hook style.",
    )
    hook_v2_group.add_argument(
        "--white-flash-duration",
        type=float,
        help="Duration of white flash transition between hooks (seconds).",
    )
    hook_v2_group.add_argument(
        "--no-segment-trim",
        action="store_true",
        help="Disable AI segment trimming (render full start-to-end instead of keep_segments).",
    )
    hook_v2_group.add_argument(
        "--silence-trim",
        action="store_true",
        help="Instruct AI to aggressively trim silence/dead air from clips.",
    )

    # --- Voice-Over Commentary Pipeline ---
    vo_group = p.add_argument_group("Voice-Over Commentary (TTS)")
    vo_group.add_argument(
        "--voiceover",
        action="store_true",
        help="Enable AI voice-over commentary mode using Gemini and edge-tts.",
    )
    vo_group.add_argument(
        "--voiceover-voice",
        help="TTS voice for edge-tts (e.g. id-ID-ArdiNeural, en-US-AvaNeural).",
    )
    vo_group.add_argument(
        "--voiceover-lang",
        choices=["id", "en"],
        help="Language for the commentary script generation.",
    )
    vo_group.add_argument(
        "--voiceover-style",
        choices=["analysis", "reaction", "lesson", "summary"],
        help="Style of the generated commentary.",
    )
    vo_group.add_argument(
        "--voiceover-length",
        choices=["short", "normal", "long"],
        help="Length of the generated commentary (short: ~10s, normal: ~30s, long: ~50s).",
    )
    vo_group.add_argument(
        "--voiceover-volume",
        type=float,
        help="Volume of the voice-over audio (0.0 to 1.0+).",
    )
    vo_group.add_argument(
        "--original-volume",
        type=float,
        help="Volume of the original video audio when voice-over is active.",
    )
    vo_group.add_argument(
        "--edge-glow",
        action="store_true",
        help="Enable ambient edge glow effect on the entire clip (hook, clip, broll, voiceover). Without this flag, glow only appears on voice-over intro.",
    )
    vo_group.add_argument(
        "--edge-glow-mode",
        choices=["default", "smooth", "full"],
        help=(
            "Edge glow rendering strategy. "
            "'default': 10s loop (original, may stutter at loop point). "
            "'smooth': 10s loop with auto-adjusted speed for seamless looping. "
            "'full': render glow for the full video duration (no loop needed, "
            "heavier but zero stutter)."
        ),
    )

    # --- Watermark ---
    wm_group = p.add_argument_group("Watermark")
    wm_group.add_argument(
        "--watermark",
        action="store_true",
        help="Enable watermark overlay on rendered clips.",
    )
    wm_group.add_argument(
        "--text",
        help="Watermark text to overlay (e.g. 'Channel Name').",
    )
    wm_group.add_argument(
        "--image",
        help="Path to watermark image file (supports PNG, JPG, JPEG, WEBP). PNG with transparency recommended.",
    )
    wm_group.add_argument(
        "--opacity",
        type=int,
        help="Watermark opacity in percent (1-100). Default: 70.",
    )
    wm_group.add_argument(
        "--position",
        choices=[
            "top-left", "top-center", "top-right",
            "center-left", "center", "center-right",
            "bottom-left", "bottom-center", "bottom-right",
        ],
        help="Watermark position on the video frame.",
    )
    wm_group.add_argument(
        "--padding",
        type=int,
        help="Watermark padding from the nearest edge in pixels.",
    )
    wm_group.add_argument(
        "--watermark-font-size",
        type=int,
        help="Watermark font size in pixels. 0 = auto (3%% of frame height).",
    )
    wm_group.add_argument(
        "--watermark-scale",
        type=int,
        help="Watermark image height as %% of frame height (1-100). Default: 15.",
    )

    p.set_defaults(**_RUNTIME_DEFAULTS)
    return p


def whisper_runtime_compute_type(device: str, compute_type: str) -> str:
    """Use INT8 on a CPU when the requested GPU default is FP16."""
    if compute_type != "float16":
        return compute_type
    if device == "auto":
        from ctranslate2 import get_cuda_device_count

        device = "cuda" if get_cuda_device_count() else "cpu"
    return "int8" if device == "cpu" else compute_type


def build_config(argv: list[str] | None = None) -> SimpleNamespace:
    """Parse CLI args and merge with defaults into a config namespace."""
    load_cli_environment()
    parser = _build_parser()
    args = parser.parse_args(argv)

    # Validate: --url is required
    if not args.url:
        parser.error("--url is required.")
    try:
        validate_layout(args.layout, args.ratio, args.facecam_roi, args.top_ratio, args.game_crop,
                        auto_facecam_height=args.auto_facecam_height,
                        other_camera=args.split_screen or args.camera_switch or args.dynamic_split)
        if args.layout == "gaming-split" and sum((
            args.dev_mode, args.dev_mode_with_output, args.dev_mode_with_output_merge,
        )) > 1:
            raise ValueError("Gaming Split accepts only one of --dev-mode, --dev-mode-with-output "
                             "and --dev-mode-with-output-merge.")
    except ValueError as exc:
        parser.error(str(exc))
    if args.vllm_shortlist and (args.ai_provider != "vllm" or args.clips != 1):
        parser.error("--vllm-shortlist requires --ai-provider vllm and --clips 1.")

    # Normalize URL list for batch support
    url_list = args.url if isinstance(args.url, list) else ([args.url] if args.url else [])
    reuse_source = args.reuse_source_video
    if reuse_source is not None:
        if len(url_list) != 1 or args.cleanup_source:
            parser.error("--reuse-source-video requires exactly one --url and cannot be combined with --cleanup-source.")
        reuse_source = reuse_source.resolve()
        if reuse_source.suffix.lower() != ".mp4" or not reuse_source.is_file() or reuse_source.stat().st_size == 0:
            parser.error("--reuse-source-video requires an existing nonempty MP4 file.")
        if reuse_source.parent == Path.cwd() or reuse_source.is_relative_to(Path.cwd() / "outputs"):
            parser.error("Run --reuse-source-video from a new working directory to keep source files separate from render outputs.")

    # Validate watermark args
    if args.watermark:
        if not args.text and not args.image:
            parser.error("--watermark membutuhkan --text atau --image.")
        if not (1 <= args.opacity <= 100):
            parser.error(f"--opacity harus antara 1-100, diberikan: {args.opacity}")
        if args.padding < 0:
            parser.error(f"--padding tidak boleh negatif, diberikan: {args.padding}")
        if args.watermark_font_size < 0:
            parser.error(f"--watermark-font-size tidak boleh negatif, diberikan: {args.watermark_font_size}")
        if not (1 <= args.watermark_scale <= 100):
            parser.error(f"--watermark-scale harus antara 1-100, diberikan: {args.watermark_scale}")
        if args.image:
            if not os.path.exists(args.image):
                parser.error(f"File watermark image tidak ditemukan: {args.image}")
            valid_exts = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff")
            if not args.image.lower().endswith(valid_exts):
                parser.error(
                    f"Format file watermark image tidak didukung: {args.image}. "
                    f"Format yang didukung: {', '.join(valid_exts)}"
                )

    # Track which unified flags the operator actually typed, so a parser default
    # never outranks an environment variable or a selected profile.
    options = dict(vars(args))
    explicit_ai = set()
    explicit_legacy_models = set()
    legacy_model_flags = {
        "--vllm-model": "vllm", "--litellm-model": "litellm",
        "--gemini-model": "gemini", "--nvidia-model": "nvidia",
    }
    for token in (argv if argv is not None else sys.argv[1:]):
        if token.startswith("--ai-"):
            explicit_ai.add(token[2:].split("=", 1)[0].replace("-", "_")[3:])
        flag = token.split("=", 1)[0]
        if flag in legacy_model_flags:
            explicit_legacy_models.add(legacy_model_flags[flag])
    options["ai_cli_explicit"] = explicit_ai
    options["ai_legacy_model_explicit"] = explicit_legacy_models
    return build_runtime_config(
        base_dir=os.getcwd(), url_list=url_list, reuse_source=reuse_source, options=options
    )


def build_runtime_config(*, base_dir: str, url_list: list[str], options: dict,
                         reuse_source: Path | None = None, environ=None) -> SimpleNamespace:
    """Build a runner namespace from validated, typed inputs, independent of argv."""
    options = dict(options)
    ai_fields = (
        "provider", "model", "chunk_mode", "strategy", "context_window",
        "request_budget", "max_output_tokens", "shortlist_max_tokens", "chunk_overlap",
        "tpm", "rpm", "tpd", "rpd", "concurrency", "request_timeout", "job_timeout",
        "resume", "profile", "shortlist_candidates", "safety_margin", "request_byte_limit",
    )
    explicit = {
        name for name in ai_fields
        if options.get(f"ai_{name}") is not None
        and options.get(f"ai_{name}") is not False
        and options.get(f"ai_{name}") != _RUNTIME_DEFAULTS.get(f"ai_{name}")
    }
    explicit.update(options.get("ai_cli_explicit") or ())
    options["ai_cli_explicit"] = explicit
    legacy_models = set(options.get("ai_legacy_model_explicit") or ())
    for provider_name, attr in (
        ("vllm", "vllm_model"), ("litellm", "litellm_model"),
        ("gemini", "gemini_model"), ("nvidia", "nvidia_model"),
    ):
        value = options.get(attr)
        if value is not None and value != _RUNTIME_DEFAULTS.get(attr):
            legacy_models.add(provider_name)
    options["ai_legacy_model_explicit"] = legacy_models
    args = SimpleNamespace(**{**_RUNTIME_DEFAULTS, **options})
    env = os.environ if environ is None else environ
    outputs_dir = os.path.abspath(os.path.join(base_dir, "outputs"))
    os.makedirs(outputs_dir, exist_ok=True)
    font_dir = os.path.abspath(os.path.join(base_dir, "custom_fonts"))
    os.makedirs(font_dir, exist_ok=True)

    cfg = SimpleNamespace(
        # Paths
        base_dir=base_dir,
        outputs_dir=outputs_dir,
        font_dir=font_dir,
        reuse_source_video=str(reuse_source) if reuse_source is not None else None,
        file_video_asli=str(reuse_source) if reuse_source is not None else os.path.join(base_dir, "video_asli.mp4"),
        file_font_thumbnail=os.path.abspath(
            os.path.join(base_dir, NAMA_FONT_THUMBNAIL)
        ),
        file_mediapipe_model=os.path.abspath(
            os.path.join(base_dir, MEDIAPIPE_MODEL_FILENAME)
        ),
        # YOLO configs
        face_detector=args.face_detector,
        yolo_size=args.yolo_size,
        url_yolo_model=f"https://huggingface.co/Bingsu/adetailer/resolve/main/face_yolov{args.yolo_size}.pt",
        file_yolo_model=os.path.abspath(
            os.path.join(base_dir, f"face_yolov{args.yolo_size}.pt")
        ),
        # API keys (from env)
        api_key_gemini=env.get("GOOGLE_API_KEY", ""),
        hf_token=env.get("HF_TOKEN", ""),
        pexels_api_key=env.get("PEXELS_API_KEY", ""),
        # Pengaturan utama
        source_platform="tiktok" if args.tiktok else args.source,
        url_youtube=url_list[0] if len(url_list) == 1 else url_list or None,
        url_list=url_list,
        yt_cookies=args.yt_cookies,
        cleanup_source=args.cleanup_source,
        jumlah_clip=args.clips,
        pilihan_rasio=args.ratio,
        layout=args.layout,
        facecam_roi=args.facecam_roi,
        top_ratio=args.top_ratio,
        auto_facecam_height=args.auto_facecam_height,
        game_crop=args.game_crop,
        download_source_height=args.source_height,
        render_output_height=args.render_height,
        # Konten & Hook
        max_kata_per_subtitle=args.words_per_sub,
        durasi_hook=args.hook_duration,
        hook_source=args.hook_source,
        hook_source_start=args.hook_source_start,
        # Hook V2 & Segment Trimming
        hook_v2=args.hook_v2,
        hook_v2_items=args.hook_v2_items,
        hook_v2_style=args.hook_v2_style,
        white_flash_duration=args.white_flash_duration,
        no_segment_trim=args.no_segment_trim,
        silence_trim=args.silence_trim,
        use_broll=not args.no_broll,
        use_hook_glitch=not args.no_hook,
        use_auto_bgm=not args.no_bgm,
        use_karaoke_effect=not args.no_karaoke,
        use_split_screen=args.split_screen,
        use_dynamic_split=args.dynamic_split,
        split_trigger=args.split_trigger,
        use_camera_switch=args.camera_switch,
        diarization_num_speakers=args.diarization_speakers,
        switch_hold_duration=args.switch_hold_duration,
        switch_blend_duration=args.switch_blend_duration,
        split_zoom=args.split_zoom,
        split_v_align=args.split_v_align,
        split_auto_zoom=args.split_auto_zoom,
        split_max_zoom=args.split_max_zoom,
        # Subtitle & Tipografi
        no_subs=args.no_subs,
        gaya_font_aktif=args.font_style,
        daftar_font=deepcopy(DAFTAR_FONT),
        use_advanced_text=args.advanced_text,
        use_advanced_text_on_hook=args.advanced_text_hook,
        # ASS position values
        ass_align_916=ASS_ALIGN_916,
        ass_margin_916=ASS_MARGIN_916,
        ass_font_916=ASS_FONT_916,
        scale_kata_khusus_916=SCALE_KATA_KHUSUS_916,
        ass_align_169=ASS_ALIGN_169,
        ass_margin_169=ASS_MARGIN_169,
        ass_font_169=ASS_FONT_169,
        scale_kata_khusus_169=SCALE_KATA_KHUSUS_169,
        warna_kata_khusus=WARNA_KATA_KHUSUS,
        # Asset URLs
        url_font_thumbnail=URL_FONT_THUMBNAIL,
        url_glitch_video=URL_GLITCH_VIDEO,
        url_mediapipe_model=URL_MEDIAPIPE_MODEL,
        # BGM
        bgm_base_volume=BGM_BASE_VOLUME,
        bgm_mode=args.bgm_mode,
        bgm_moods=BGM_MOODS.copy(),
        bgm_dir=BGM_DIR,
        # Whisper
        use_dlp_subs=args.use_dlp_subs,
        use_replay_heatmap=args.use_replay_heatmap,
        whisper_model=args.whisper_model,
        whisper_device=args.whisper_device,
        whisper_compute_type=args.whisper_compute_type,
        # AI
        ai_provider=args.ai_provider,
        ai_cli_explicit=args.ai_cli_explicit,
        ai_legacy_model_explicit=args.ai_legacy_model_explicit,
        vllm_chunk_transcript=args.vllm_chunk_transcript or args.vllm_shortlist,
        vllm_shortlist=args.vllm_shortlist,
        api_key_nvidia=env.get("NVIDIA_API_KEY", ""),
        nvidia_model=args.nvidia_model,
        gemini_model=args.gemini_model,
        gemini_fallback_model=args.gemini_fallback_model,
        load_gemini_json=args.load_gemini_json,
        # Tracking Tuning
        track_step=args.track_step,
        track_deadzone=args.track_deadzone,
        track_smooth=args.track_smooth,
        track_jitter=args.track_jitter,
        track_snap=args.track_snap,
        track_conf=args.track_conf,
        track_smooth_window=args.track_smooth_window,
        scene_cut_threshold=args.scene_cut_threshold,
        track_iou_threshold=args.track_iou_threshold,
        video_quality_cq=args.video_cq,
        video_quality_crf=args.video_crf,
        video_bitrate=args.video_bitrate,
        video_sharpen=args.video_sharpen,
        video_preset=args.video_preset,
        video_scale_algo=args.video_scale_algo,
        box_face_detection=args.box_face_detection,
        dev_mode=args.dev_mode,
        dev_mode_with_output=args.dev_mode_with_output,
        dev_mode_with_output_merge=args.dev_mode_with_output_merge,
        track_lines=args.track_lines,
        static_crop=args.static_crop,
        # Voice-Over Commentary
        voiceover=args.voiceover,
        voiceover_voice=args.voiceover_voice,
        voiceover_lang=args.voiceover_lang,
        voiceover_style=args.voiceover_style,
        voiceover_length=args.voiceover_length,
        voiceover_volume=args.voiceover_volume,
        original_volume=args.original_volume,
        edge_glow=args.edge_glow,
        edge_glow_mode=args.edge_glow_mode,
        # Watermark
        watermark_enabled=args.watermark,
        watermark_text=args.text,
        watermark_image=args.image,
        watermark_opacity=args.opacity,
        watermark_position=args.position,
        watermark_padding=args.padding,
        watermark_font_size=args.watermark_font_size,
        watermark_scale=args.watermark_scale,
    )

    # Resolve unified AI settings before provider-specific parsing so env/profile
    # provider selection also decides which legacy settings are needed.
    for name in explicit:
        value = options.get(f"ai_{name}")
        if value is not None:
            setattr(cfg, f"ai_{name}", value)
    for legacy_name in ("local_max_tokens", "litellm_max_tokens"):
        value = getattr(args, legacy_name, None)
        if value is not None:
            setattr(cfg, legacy_name, value)
    from clipping.providers.ai_config import attach_ai_settings
    attach_ai_settings(
        cfg, environ=env,
        warn=lambda message: print(f"[AI config] {message}", flush=True),
    )
    # Keep the transport model and the unified capability model identical for
    # every provider (including profile/environment selections and conflicts).
    if cfg.ai_settings.model:
        model_attr = {
            "vllm": "vllm_model", "litellm": "litellm_model",
            "gemini": "gemini_model", "nvidia": "nvidia_model",
        }.get(cfg.ai_provider)
        if model_attr:
            setattr(cfg, model_attr, cfg.ai_settings.model)
            setattr(args, model_attr, cfg.ai_settings.model)

    # Cache-only reruns need neither a live endpoint nor its former settings.
    if cfg.ai_provider == "vllm" and (not cfg.load_gemini_json or cfg.voiceover):
        from clipping.providers.config import vllm_config_values
        vars(cfg).update(vllm_config_values(vars(args), environ=env))
    if cfg.ai_provider == "litellm" and (not cfg.load_gemini_json or cfg.voiceover):
        from clipping.providers.config import litellm_config_values
        vars(cfg).update(litellm_config_values(vars(args), environ=env))
        if environ is not None:
            cfg.litellm_api_key = env.get("LITELLM_API_KEY", "")

    # Provider parsing may be the first place a default model is known.
    model_attr = {
        "vllm": "vllm_model", "litellm": "litellm_model",
        "gemini": "gemini_model", "nvidia": "nvidia_model",
    }.get(cfg.ai_provider)
    resolved_model = getattr(cfg, model_attr, None) if model_attr else None
    if cfg.ai_settings.model is None and resolved_model:
        cfg.ai_model = resolved_model
        cfg.ai_settings = replace(cfg.ai_settings, model=resolved_model)
    return cfg
