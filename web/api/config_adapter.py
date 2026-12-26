"""
web.api.config_adapter — Bridge between API JSON payload and the CLI config.

Converts a ``JobCreateRequest`` (or raw dict) into the same
``SimpleNamespace`` object that ``clipping.config.build_config()`` produces,
and maps it to the shared ``ClipRequest``/``ExecutionContext`` used by the
CLI. Channel-only settings stay on the trusted context.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
from types import SimpleNamespace

from clipping.contracts import DEFAULT_TOP_RATIO

from .youtube_cookies import operator_file

# Import defaults from existing config module
from clipping.config import (
    ASS_ALIGN_169,
    ASS_ALIGN_916,
    ASS_FONT_169,
    ASS_FONT_916,
    ASS_MARGIN_169,
    ASS_MARGIN_916,
    BGM_BASE_VOLUME,
    BGM_MODE,
    BGM_MOODS,
    BGM_DIR,
    DAFTAR_FONT,
    GEMINI_FALLBACK_MODEL,
    MEDIAPIPE_MODEL_FILENAME,
    NAMA_FONT_THUMBNAIL,
    RENDER_OUTPUT_HEIGHT,
    SCALE_KATA_KHUSUS_169,
    SCALE_KATA_KHUSUS_916,
    URL_FONT_THUMBNAIL,
    URL_GLITCH_VIDEO,
    URL_MEDIAPIPE_MODEL,
    VIDEO_PRESET,
    VIDEO_QUALITY_CQ,
    VIDEO_QUALITY_CRF,
    VIDEO_SCALE_ALGO,
    WARNA_KATA_KHUSUS,
    load_cli_environment,
)

load_cli_environment()
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_upload_path(filename: str) -> str:
    """Resolve an uploaded basename without permitting paths or symlink escapes."""
    if not filename or filename in {".", ".."} or any(ch in filename for ch in '/\\:\x00'):
        raise ValueError("Invalid upload filename")
    upload_dir = (PROJECT_ROOT / "uploads").resolve()
    candidate = (upload_dir / filename).resolve()
    if candidate.parent != upload_dir:
        raise ValueError("Upload path is outside the upload directory")
    return str(candidate)


def build_config_from_payload(
    payload: dict,
    job_id: str,
    *,
    env_overrides: dict | None = None,
) -> SimpleNamespace:
    """
    Convert an API request payload into a ``SimpleNamespace`` config
    compatible with the existing clipping pipeline.

    Parameters
    ----------
    payload : dict
        The worker payload, including any credentials for this execution only.
    job_id : str
        Unique job identifier — used for per-job output directory.
    env_overrides : dict, optional
        Runtime overrides for API keys (e.g. from stored settings).

    Returns
    -------
    SimpleNamespace
        Fully populated config ready for ``run_pipeline(cfg)``.
    """
    env = env_overrides or {}

    # Resolve absolute path to the project root (2 levels up from web/api)
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", job_id):
        raise ValueError("Invalid job ID")
    base_dir = str(PROJECT_ROOT)
    outputs_dir = os.path.abspath(os.path.join(base_dir, "outputs", job_id))
    if Path(outputs_dir).resolve().parent != (PROJECT_ROOT / "outputs").resolve():
        raise ValueError("Job output path is outside the outputs directory")
    os.makedirs(outputs_dir, exist_ok=True)
    scratch_dir = os.path.join(outputs_dir, ".work")
    os.makedirs(scratch_dir, exist_ok=True)
    font_dir = os.path.abspath(os.path.join(base_dir, "custom_fonts"))
    os.makedirs(font_dir, exist_ok=True)

    # Resolve source platform
    source_platform = payload.get("source", "youtube")

    # Resolve face detector model
    face_detector = payload.get("face_detector", "mediapipe")
    yolo_size = payload.get("yolo_size", "8m")

    # Resolve AI provider
    ai_provider = payload.get("ai_provider", "gemini")
    ai_fields = (
        "provider", "model", "chunk_mode", "strategy", "context_window",
        "request_budget", "max_output_tokens", "shortlist_max_tokens", "chunk_overlap",
        "tpm", "rpm", "tpd", "rpd", "concurrency", "request_timeout", "job_timeout",
        "resume", "profile", "shortlist_candidates", "safety_margin", "request_byte_limit",
    )
    def _present(value):
        return value is not None and value is not False and value != ""

    explicit_ai = {
        name for name in ai_fields
        if name != "provider" and _present(payload.get(f"ai_{name}"))
    }
    if payload.get("ai_provider") is not None:
        explicit_ai.add("provider")
    legacy_models = set()
    if payload.get("vllm_model") is not None:
        legacy_models.add("vllm")
    if payload.get("litellm_model") is not None:
        legacy_models.add("litellm")
    if (payload.get("gemini_model") is not None
            and payload.get("gemini_model") != "gemini-3-flash-preview"):
        legacy_models.add("gemini")
    if (payload.get("nvidia_model") is not None
            and payload.get("nvidia_model") != "deepseek-ai/deepseek-v4-pro"):
        legacy_models.add("nvidia")
    cache_only = payload.get("load_gemini_json", False) and not payload.get("voiceover", False)

    # Resolve render height
    render_height = payload.get("render_height", str(RENDER_OUTPUT_HEIGHT))

    # Resolve source height
    source_height = payload.get("source_height", "max")
    if source_height != "max":
        try:
            source_height = int(source_height)
        except (ValueError, TypeError):
            source_height = "max"

    # Determine video input path
    upload_filename = payload.get("upload_filename")
    if upload_filename:
        file_video_asli = resolve_upload_path(upload_filename)
    else:
        file_video_asli = os.path.abspath(
            os.path.join(outputs_dir, "video_asli.mp4")
        )

    cookie_path = operator_file(PROJECT_ROOT)
    cfg = SimpleNamespace(
        # Paths
        base_dir=base_dir,
        outputs_dir=outputs_dir,
        scratch_dir=scratch_dir,
        font_dir=font_dir,
        file_video_asli=file_video_asli,
        file_font_thumbnail=os.path.abspath(
            os.path.join(base_dir, NAMA_FONT_THUMBNAIL)
        ),
        file_mediapipe_model=os.path.abspath(
            os.path.join(base_dir, MEDIAPIPE_MODEL_FILENAME)
        ),
        # YOLO configs
        face_detector=face_detector,
        yolo_size=yolo_size,
        url_yolo_model=f"https://huggingface.co/Bingsu/adetailer/resolve/main/face_yolov{yolo_size}.pt",
        file_yolo_model=os.path.abspath(
            os.path.join(base_dir, f"face_yolov{yolo_size}.pt")
        ),
        # API keys — prefer env_overrides, then os.environ
        api_key_gemini=env.get("GOOGLE_API_KEY", os.environ.get("GOOGLE_API_KEY", "")),
        hf_token=env.get("HF_TOKEN", os.environ.get("HF_TOKEN", "")),
        pexels_api_key=env.get("PEXELS_API_KEY", os.environ.get("PEXELS_API_KEY", "")),
        # Pengaturan utama
        source_platform=source_platform,
        yt_cookies=str(cookie_path) if cookie_path else None,
        url_youtube=payload.get("url"),
        jumlah_clip=payload.get("clips", 7),
        pilihan_rasio=payload.get("ratio", "9:16"),
        layout=payload.get("layout", "standard"),
        facecam_roi=payload.get("facecam_roi", "auto"),
        top_ratio=payload.get("top_ratio", DEFAULT_TOP_RATIO),
        auto_facecam_height=payload.get("auto_facecam_height", False),
        game_crop=payload.get("game_crop", "1:1"),
        download_source_height=source_height,
        render_output_height=render_height,
        # Konten & Hook
        max_kata_per_subtitle=payload.get("words_per_sub", 5),
        durasi_hook=payload.get("hook_duration", 3),
        hook_source=None,
        hook_source_start=0.0,
        # Hook V2 & Segment Trimming
        hook_v2=payload.get("hook_v2", False),
        hook_v2_items=payload.get("hook_v2_items", 3),
        hook_v2_style=payload.get("hook_v2_style", "controversial_fast_glitch"),
        white_flash_duration=payload.get("white_flash_duration", 0.12),
        no_segment_trim=payload.get("no_segment_trim", False),
        silence_trim=payload.get("silence_trim", False),
        use_broll=payload.get("use_broll", True),
        use_hook_glitch=payload.get("use_hook_glitch", True),
        use_auto_bgm=payload.get("use_auto_bgm", True),
        use_karaoke_effect=payload.get("use_karaoke_effect", True),
        use_split_screen=payload.get("use_split_screen", False),
        use_dynamic_split=payload.get("use_dynamic_split", False),
        split_trigger=payload.get("split_trigger", "diarization"),
        use_camera_switch=payload.get("use_camera_switch", False),
        diarization_num_speakers=payload.get("diarization_speakers", "auto"),
        switch_hold_duration=payload.get("switch_hold_duration", 2.0),
        switch_blend_duration=payload.get("switch_blend_duration", 0.0),
        split_zoom=payload.get("split_zoom", 1.0),
        split_v_align=payload.get("split_v_align", 0.5),
        split_auto_zoom=payload.get("split_auto_zoom", False),
        split_max_zoom=payload.get("split_max_zoom", 2.5),
        # Subtitle & Tipografi
        no_subs=payload.get("no_subs", False),
        gaya_font_aktif=payload.get("font_style", "HORMOZI"),
        daftar_font=DAFTAR_FONT,
        use_advanced_text=payload.get("advanced_text", False),
        use_advanced_text_on_hook=payload.get("advanced_text_hook", False),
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
        bgm_mode=BGM_MODE,
        bgm_moods=BGM_MOODS,
        bgm_dir=BGM_DIR,
        # Whisper
        use_dlp_subs=payload.get("use_dlp_subs", False),
        use_replay_heatmap=payload.get("use_replay_heatmap", True),
        whisper_model=payload.get("whisper_model", "large-v3"),
        whisper_device=payload.get("whisper_device", "cuda"),
        whisper_compute_type=payload.get("whisper_compute_type", "float16"),
        # AI
        ai_provider=ai_provider,
        ai_cli_explicit=explicit_ai,
        ai_legacy_model_explicit=legacy_models,
        **{
            f"ai_{name}": payload.get(f"ai_{name}")
            for name in ai_fields
            if name != "provider" and payload.get(f"ai_{name}") is not None
        },
        api_key_nvidia=env.get("NVIDIA_API_KEY", os.environ.get("NVIDIA_API_KEY", "")),
        nvidia_model=payload.get("nvidia_model", "deepseek-ai/deepseek-v4-pro"),
        gemini_model=payload.get("gemini_model", "gemini-3-flash-preview"),
        litellm_model=payload.get("litellm_model"),
        vllm_model=payload.get("vllm_model"),
        gemini_fallback_model=payload.get("gemini_fallback_model", GEMINI_FALLBACK_MODEL),
        load_gemini_json=payload.get("load_gemini_json", False),
        # Tracking Tuning (use defaults for web GUI)
        track_step=None,
        track_deadzone=None,
        track_smooth=None,
        track_jitter=None,
        track_snap=None,
        track_conf=0.55,
        track_smooth_window=12,
        scene_cut_threshold=18,
        track_iou_threshold=0.2,
        video_quality_cq=payload.get("video_cq", VIDEO_QUALITY_CQ),
        video_quality_crf=payload.get("video_crf", VIDEO_QUALITY_CRF),
        video_bitrate=payload.get("video_bitrate", "auto"),
        video_sharpen=payload.get("video_sharpen", False),
        video_preset=payload.get("video_preset", VIDEO_PRESET),
        video_scale_algo=payload.get("video_scale_algo", VIDEO_SCALE_ALGO),
        box_face_detection=False,
        dev_mode=False,
        dev_mode_with_output=False,
        dev_mode_with_output_merge=False,
        track_lines=False,
        static_crop=payload.get("static_crop", False),
        # Story Clip Mode (not supported via web yet)
        story_mode=False,
        story_recipe_path=None,
        sources_json_path=None,
        story_output_dir=None,
        skip_download=False,
    )
    if payload.get("local_max_tokens") is not None:
        cfg.local_max_tokens = payload["local_max_tokens"]
    if payload.get("litellm_max_tokens") is not None:
        cfg.litellm_max_tokens = payload["litellm_max_tokens"]

    # Resolve unified AI settings once for both the shared runner and Studio.
    from clipping.providers.ai_config import attach_ai_settings
    from dataclasses import replace
    attach_ai_settings(
        cfg, environ={**os.environ, **env},
        warn=lambda message: print(f"[AI config] {message}", flush=True),
    )
    model_attr = {
        "vllm": "vllm_model", "litellm": "litellm_model",
        "gemini": "gemini_model", "nvidia": "nvidia_model",
    }.get(cfg.ai_provider)
    if model_attr and cfg.ai_settings.model:
        setattr(cfg, model_attr, cfg.ai_settings.model)

    operator_env = dict(os.environ)
    operator_env.update(env)
    if cfg.ai_provider == "vllm" and not cache_only:
        from clipping.providers.config import vllm_config_values

        # Endpoint and key are operator-controlled, never supplied by a job.
        local_values = {}
        if payload.get("vllm_model") is not None:
            local_values["vllm_model"] = payload["vllm_model"]
        if payload.get("local_max_tokens") is not None:
            local_values["local_max_tokens"] = payload["local_max_tokens"]
        if cfg.ai_settings.model:
            local_values["vllm_model"] = cfg.ai_settings.model
        vars(cfg).update(vllm_config_values(local_values, environ=operator_env))
    elif cfg.ai_provider == "litellm" and not cache_only:
        from clipping.providers.config import litellm_config_values

        litellm_config = {}
        if payload.get("litellm_max_tokens") is not None:
            litellm_config["litellm_max_tokens"] = payload["litellm_max_tokens"]
        if cfg.ai_settings.model:
            litellm_config["litellm_model"] = cfg.ai_settings.model
        elif payload.get("litellm_model"):
            litellm_config["litellm_model"] = payload["litellm_model"]
        litellm_values = litellm_config_values(litellm_config, environ=operator_env)
        # Studio runs jobs in threads. Keep the key on this invocation only.
        if payload.get("litellm_api_key"):
            litellm_values["litellm_api_key"] = payload["litellm_api_key"]
        vars(cfg).update(litellm_values)

    resolved_model = getattr(cfg, model_attr, None) if model_attr else None
    if cfg.ai_settings.model is None and resolved_model:
        cfg.ai_model = resolved_model
        cfg.ai_settings = replace(cfg.ai_settings, model=resolved_model)
    elif model_attr and cfg.ai_settings.model:
        setattr(cfg, model_attr, cfg.ai_settings.model)
    return cfg


def build_job_inputs(payload: dict, job_id: str, *, cfg=None, env_overrides=None,
                     settings_env=None, cookies=None, source_url=None):
    """Translate a Studio payload into the shared request and trusted context.

    The config produced by :func:`build_config_from_payload` is attached to the
    context as an override so channel-only options, paths and credentials keep
    their existing Studio behaviour while the runner is shared with the CLI.
    """
    from clipping import ClipRequest, ExecutionContext

    if cfg is None:
        cfg = build_config_from_payload(payload, job_id, env_overrides=env_overrides)

    upload = payload.get("upload_filename")
    has_local_source = bool(getattr(cfg, "file_video_asli", None)
                            and os.path.isfile(cfg.file_video_asli))
    prepared = cfg.file_video_asli if (upload or (not payload.get("url") and has_local_source)) else None

    display_url = source_url or payload.get("url")
    platform = getattr(cfg, "source_platform", "youtube")
    if platform not in ("youtube", "instagram", "tiktok", "gdrive", "local"):
        platform = "youtube"
    # A placeholder keeps ClipRequest validation strict without pretending a
    # local upload is a remote source. The override keeps the real cfg intact.
    request_source = display_url or "https://local.invalid/uploaded-source"
    request_platform = platform if display_url else "youtube"
    use_dlp_subs = bool(getattr(cfg, "use_dlp_subs", False)) and request_platform == "youtube"

    request = ClipRequest(
        source=request_source,
        source_platform=request_platform,
        max_clips=int(getattr(cfg, "jumlah_clip", 7)),
        aspect_ratio=getattr(cfg, "pilihan_rasio", "9:16"),
        layout=getattr(cfg, "layout", "standard"),
        facecam_roi=getattr(cfg, "facecam_roi", "auto"),
        top_ratio=getattr(cfg, "top_ratio", DEFAULT_TOP_RATIO),
        auto_facecam_height=getattr(cfg, "auto_facecam_height", False),
        game_crop=getattr(cfg, "game_crop", "1:1"),
        subtitles=not bool(getattr(cfg, "no_subs", False)),
        use_dlp_subs=use_dlp_subs,
        use_replay_heatmap=getattr(cfg, "use_replay_heatmap", True),
        use_hook_glitch=bool(getattr(cfg, "use_hook_glitch", True)),
        use_auto_bgm=bool(getattr(cfg, "use_auto_bgm", True)),
        use_broll=bool(getattr(cfg, "use_broll", True)),
        use_karaoke_effect=bool(getattr(cfg, "use_karaoke_effect", True)),
        video_scale_algo=getattr(cfg, "video_scale_algo", "lanczos"),
    )

    environ = dict(os.environ)
    environ.update(settings_env or {})
    context = ExecutionContext(
        job_id=job_id,
        work_dir=PROJECT_ROOT,
        ai_provider=getattr(cfg, "ai_provider", "gemini"),
        environ=environ,
        use_cached_analysis=bool(getattr(cfg, "load_gemini_json", False)),
        whisper_device=getattr(cfg, "whisper_device", "cuda"),
        whisper_model=getattr(cfg, "whisper_model", "large-v3"),
        whisper_compute_type=getattr(cfg, "whisper_compute_type", "float16"),
        config_override=cfg,
        prepared_source=prepared,
        source_url=display_url,
        yt_cookies=cookies,
        probe_provider=False,
        validate_config=False,  # The worker already ran the shared preflight.
    )
    cfg.yt_cookies = cookies
    return request, context
