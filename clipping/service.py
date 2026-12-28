"""Synchronous Python entry point. Media dependencies are loaded by the runner."""

from __future__ import annotations

import math
import os
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Callable

from .contracts import (
    __version__,
    Clip, ClipError, ClipFailure, ClipProgress, ClipRequest, ClipResult, ExecutionContext,
)


_active_job = Lock()


class _CallbackError(Exception):
    pass


def _runtime_options(request: ClipRequest, context: ExecutionContext) -> dict:
    """The subset of options shared by CLI, Studio and programmatic callers."""
    return {
        "source": request.source_platform,
        "clips": request.max_clips,
        "ratio": request.aspect_ratio,
        "layout": request.layout,
        "facecam_roi": request.facecam_roi,
        "top_ratio": request.top_ratio,
        "auto_facecam_height": request.auto_facecam_height,
        "game_crop": request.game_crop,
        "no_subs": not request.subtitles,
        "no_hook": not request.use_hook_glitch,
        "no_bgm": not request.use_auto_bgm,
        "no_broll": not request.use_broll,
        "no_karaoke": not request.use_karaoke_effect,
        "use_dlp_subs": request.use_dlp_subs,
        "use_replay_heatmap": request.use_replay_heatmap,
        "video_scale_algo": request.video_scale_algo,
        "whisper_model": context.whisper_model,
        "whisper_device": context.whisper_device,
        "whisper_compute_type": context.whisper_compute_type,
        "ai_provider": context.ai_provider,
        "load_gemini_json": context.use_cached_analysis,
    }


_SHARED_CFG_FIELDS = {
    "layout": "layout", "facecam_roi": "facecam_roi", "top_ratio": "top_ratio", "game_crop": "game_crop",
    "auto_facecam_height": "auto_facecam_height",
    "clips": "jumlah_clip", "ratio": "pilihan_rasio", "no_subs": "no_subs",
    "no_hook": "no_hook", "no_bgm": "no_bgm", "no_broll": "no_broll",
    "no_karaoke": "no_karaoke", "use_dlp_subs": "use_dlp_subs",
    "use_replay_heatmap": "use_replay_heatmap",
    "video_scale_algo": "video_scale_algo", "whisper_model": "whisper_model",
    "whisper_device": "whisper_device", "whisper_compute_type": "whisper_compute_type",
    "ai_provider": "ai_provider", "load_gemini_json": "load_gemini_json",
}


def _configure_override(request: ClipRequest, context: ExecutionContext, options: dict):
    """Use a channel's already-built config, applying only the shared subset.

    Channel adapters own paths, credentials and their own extra flags. Keeping
    them on a trusted context preserves those options without widening the
    serializable request.
    """
    from copy import copy

    cfg = copy(context.config_override)
    for option, name in _SHARED_CFG_FIELDS.items():
        setattr(cfg, name, options[option])

    outputs = Path(getattr(cfg, "outputs_dir", context.outputs_dir)).resolve()
    base = Path(getattr(cfg, "base_dir", outputs.parent)).resolve()
    if not hasattr(cfg, "base_dir"):
        cfg.base_dir = str(base)
    scratch_value = getattr(cfg, "scratch_dir", None)
    directories = [base, outputs, base / "custom_fonts"]
    if scratch_value:
        directories.append(Path(scratch_value).resolve())
    for directory in directories:
        if directory.resolve() != directory:
            raise ClipError("INVALID_CONTEXT", "configure", "Folder job tidak valid.")
    outputs.mkdir(parents=True, exist_ok=True)
    if scratch_value:
        Path(scratch_value).mkdir(parents=True, exist_ok=True)

    prepared = context.prepared_source
    if prepared is not None:
        source = Path(prepared).resolve()
        if not source.is_file() or not source.stat().st_size:
            raise ClipError("INVALID_SOURCE", "download", "Sumber siap pakai tidak ditemukan.")
        cfg.file_video_asli = str(source)
        cfg.reuse_source_video = str(source)
        if context.source_url is not None:
            cfg.url_youtube = context.source_url
    if context.yt_cookies is not None:
        cfg.yt_cookies = context.yt_cookies
    if getattr(cfg, "load_gemini_json", False) and not (outputs / "gemini_response.json").is_file():
        raise ClipError("CACHE_MISSING", "analyze", "Cache analisis tidak ditemukan.")
    return cfg


def _outputs_root(context: ExecutionContext) -> Path:
    """Result artifacts live where the channel adapter configured them."""
    override = getattr(context, "config_override", None)
    if override is not None:
        return Path(getattr(override, "outputs_dir", context.outputs_dir)).resolve()
    return context.outputs_dir


def _configure(request: ClipRequest, context: ExecutionContext):
    from .config import build_runtime_config

    options = _runtime_options(request, context)
    if getattr(context, "config_override", None) is not None:
        return _configure_override(request, context, options)

    base = context.job_dir
    # Refuse aliases to other job directories, including pre-existing symlinks.
    for directory in (base, context.outputs_dir, base / "custom_fonts", base / "tmp",
                      base / "tmp" / "transitions_cache"):
        if directory.resolve() != directory:
            raise ClipError("INVALID_CONTEXT", "configure", "Folder job tidak valid.")

    source = None
    if request.source_platform == "local":
        source = Path(request.source).resolve()
        if (not source.is_file() or not source.stat().st_size or source.suffix.lower() != ".mp4"
                or source.is_relative_to(base)):
            raise ClipError("INVALID_SOURCE", "download", "Gunakan MP4 yang tidak kosong di luar folder job.")
    if context.use_cached_analysis and not (context.outputs_dir / "gemini_response.json").is_file():
        raise ClipError("CACHE_MISSING", "analyze", "Cache analisis tidak ditemukan.")

    cfg = build_runtime_config(
        base_dir=str(base),
        url_list=[] if source else [request.source],
        reuse_source=source,
        environ=dict(os.environ if context.environ is None else context.environ),
        options=options,
    )
    cfg.max_render_clips = request.max_clips
    cfg.bgm_dir = str(Path(__file__).resolve().parents[1] / "assets" / "bgm")
    cfg.scratch_dir = str(base / "tmp")
    Path(cfg.scratch_dir).mkdir(exist_ok=True)
    return cfg


def _artifact(root: Path, value, suffixes: tuple[str, ...]) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        path = (root / value).resolve()
        if (path.is_relative_to(root) and path.suffix.lower() in suffixes
                and path.is_file() and path.stat().st_size > 0):
            return str(path)
    except (OSError, ValueError, RuntimeError):
        pass
    return None


def _seconds(value) -> float | None:
    try:
        seconds = float(value)
        if not isinstance(value, bool) and math.isfinite(seconds) and seconds >= 0:
            return seconds
    except (ValueError, TypeError, OverflowError):
        pass
    return None


def _result(context, rows, started, *, cancelled=False, interrupted=False) -> ClipResult:
    root = _outputs_root(context)
    clips, failures, warnings = [], [], []
    for row in rows:
        rank = row["rank"]
        video = _artifact(root, row.get("video_path"), (".mp4",))
        if row.get("status") != "success" or row.get("video_exists") is not True or not video:
            failures.append(ClipFailure(rank, "RENDER_FAILED", "Render gagal atau MP4 tidak tersedia."))
            continue

        artifacts = {"video": video}
        for key, suffixes in (("thumbnail", (".jpg", ".jpeg", ".png", ".webp")),
                              ("subtitle", (".srt", ".ass", ".vtt"))):
            name = row.get(f"{key}_path")
            path = _artifact(root, name, suffixes)
            if path:
                artifacts[key] = path
            elif name:
                warnings.append(f"Klip {rank} tidak memiliki berkas {key} yang valid.")
        title = (row.get("youtube_title_final") or row.get("title_indonesia")
                 or row.get("title_inggris") or row.get("title") or f"Highlight {rank}")
        clips.append(Clip(
            rank=rank, title=title, artifacts=artifacts,
            start_time=_seconds(row.get("start_time")), end_time=_seconds(row.get("end_time")),
            # Legacy 'duration' describes the source interval.
            duration_seconds=_seconds(row.get("duration_seconds")),
        ))

    manifest = root / "render_manifest.json"
    status = "partial" if failures or interrupted else "completed"
    if cancelled:
        status = "cancelled"
    elif not clips:
        status = "failed"
    return ClipResult(
        job_id=context.job_id, core_version=__version__, status=status,
        clips=clips, failures=failures, warnings=warnings,
        manifest_path=str(manifest) if rows and manifest.is_file() else None,
        metrics={"elapsed_seconds": round(monotonic() - started, 3),
                 "rendered": len(clips), "failed": len(failures)},
    )


def _failure(exc, stage, context, partial_result) -> ClipError:
    from .providers.base import ContextOverflowError, ProviderConfigError, ProviderError

    if isinstance(exc, _CallbackError):
        code, message = "CALLBACK_FAILED", "Callback job gagal."
    elif isinstance(exc, ProviderConfigError):
        code, message = "PROVIDER_CONFIG", "Periksa konfigurasi dan akses provider."
    elif isinstance(exc, ContextOverflowError) and exc.code == "output_truncated":
        code = "PROVIDER_FAILED"
        message = ("Jawaban AI terpotong pada batas token. Naikkan --ai-max-output-tokens "
                   "atau --ai-shortlist-max-tokens saat seleksi. Periksa ai_run_meta.json.")
    elif isinstance(exc, ContextOverflowError):
        code = "PROVIDER_FAILED"
        message = ("Permintaan AI terlalu besar. Coba --ai-chunk-mode auto "
                   "dan periksa batas permintaan di ai_run_meta.json.")
    elif isinstance(exc, ProviderError):
        code, message = "PROVIDER_FAILED", "Provider gagal menyelesaikan analisis."
    elif stage in ("analyze", "metadata") and context.use_cached_analysis:
        code, message = "INVALID_CACHE", "Cache analisis tidak dapat digunakan."
    elif isinstance(exc, ImportError):
        code, message = "MISSING_DEPENDENCY", "Dependensi pemrosesan belum tersedia."
    else:
        code, message = {
            "configure": ("CONFIG_FAILED", "Konfigurasi job gagal disiapkan."),
            "download": ("SOURCE_FAILED", "Video sumber tidak dapat dibaca."),
            "transcribe": ("TRANSCRIPTION_FAILED", "Transkripsi gagal."),
            "analyze": ("PROVIDER_FAILED", "Analisis video gagal."),
            "metadata": ("INVALID_METADATA", "Metadata klip tidak valid."),
            "prepare": ("PREPARATION_FAILED", "Persiapan media gagal."),
            "render": ("RENDER_FAILED", "Render klip gagal."),
            "finalize": ("FINALIZE_FAILED", "Hasil tidak dapat disimpan."),
        }[stage]
    retryable = isinstance(exc, TimeoutError) or (isinstance(exc, ProviderError) and exc.retryable)
    return ClipError(code, stage, message, retryable=retryable, partial_result=partial_result)


class ClippingEngine:
    """One active job per process. Cancellation is cooperative between stages."""

    def run(self, request: ClipRequest, *, context: ExecutionContext,
            on_progress: Callable[[ClipProgress], None] | None = None,
            is_cancelled: Callable[[], bool] | None = None,
            on_clip: Callable[[dict], None] | None = None,
            on_event: Callable[..., None] | None = None,
            on_exception: Callable[[BaseException, str], None] | None = None) -> ClipResult:
        from .runner import PipelineCancelled, run_pipeline

        if not isinstance(request, ClipRequest) or not isinstance(context, ExecutionContext):
            raise ClipError("INVALID_REQUEST", "configure", "Gunakan ClipRequest dan ExecutionContext.")
        if not _active_job.acquire(blocking=False):
            raise ClipError("ENGINE_BUSY", "configure", "Proses sedang menjalankan job lain.", retryable=True)
        started = monotonic()
        stage = "configure"
        saved = []

        def progress(event):
            nonlocal stage
            stage = event.stage
            try:
                if on_progress:
                    on_progress(event)
            except Exception:
                raise _CallbackError from None

        def clip(row):
            saved.append(row)
            if on_clip is None:
                return
            try:
                on_clip(row)
            except Exception:
                raise _CallbackError from None

        def event(name, **fields):
            if on_event is None:
                return
            try:
                on_event(name, **fields)
            except Exception:
                raise _CallbackError from None

        def cancelled():
            try:
                return is_cancelled is not None and is_cancelled()
            except Exception:
                raise _CallbackError from None

        try:
            if cancelled():
                return _result(context, [], started, cancelled=True)
            cfg = _configure(request, context)
            rows = run_pipeline(
                cfg, whisper_model_instance=context.whisper_model_instance,
                on_progress=progress, is_cancelled=cancelled, on_clip=clip,
                on_event=event, probe_provider=context.probe_provider,
                validate_config=context.validate_config,
            )
            if not rows:
                raise ClipError("NO_HIGHLIGHTS", "analyze", "Tidak ada kandidat klip yang layak.")
            result = _result(context, rows, started)
            if not result.clips:
                raise ClipError("RENDER_FAILED", "render", "Semua render gagal.", partial_result=result)
            if result.status == "completed":
                progress(ClipProgress("finalize", "Pemrosesan selesai", 100))
            return result
        except PipelineCancelled:
            return _result(context, saved, started, cancelled=True)
        except ClipError:
            raise
        except Exception as exc:
            if on_exception is not None:
                try:
                    on_exception(exc, stage)
                except Exception:
                    # Diagnostics must never mask or replace the job error.
                    pass
            partial = _result(context, saved, started, interrupted=True) if saved else None
            raise _failure(exc, stage, context, partial) from None
        finally:
            _active_job.release()
