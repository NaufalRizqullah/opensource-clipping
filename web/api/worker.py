"""
web.api.worker — Background task adapter for the shared clipping service.

Wraps ``clipping.ClippingEngine`` in an asyncio task, translating progress and
diagnostics into Studio queue state, SSE updates and per-job logs.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

from scripts.studio_logging import job_context, log_event

from .config_adapter import build_config_from_payload
from .models import ClipDetail, JobStatus
from . import store
from . import youtube_cookies

# The shared renderer uses process-wide FFmpeg scratch names and settings.
# Keep API jobs serial until the renderer itself supports concurrent execution.
MAX_CONCURRENT_JOBS = 1
if os.environ.get("MAX_CONCURRENT_JOBS", "1") != "1":
    logging.getLogger(__name__).warning(
        "API jobs run one at a time because the renderer shares temporary files."
    )
_semaphore = asyncio.Semaphore(MAX_CONCURRENT_JOBS)
_executor = ThreadPoolExecutor(max_workers=MAX_CONCURRENT_JOBS)
_tasks: dict[str, asyncio.Task] = {}
_running_jobs: set[str] = set()

# Store settings overrides (API keys etc.) in memory
_settings_env: dict[str, str] = {}


def set_settings_env(env: dict[str, str]) -> None:
    """Update runtime settings environment."""
    global _settings_env
    _settings_env.update(env)


def get_settings_env() -> dict[str, str]:
    """Get current settings environment."""
    return dict(_settings_env)


class JobCancelled(Exception):
    """Internal signal raised at safe pipeline boundaries."""


class _JobTrace:
    """Record pipeline boundaries without logging source content or settings."""

    def __init__(self, job_id: str):
        self.job_id = job_id
        self.started = time.monotonic()
        self.stage = None
        self.stage_started = self.started
        self.active = False

    def begin(self, stage: str) -> None:
        self.finish()
        self.stage = stage
        self.stage_started = time.monotonic()
        self.active = True
        log_event("stage_started", component="worker", job_id=self.job_id, stage=stage)

    def finish(self, status: str = "completed", error: Exception | None = None) -> None:
        if self.active:
            log_event(
                "stage_" + status, component="worker", job_id=self.job_id, stage=self.stage,
                elapsed_ms=round((time.monotonic() - self.stage_started) * 1000, 2),
                level="ERROR" if status == "failed" else "WARNING" if status == "fallback" else "INFO",
                error=error,
            )
            self.active = False

    def terminal(self, status: str, error: Exception | None = None, count: int | None = None) -> None:
        log_event(
            "job_" + status, component="worker", job_id=self.job_id, stage=self.stage,
            level="ERROR" if status == "failed" else "INFO", error=error, count=count,
            elapsed_ms=round((time.monotonic() - self.started) * 1000, 2),
        )


def _check_cancelled(job_id: str) -> None:
    if store.is_cancel_requested(job_id):
        raise JobCancelled()


def _validate_analysis_config(cfg) -> None:
    """Validate only the provider that will actually be called."""
    from clipping.providers.validation import validate_analysis_config

    validate_analysis_config(cfg, probe=False)


def is_job_active(job_id: str) -> bool:
    """Include the small interval between terminal state and thread completion."""
    task = _tasks.get(job_id)
    return job_id in _running_jobs or (task is not None and not task.done())


def cancel_job(job_id: str) -> bool:
    """Cancel a queued task, or request cancellation of a running thread."""
    if not store.request_cancel(job_id):
        return False
    log_event("job_cancel_requested", component="worker", job_id=job_id, stage="queue" if job_id not in _running_jobs else "running")
    if job_id not in _running_jobs:
        task = _tasks.get(job_id)
        if task is not None:
            task.cancel()
        store.finish_job(job_id)
        log_event("job_cancelled", component="worker", job_id=job_id, stage="queue")
    return True


async def cancel_all_jobs() -> None:
    """Request shutdown without pretending active native operations stopped."""
    for job_id in list(_tasks):
        cancel_job(job_id)
    # Let cancelled queued tasks release their semaphore waiters/callbacks.
    await asyncio.sleep(0)


def _clips_from_manifest(job_id: str, manifest: list[dict], result) -> list[ClipDetail]:
    """Keep Studio metadata, but only publish artifacts verified by the engine."""
    verified = {clip.rank: clip.artifacts["video"] for clip in result.clips} if result else {}
    clips = []
    for entry in manifest:
        if entry.get("rank") not in verified:
            continue
        try:
            filename = os.path.basename(verified[entry["rank"]])
            clips.append(ClipDetail(
                rank=entry.get("rank", 0), viral_score=entry.get("viral_score"),
                title=entry.get("title_indonesia", ""), title_en=entry.get("title_inggris", ""),
                filename=filename, duration=entry.get("duration"),
                start_time=entry.get("start_time"), end_time=entry.get("end_time"),
                download_url=f"/api/outputs/{quote(job_id, safe='')}/{quote(filename, safe='')}",
                metadata=entry,
            ))
        except (ValueError, TypeError) as exc:
            # This helper also runs on the error path. Invalid metadata must
            # never prevent the worker from publishing its final failed state.
            logging.getLogger(__name__).warning("Invalid renderer metadata (%s)", type(exc).__name__)
            log_event("clip_metadata_invalid", component="worker", level="WARNING", job_id=job_id, stage="finalize", error=exc)
    return clips


def _run_pipeline_sync(job_id: str, payload: dict) -> None:
    """Adapt the shared ClippingEngine to Studio queue, status and diagnostics."""
    from clipping import ClipError, ClippingEngine

    from .config_adapter import build_job_inputs

    cfg = None
    capture = None
    render_manifest: list[dict] = []
    original_error = None
    trace = _JobTrace(job_id)
    token = job_context.set(job_id)
    log_event("job_started", component="worker", job_id=job_id)

    def finish_stage(status="completed", error=None):
        trace.finish(status, error=original_error if original_error is not None else error)

    def on_progress(event):
        stage = event.stage
        if stage == "configure":
            return
        if stage == "prepare":
            store.set_status(job_id, JobStatus.RENDERING)
            trace.begin("renderer_import")
            return
        if stage == "render":
            if trace.stage != "render" or not trace.active:
                trace.begin("render")
            store.set_status(job_id, JobStatus.RENDERING)
            store.update_progress(
                job_id, step="render", step_number=6, total_steps=7,
                message=event.message, percent=min(float(event.percent or 0.0), 99.0),
            )
            return
        if stage == "finalize":
            if trace.stage != "finalize" or not trace.active:
                trace.begin("finalize")
            return
        if trace.stage != stage or not trace.active:
            trace.begin(stage)
        status = {
            "download": JobStatus.DOWNLOADING,
            "transcribe": JobStatus.TRANSCRIBING,
            "analyze": JobStatus.ANALYZING,
        }.get(stage)
        if status is not None:
            store.set_status(job_id, status)
        store.update_progress(
            job_id, step=stage,
            step_number={"download": 1, "transcribe": 2, "analyze": 3, "metadata": 4}.get(stage, 0),
            total_steps=7, message=event.message,
            percent={"download": 5.0, "transcribe": 15.0, "analyze": 36.0, "metadata": 55.0}.get(stage),
        )

    def on_event(name, **fields):
        if name == "download_skipped":
            log_event("download_skipped", component="worker", job_id=job_id,
                      stage="download", status=fields.get("status"))
        elif name == "analysis_reused":
            log_event("analysis_reused", component="worker", job_id=job_id, stage="analyze")
        elif name == "analysis_metadata_failed":
            log_event("analysis_metadata_failed", component="worker", level="WARNING",
                      job_id=job_id, stage="analyze", error=fields.get("error"))
        elif name == "diarization_skipped":
            log_event("stage_skipped", component="worker", job_id=job_id, stage="diarization")
        elif name == "diarization_started":
            trace.begin("diarization")
            store.update_progress(
                job_id, step="diarization", step_number=5, total_steps=7,
                message="Menjalankan speaker diarization...", percent=56.0,
            )
        elif name == "diarization_failed":
            trace.finish("fallback", error=fields.get("error"))
            store.update_progress(
                job_id, step="diarization", step_number=5, total_steps=7,
                message="Diarization gagal. Fallback ke mode biasa.", percent=58.0,
            )
        elif name == "diarization_completed":
            trace.finish()
        elif name == "render_prepare":
            trace.begin("render_prepare")
        elif name == "clip_started":
            log_event("clip_started", component="worker", job_id=job_id, stage="render",
                      clip_index=fields.get("clip_index"), clip_rank=fields.get("clip_rank"))
        elif name in ("clip_completed", "clip_failed"):
            log_event(name, component="worker", job_id=job_id, stage="render",
                      clip_index=fields.get("clip_index"), clip_rank=fields.get("clip_rank"),
                      level="INFO" if name == "clip_completed" else "ERROR")

    def on_clip(row):
        render_manifest.append(capture.publish(row) if capture else row)

    def on_exception(exc, stage):
        nonlocal original_error
        original_error = exc

    def legacy_error(exc):
        failure = original_error if original_error is not None else exc
        if (trace.stage == "analyze" and payload.get("litellm_api_key")
                and not isinstance(failure, ClipError)):
            return f"{type(failure).__name__}: Analisis LiteLLM gagal. Periksa model dan kredensial."
        if not isinstance(failure, ClipError):
            return f"{type(failure).__name__}: {failure}"
        if failure.code in ("CACHE_MISSING", "INVALID_CACHE"):
            return ("ProviderConfigError: Cached AI JSON tidak ditemukan. "
                    "Nonaktifkan Bypass AI untuk analisis baru.")
        if failure.code == "NO_HIGHLIGHTS":
            return "ValueError: AI tidak menghasilkan klip yang valid untuk dirender."
        return f"{failure.code}: {failure.message}"

    def remove_empty_manifest():
        if cfg is None:
            return
        manifest = Path(cfg.outputs_dir) / "render_manifest.json"
        try:
            if manifest.is_file() and manifest.read_text(encoding="utf-8").strip() in ("[]", ""):
                manifest.unlink()
        except OSError:
            pass

    try:
        trace.begin("configure")
        _check_cancelled(job_id)
        cfg = build_config_from_payload(payload, job_id, env_overrides=_settings_env)
        _validate_analysis_config(cfg)
        from .editor import enabled
        if enabled():
            from .editor.capture import Capture
            cfg.editor_capture = capture = Capture(job_id)

        cookies = youtube_cookies.for_download(
            getattr(cfg, "source_platform", "youtube"), cfg.url_youtube,
            getattr(cfg, "yt_cookies", None),
        ) or ""
        display_url = payload.get("url")
        get_job = getattr(store, "get_job", None)
        if not display_url and get_job is not None:
            previous = get_job(job_id) or {}
            display_url = previous.get("url")
        request, context = build_job_inputs(
            payload, job_id, cfg=cfg, settings_env=_settings_env,
            cookies=cookies, source_url=display_url,
        )
        result = ClippingEngine().run(
            request, context=context, on_progress=on_progress,
            is_cancelled=lambda: store.is_cancel_requested(job_id),
            on_clip=on_clip, on_event=on_event, on_exception=on_exception,
        )
        clips = _clips_from_manifest(job_id, render_manifest, result)
        failed = max(len(result.failures), len(render_manifest) - len(clips))
        error = None
        if failed:
            error = (f"{failed}/{len(render_manifest)} klip gagal dirender. "
                     "Lihat render_manifest.json untuk detail.")
        store.finish_job(job_id, clips=clips, error=error)
        finish_stage("cancelled" if result.status == "cancelled" else "completed")
        terminal = ("cancelled" if result.status == "cancelled"
                    else "failed" if result.status == "failed" or error else "completed")
        trace.terminal(terminal, count=len(clips))
    except JobCancelled:
        trace.finish("cancelled")
        store.finish_job(job_id, clips=[])
        trace.terminal("cancelled")
    except Exception as exc:
        if isinstance(exc, ClipError) and exc.code == "NO_HIGHLIGHTS":
            remove_empty_manifest()
        partial = exc.partial_result if isinstance(exc, ClipError) else None
        clips = _clips_from_manifest(job_id, render_manifest, partial)
        failed = len(render_manifest) - len(clips)
        error_msg = legacy_error(exc)
        if failed:
            error_msg = (f"{failed}/{len(render_manifest)} klip gagal dirender. "
                         "Lihat render_manifest.json untuk detail.")
        finish_stage("failed", error=original_error)
        trace.terminal("failed", error=original_error)
        store.finish_job(
            job_id, clips=clips, error=error_msg,
        )
    finally:
        if capture:
            capture.finish()
        job_context.reset(token)




async def submit_job(job_id: str, payload: dict) -> None:
    """
    Submit a job to the background worker queue.

    Uses a semaphore to limit concurrency and runs the pipeline
    in a thread pool to avoid blocking the async event loop.
    """
    schedule(job_id, _run_pipeline_sync, job_id, payload)


def schedule(job_id: str, operation, *args) -> None:
    """Use the same slot and cancellation lifecycle for generated and local jobs."""
    if is_job_active(job_id):
        raise ValueError("Job is already running")

    log_event("job_queued", component="worker", job_id=job_id, stage="queue")

    async def _run():
        try:
            async with _semaphore:
                _running_jobs.add(job_id)
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(
                    _executor, operation, *args
                )
        except Exception as exc:
            log_event("job_dispatch_failed", component="worker", level="ERROR", job_id=job_id, stage="queue", error=exc)
            raise
        finally:
            _running_jobs.discard(job_id)

    task = asyncio.create_task(_run())
    _tasks[job_id] = task

    def _forget(done_task):
        if _tasks.get(job_id) is done_task:
            _tasks.pop(job_id, None)

    task.add_done_callback(_forget)
