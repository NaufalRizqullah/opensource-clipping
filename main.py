#!/usr/bin/env python3
"""
OpenSource Clipping — AI Auto-Clipper & Teaser Generator

Usage:
    python main.py --url "https://..."                    # single URL
    python main.py --url "https://..." "https://..." ...  # batch multi-URL
    python main.py --url "https://..." --clips 5 --ratio 16:9
    python main.py --help                                 # show all available options
"""

import copy
import json
import os
from pathlib import Path
import sys
import time

from clipping import __version__
from clipping.config import build_config, _make_url_slug, whisper_runtime_compute_type
from clipping.usage import UsageReport, record_result


def _print_banner(cfg, version, url, idx=None, total=None):
    """Print configuration banner for a single URL run."""
    _PLATFORM_LABELS = {
        "youtube": "YouTube",
        "tiktok": "TikTok",
        "instagram": "Instagram",
        "gdrive": "Google Drive",
    }
    platform_key = getattr(cfg, "source_platform", "youtube")
    platform_label = _PLATFORM_LABELS.get(platform_key, platform_key)

    print("=" * 70)
    if idx is not None and total is not None and total > 1:
        print(f"🎬 OpenSource Clipping v{version} — [{idx}/{total}]")
    else:
        print(f"🎬 OpenSource Clipping v{version}")
    print("=" * 70)
    print(f"   Source      : {platform_label}")
    print(f"   URL         : {url}")
    print(f"   Jumlah Clip : {cfg.jumlah_clip}")
    print(f"   Rasio       : {cfg.pilihan_rasio}")
    if getattr(cfg, "layout", "standard") == "gaming-split":
        split = "auto" if cfg.auto_facecam_height else f"{cfg.top_ratio:.0%} / {1 - cfg.top_ratio:.0%}"
        print(f"   Gaming split: Facecam {cfg.facecam_roi}, gameplay {cfg.game_crop} center ({split})")
    print(f"   Font Style  : {cfg.gaya_font_aktif}")
    print(f"   Subtitles   : {'OFF' if cfg.no_subs else 'ON'}")
    print(f"   B-Roll      : {'ON' if cfg.use_broll else 'OFF'}")
    print(f"   Hook Glitch : {'ON' if cfg.use_hook_glitch else 'OFF'}")
    print(f"   BGM         : {'ON' if cfg.use_auto_bgm else 'OFF'}")
    print(f"   Karaoke     : {'ON' if cfg.use_karaoke_effect else 'OFF'}")
    print(f"   Split-Screen: {'ON' if cfg.use_split_screen else 'OFF'}")
    if cfg.use_split_screen:
        print(f"   Dynamic Split: {'ON' if cfg.use_dynamic_split else 'OFF'}")
        print(f"   Split Trigger: {cfg.split_trigger}")
    print(f"   Whisper     : {cfg.whisper_model} ({cfg.whisper_device})")
    provider = getattr(cfg, "ai_provider", "gemini")
    model = getattr(cfg, f"{provider}_model", "(cache)")
    print(f"   AI Provider : {provider} ({model})")
    if getattr(cfg, "watermark_enabled", False):
        wm_type = "Text" if cfg.watermark_text else "Image"
        wm_content = cfg.watermark_text or cfg.watermark_image or "-"
        print(f"   Watermark   : ON ({wm_type}: {wm_content})")
        print(f"   WM Opacity  : {cfg.watermark_opacity}%")
        print(f"   WM Position : {cfg.watermark_position}")
        print(f"   WM Padding  : {cfg.watermark_padding}px")
        if cfg.watermark_image:
            print(f"   WM Scale    : {getattr(cfg, 'watermark_scale', 15)}% of frame height")
    if getattr(cfg, "cleanup_source", False):
        print(f"   Cleanup Src : ON (auto-delete source video after render)")
    print("=" * 70)


def _cleanup_source_video(cfg):
    """Remove downloaded source video and associated subtitle files to free disk."""
    video = Path(cfg.file_video_asli)
    audio = video.with_name(f"{video.stem}_audio.wav")
    for path in (video, audio, *video.parent.glob(f"{video.stem}.*.json3")):
        try:
            size_mb = path.stat().st_size / (1024 * 1024)
            path.unlink()
        except FileNotFoundError:
            continue
        except OSError as exc:
            # A cleanup error must not turn a finished render into a failed job.
            print(f"   ⚠️ Could not delete {path.name}: {exc}")
        else:
            print(f"   🗑️ Deleted {path.name} ({size_mb:.1f} MB freed)")


def _job_inputs(cfg, url, job_id, whisper_model_instance=None):
    """Map legacy CLI options onto the shared request and trusted context.

    The complete, already-validated config stays on the context so channel
    options (cookies, cleanup, voice-over, watermarks, per-URL folders, ...)
    survive without becoming part of the serializable request.
    """
    from clipping import ClipRequest, ExecutionContext

    request = ClipRequest(
        source=url,
        source_platform=getattr(cfg, "source_platform", "youtube"),
        max_clips=cfg.jumlah_clip,
        aspect_ratio=cfg.pilihan_rasio,
        layout=cfg.layout,
        facecam_roi=cfg.facecam_roi,
        top_ratio=cfg.top_ratio,
        auto_facecam_height=cfg.auto_facecam_height,
        game_crop=cfg.game_crop,
        subtitles=not cfg.no_subs,
        use_dlp_subs=getattr(cfg, "use_dlp_subs", False),
        use_replay_heatmap=getattr(cfg, "use_replay_heatmap", True),
        use_hook_glitch=cfg.use_hook_glitch,
        use_auto_bgm=cfg.use_auto_bgm,
        use_broll=cfg.use_broll,
        use_karaoke_effect=cfg.use_karaoke_effect,
        video_scale_algo=getattr(cfg, "video_scale_algo", "lanczos"),
    )
    context = ExecutionContext(
        job_id=job_id,
        work_dir=cfg.base_dir,
        ai_provider=getattr(cfg, "ai_provider", "gemini"),
        environ=dict(os.environ),
        use_cached_analysis=bool(getattr(cfg, "load_gemini_json", False)),
        whisper_device=cfg.whisper_device,
        whisper_model=cfg.whisper_model,
        whisper_compute_type=cfg.whisper_compute_type,
        whisper_model_instance=whisper_model_instance,
        config_override=cfg,
        probe_provider=getattr(cfg, "ai_provider", "gemini") == "vllm",
    )
    return request, context


def _rows_from_result(result):
    """Return the legacy manifest rows produced by the shared runner."""
    path = getattr(result, "manifest_path", None)
    if path and os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def _run_single_url(cfg, url, version, idx=None, total=None, whisper_model_instance=None):
    """Run the shared engine for one URL and return its render manifest rows."""
    from clipping import ClipError, ClippingEngine

    _print_banner(cfg, version, url, idx, total)

    job_id = _make_url_slug(url, 0 if idx is None else idx - 1)
    request, context = _job_inputs(cfg, url, job_id, whisper_model_instance)
    try:
        result = ClippingEngine().run(request, context=context)
    except ClipError as exc:
        # A render exception may carry a partial manifest. It must still fail
        # the URL and leave the original available for a retry.
        if exc.code != "NO_HIGHLIGHTS":
            raise
        result = exc.partial_result
    record_result(result)
    manifest = _rows_from_result(result)

    # The engine validates every rendered MP4 before reporting completion.
    if getattr(cfg, "cleanup_source", False):
        if manifest and result.status == "completed":
            print("\n🧹 Cleaning up source video...")
            _cleanup_source_video(cfg)
        else:
            print("   Keeping source video because the render was incomplete or produced no clips.")

    return manifest


def main():
    cfg = build_config(sys.argv[1:])
    url_list = getattr(cfg, "url_list", [cfg.url_youtube] if isinstance(cfg.url_youtube, str) else cfg.url_youtube)
    with UsageReport(cfg, len(url_list)) as usage:
        _run_urls(cfg, __version__, url_list, usage)


def _run_urls(cfg, version, url_list, usage):
    # ── Normal Auto-Clip Mode ────────────────────────────────────────
    from clipping.providers.validation import validate_analysis_config
    try:
        # Batch output paths are assigned below; each runner checks its cache.
        validate_analysis_config(cfg, check_cache=False)
    except ValueError as exc:
        print(f"❌ ERROR: {exc}")
        sys.exit(1)

    is_batch = len(url_list) > 1

    # ── Single URL Mode (backward-compatible) ────────────────────────
    if not is_batch:
        with usage.video(0):
            _run_single_url(cfg, url_list[0], version)
        print("\n✅ Selesai! Semua klip telah dirender.")
        return

    # ── Batch Multi-URL Mode ─────────────────────────────────────────
    base_outputs_dir = cfg.outputs_dir
    total = len(url_list)

    print("=" * 70)
    print(f"🎬 OpenSource Clipping v{version} — Batch Mode")
    print("=" * 70)
    print(f"   Total URLs  : {total}")
    for i, url in enumerate(url_list):
        print(f"   [{i + 1}] {url}")
    if getattr(cfg, "cleanup_source", False):
        print(f"   Cleanup Src : ON (auto-delete after each render)")
    print("=" * 70)

    all_manifests = []
    errors = []
    t_batch_start = time.time()
    
    # Pre-load Whisper model for batch mode to avoid reloading per URL
    global_whisper_model = None
    # Keep the GPU free when YouTube captions are preferred. The runner
    # can still load Whisper on demand for videos without usable subtitles.
    if not getattr(cfg, "use_dlp_subs", False):
        try:
            from faster_whisper import WhisperModel
            print(f"⏳ Pre-loading Whisper model '{cfg.whisper_model}' for batch processing...")
            global_whisper_model = WhisperModel(
                cfg.whisper_model,
                device=cfg.whisper_device,
                compute_type=whisper_runtime_compute_type(cfg.whisper_device, cfg.whisper_compute_type)
            )
        except Exception as e:
            print(f"⚠️ Failed to pre-load Whisper model: {e}")

    # Each shallow copy shares reservations for the same provider and model.
    cfg.ai_quota_schedulers = {}
    for idx, url in enumerate(url_list):
        t_start = time.time()

        # Clone config for this URL
        url_cfg = copy.copy(cfg)
        url_cfg.url_youtube = url
        url_cfg.url_list = [url]  # single-item for runner compatibility

        # Isolate output directory per URL
        slug = _make_url_slug(url, idx)
        url_cfg.outputs_dir = os.path.join(base_outputs_dir, slug)
        os.makedirs(url_cfg.outputs_dir, exist_ok=True)

        # Isolate downloaded video file per URL
        url_cfg.file_video_asli = os.path.join(url_cfg.outputs_dir, "video_asli.mp4")

        print(f"\n{'━' * 70}")
        print(f"📹 [{idx + 1}/{total}] Processing: {url}")
        print(f"   Output Dir  : {url_cfg.outputs_dir}")
        print(f"{'━' * 70}")

        try:
            with usage.video(idx):
                manifest = _run_single_url(
                    url_cfg, url, version, idx + 1, total,
                    whisper_model_instance=global_whisper_model,
                )

            elapsed = time.time() - t_start
            clip_count = len(manifest) if manifest else 0
            all_manifests.append({
                "index": idx + 1,
                "url": url,
                "slug": slug,
                "output_dir": url_cfg.outputs_dir,
                "status": "success",
                "clips_rendered": clip_count,
                "duration_seconds": round(elapsed, 1),
                "manifest": manifest,
            })
            print(f"\n✅ [{idx + 1}/{total}] Selesai — {clip_count} clip(s) rendered in {elapsed:.0f}s")

        except Exception as e:
            elapsed = time.time() - t_start
            error_msg = str(e)
            errors.append({"index": idx + 1, "url": url, "error": error_msg})
            all_manifests.append({
                "index": idx + 1,
                "url": url,
                "slug": slug,
                "output_dir": url_cfg.outputs_dir,
                "status": "failed",
                "error": error_msg,
                "duration_seconds": round(elapsed, 1),
                "manifest": None,
            })
            print(f"\n❌ [{idx + 1}/{total}] GAGAL — {error_msg}")
            print(f"   ⏭️ Melanjutkan ke URL berikutnya...")

    # ── Batch Summary ────────────────────────────────────────────────
    total_elapsed = time.time() - t_batch_start
    success_count = sum(1 for m in all_manifests if m["status"] == "success")
    fail_count = sum(1 for m in all_manifests if m["status"] == "failed")

    # Save combined batch manifest
    batch_manifest_path = os.path.join(base_outputs_dir, "batch_manifest.json")
    batch_summary = {
        "batch_mode": True,
        "total_urls": total,
        "success": success_count,
        "failed": fail_count,
        "total_duration_seconds": round(total_elapsed, 1),
        "results": all_manifests,
    }
    with open(batch_manifest_path, "w", encoding="utf-8") as f:
        json.dump(batch_summary, f, ensure_ascii=False, indent=2)

    print(f"\n{'=' * 70}")
    print(f"📦 Batch Processing Complete")
    print(f"{'=' * 70}")
    print(f"   Total       : {total} video(s)")
    print(f"   ✅ Success   : {success_count}")
    if fail_count:
        print(f"   ❌ Failed    : {fail_count}")
        for err in errors:
            print(f"      [{err['index']}] {err['url']}")
            print(f"          Error: {err['error']}")
    print(f"   ⏱️ Total Time: {total_elapsed:.0f}s")
    print(f"   📄 Manifest  : {batch_manifest_path}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()

