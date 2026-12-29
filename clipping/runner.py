"""
clipping.runner — Pipeline Orchestrator

Maps to Cell 4 (Execute) of the notebook.
Orchestrates the full clip generation pipeline.
"""

import glob
import json
import os
from pathlib import Path

from .contracts import ClipProgress
from .render_context import video_scale_algo
from .usage import pipeline_stage, record_candidates


class PipelineCancelled(Exception):
    """Stop at a checkpoint after persisting any finished renders."""


def _save_manifest(path, rows):
    temporary = path.with_suffix(".json.tmp")
    with temporary.open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    temporary.replace(path)


def _json3_files(video_path):
    stem = os.path.splitext(video_path)[0]
    return sorted(glob.glob(glob.escape(stem) + ".*.json3"))


def _short_error(exc, limit=240):
    text = f"{type(exc).__name__}: {exc}".replace("\r", " ").replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _parse_subtitles(engine, files, max_words_per_subtitle):
    for path in files:
        transcript, segments = engine.parse_youtube_json3_subs(
            path, max_words_per_subtitle=max_words_per_subtitle
        )
        if transcript and segments:
            return transcript, segments, path
    return "", [], None


def run_pipeline(cfg, whisper_model_instance=None, *, on_progress=None, is_cancelled=None,
                 on_clip=None, on_event=None, probe_provider=None,
                 validate_config=True) -> list[dict]:
    """
    Run the full clipping pipeline:
      1. Download YouTube video
      2. Transcribe with Whisper
      3. Analyse with Gemini AI
      4. Normalize metadata
      5. Prepare glitch transition
      6. Render each clip
      7. Save render_manifest.json

    Parameters
    ----------
    cfg : SimpleNamespace
        Configuration object from ``config.build_config()``.
    whisper_model_instance : WhisperModel or None
        Optional pre-loaded WhisperModel to reuse across batch runs.
    on_progress, is_cancelled, on_clip, on_event : callable or None
        Optional synchronous callbacks. A true cancellation predicate raises
        PipelineCancelled. on_clip receives a row after the manifest is saved.
        on_event receives ``(name, **fields)`` diagnostics with no media content.
    probe_provider : bool or None
        Override the local inference-server preflight; ``None`` keeps the
        provider default.
    validate_config : bool
        Set to ``False`` only when the caller already ran the shared preflight.

    Returns
    -------
    list[dict]
        Render manifest (one dict per clip).
    """

    def checkpoint(stage, message, percent, clip_index=None, clip_rank=None):
        # Check first: a cancellation raised inside on_progress must not publish
        # a progress event for a stage that never actually started.
        if is_cancelled and is_cancelled():
            raise PipelineCancelled
        pipeline_stage(stage)
        if on_progress:
            on_progress(ClipProgress(stage, message, percent, clip_index, clip_rank))

    def event(name, **fields):
        if on_event:
            on_event(name, **fields)

    token = video_scale_algo.set(getattr(cfg, "video_scale_algo", "lanczos"))
    try:
        return _run_pipeline(cfg, whisper_model_instance, checkpoint, on_clip, event,
                             incremental=on_clip is not None or is_cancelled is not None,
                             probe_provider=probe_provider, validate_config=validate_config)
    finally:
        video_scale_algo.reset(token)


def _run_pipeline(cfg, whisper_model_instance, checkpoint, on_clip, event, *, incremental,
                  probe_provider=None, validate_config=True):
    from clipping.providers.metadata import save_run_metadata

    checkpoint("configure", "Memeriksa konfigurasi", 0)
    if validate_config:
        from clipping.providers.validation import validate_analysis_config

        probe = (getattr(cfg, "ai_provider", "gemini") == "vllm" if probe_provider is None
                 else probe_provider)
        validate_analysis_config(cfg, probe=probe)

    # Step 1 — Acquire source
    checkpoint("download", "Menyiapkan sumber video", 5)
    from . import engine

    source_platform = getattr(cfg, "source_platform", "youtube")
    # A new job may overwrite the previous source at the very same path.
    cfg.facecam_roi_lock = {}
    cfg.replay_peaks = []
    use_replay = (source_platform == "youtube" and getattr(cfg, "use_replay_heatmap", True)
                  and not getattr(cfg, "load_gemini_json", False))
    if getattr(cfg, "reuse_source_video", None):
        print(f"[1/3] Memakai video yang sudah diunduh: {cfg.file_video_asli}")
        event("download_skipped", status="reuse_source")
    else:
        peaks = engine.download_video(
            cfg.url_youtube,
            cfg.file_video_asli,
            getattr(cfg, "use_dlp_subs", False),
            getattr(cfg, "download_source_height", "max"),
            source_platform=source_platform,
            yt_cookies=getattr(cfg, "yt_cookies", None),
            use_replay_heatmap=use_replay,
        )
        if use_replay and peaks:
            cfg.replay_peaks = peaks

    # Fail before transcription/AI if the manual rectangle does not fit the download.
    if getattr(cfg, "layout", "standard") == "gaming-split" and cfg.facecam_roi != "auto":
        import cv2
        from .contracts import ClipError, parse_facecam_roi
        from .gaming_split import check_bounds

        cap = cv2.VideoCapture(cfg.file_video_asli)
        try:
            source = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            check_bounds(parse_facecam_roi(cfg.facecam_roi), source)
        except ValueError as exc:
            raise ClipError("INVALID_REQUEST", "configure", str(exc)) from None
        finally:
            cap.release()

    # Step 2 — Transcribe
    checkpoint("transcribe", "Menyiapkan transkrip", 20)
    transkrip_lengkap = ""
    data_segmen = []
    use_dlp_subs = getattr(cfg, "use_dlp_subs", False)
    source_files = _json3_files(cfg.file_video_asli)

    # Only use YouTube JSON3 subtitles for YouTube sources. Heatmap availability
    # is independent: subtitles are still the preferred transcript source.
    if source_platform == "youtube" and use_dlp_subs:
        if source_files:
            transkrip_lengkap, data_segmen, file_json3 = _parse_subtitles(
                engine, source_files, cfg.max_kata_per_subtitle
            )
            if transkrip_lengkap and data_segmen:
                print(
                    f"✅ Berhasil memparsing subtitle dari YouTube ({os.path.basename(file_json3)}), melewati proses Whisper."
                )
            else:
                print("⚠️ Subtitle YouTube tidak dapat dibaca; beralih ke Whisper.")
        else:
            print("ℹ️ Subtitle YouTube tidak tersedia; beralih ke Whisper.")

    if not transkrip_lengkap or not data_segmen:
        try:
            transkrip_lengkap, data_segmen = engine.transcribe_video(
                cfg.file_video_asli,
                max_words_per_subtitle=cfg.max_kata_per_subtitle,
                model_size=cfg.whisper_model,
                device=cfg.whisper_device,
                compute_type=cfg.whisper_compute_type,
                whisper_model_instance=whisper_model_instance,
            )
        except Exception as whisper_error:
            # A failed Whisper run must not lose the job when YouTube captions
            # are available as a backup. For --reuse-source-video, only read
            # adjacent files; never download or modify the folder.
            recovered = False
            if source_platform == "youtube":
                if not source_files and not getattr(cfg, "reuse_source_video", None):
                    print("⚠️ Whisper gagal. Mencoba subtitle YouTube sebagai cadangan...")
                    try:
                        engine.download_youtube_subtitles(
                            cfg.url_youtube,
                            cfg.file_video_asli,
                            getattr(cfg, "yt_cookies", None),
                        )
                    except Exception as subtitle_error:
                        print(f"   Subtitle cadangan gagal diunduh ({_short_error(subtitle_error)}).")
                    source_files = _json3_files(cfg.file_video_asli)
                if source_files:
                    transkrip_lengkap, data_segmen, file_json3 = _parse_subtitles(
                        engine, source_files, cfg.max_kata_per_subtitle
                    )
                    if transkrip_lengkap and data_segmen:
                        recovered = True
                        print(
                            f"✅ Whisper gagal; memakai subtitle YouTube cadangan ({os.path.basename(file_json3)})."
                        )
            if not recovered and getattr(cfg, "whisper_device", "auto") != "cpu":
                print("⚠️ Mencoba ulang Whisper di CPU (int8) sebagai cadangan terakhir...")
                try:
                    transkrip_lengkap, data_segmen = engine.transcribe_video(
                        cfg.file_video_asli,
                        max_words_per_subtitle=cfg.max_kata_per_subtitle,
                        model_size=cfg.whisper_model,
                        device="cpu",
                        compute_type="int8",
                        whisper_model_instance=None,
                    )
                    recovered = bool(transkrip_lengkap and data_segmen)
                except Exception as cpu_error:
                    print(f"   Whisper CPU juga gagal ({_short_error(cpu_error)}).")
            if not recovered:
                print(
                    f"❌ Transkripsi gagal ({_short_error(whisper_error)}); "
                    "subtitle YouTube dan Whisper tidak menghasilkan transkrip."
                )
                raise whisper_error

    capture = getattr(cfg, "editor_capture", None)
    if capture is not None:
        capture.source(cfg.file_video_asli, data_segmen, "json3" if locals().get("file_json3") else "whisper")

    # Step 3 — AI analysis
    checkpoint("analyze", "Menentukan kandidat klip", 40)
    gemini_output_path = os.path.join(cfg.outputs_dir, "gemini_response.json")
    
    if getattr(cfg, "load_gemini_json", False):
        print(f"\n🔄 [3/3] Memuat data AI ({cfg.ai_provider}) dari file lokal: {gemini_output_path}")
        event("analysis_reused")
        with open(gemini_output_path, "r", encoding="utf-8") as f:
            hasil_json = json.load(f)
        if not isinstance(hasil_json, list) or any(not isinstance(item, dict) for item in hasil_json):
            raise ValueError("Cache analisis harus berupa daftar klip.")
        save_run_metadata(cfg, cached=True)
    else:
        if source_platform == "youtube" and not getattr(cfg, "reuse_source_video", None):
            if cfg.replay_peaks:
                print(f"[AI] Heatmap YouTube: {len(cfg.replay_peaks)} rentang replay sebagai konteks tambahan.")
            else:
                reason = "tidak tersedia" if use_replay else "dinonaktifkan"
                print(f"[AI] Heatmap YouTube {reason}. Menggunakan transkrip saja.")
        try:
            hasil_json = engine.analyze_with_ai(transkrip_lengkap, cfg)
        except Exception:
            if getattr(cfg, "ai_run_meta", None):
                try:
                    save_run_metadata(cfg)
                except (OSError, TypeError, ValueError) as metadata_error:
                    # A diagnostic write must not hide the inference failure.
                    print("[AI] Metadata kegagalan tidak dapat disimpan.")
                    event("analysis_metadata_failed", error=metadata_error)
            raise
        
        # Save raw gemini json for future loading/reproduction
        with open(gemini_output_path, "w", encoding="utf-8") as f:
            json.dump(hasil_json, f, indent=4, ensure_ascii=False)
        print(f"💾 Raw AI response tersimpan di: {gemini_output_path}")
        save_run_metadata(cfg)

    # Step 4 — Metadata normalisation
    checkpoint("metadata", "Memeriksa metadata klip", 50)
    from . import metadata

    hasil_json = metadata.normalize_and_validate(hasil_json)
    if getattr(cfg, "max_render_clips", None) is not None:
        hasil_json = hasil_json[:cfg.max_render_clips]
    run_meta = getattr(cfg, "ai_run_meta", None) or {}
    record_candidates(hasil_json, cache_hit=run_meta.get("cache_hit") is True)
    metadata.print_preview(hasil_json)

    metadata_path = os.path.join(cfg.outputs_dir, "metadata_preview.json")
    metadata.save_metadata_preview(hasil_json, path=metadata_path)

    manifest_path = Path(cfg.outputs_dir) / "render_manifest.json"
    if not hasil_json:
        _save_manifest(manifest_path, [])
        return []

    # Step 5 — Diarization (split-screen / camera-switch)
    checkpoint("prepare", "Menyiapkan media", 55)
    event("renderer_import")
    from . import studio

    diarization_data = None
    if (
        (getattr(cfg, "use_split_screen", False) and cfg.split_trigger == "diarization")
        or getattr(cfg, "use_camera_switch", False)
    ) and studio._is_vertical_ratio(cfg.pilihan_rasio):
        event("diarization_started")
        try:
            from . import diarization as diarization_mod

            mode_label = (
                "Split-Screen"
                if getattr(cfg, "use_split_screen", False)
                else "Camera-Switch"
            )
            print(f"\n🎙️ [{mode_label}] Menjalankan speaker diarization...")
            num_speakers_arg = getattr(cfg, "diarization_num_speakers", 2)
            min_spk = None
            max_spk = None

            if str(num_speakers_arg).lower() == "auto":
                max_faces = studio.estimate_speaker_count_from_video(
                    cfg.file_video_asli, cfg
                )
                num_speakers_arg = "auto"
                min_spk = max(1, max_faces)
                max_spk = min_spk + 2
                print(f"   ℹ️ Instruksi Pyannote: {min_spk} hingga {max_spk} speaker.")

            audio_path = os.path.join(cfg.outputs_dir, "diarization_audio.wav")
            try:
                diarization_mod.extract_audio(cfg.file_video_asli, audio_path)
                diarization_data = diarization_mod.run_diarization(
                    audio_path,
                    hf_token=cfg.hf_token,
                    num_speakers=num_speakers_arg,
                    min_speakers=min_spk,
                    max_speakers=max_spk,
                )
            finally:
                if os.path.exists(audio_path):
                    os.remove(audio_path)
        except Exception as e:
            print(f"⚠️ Diarization gagal: {e}")
            print("   Fallback ke mode render biasa (tanpa split-screen).")
            event("diarization_failed", error=e)
            diarization_data = None
        else:
            event("diarization_completed")
    else:
        event("diarization_skipped")

    # Step 6 — Video encoder & glitch
    event("render_prepare")
    checkpoint("render", "Menyiapkan render", 60)
    
    # Get target dimensions for auto-bitrate calculation
    import cv2
    cap_e = cv2.VideoCapture(cfg.file_video_asli)
    src_h_e = int(cap_e.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap_e.release()
    
    target_w_e, target_h_e = studio._get_render_dims(cfg, cfg.pilihan_rasio, source_h=src_h_e)
    video_encoder = studio.detect_video_encoder(cfg, target_h=target_h_e)

    file_glitch_ts = None
    if cfg.use_hook_glitch:
        print("⚙️ Menyiapkan Video Glitch Transisi...")
        
        # Get source dimensions for proper glitch scaling
        import cv2
        cap_g = cv2.VideoCapture(cfg.file_video_asli)
        source_h_g = int(cap_g.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap_g.release()

        file_glitch_ts = studio.siapkan_glitch_video(
            cfg.pilihan_rasio, cfg, video_encoder, source_h=source_h_g
        )

    # Step 6 — Render each clip
    render_manifest: list[dict] = []

    custom_hook_path = None
    if getattr(cfg, "hook_source", None):
        from . import hook_manager

        print("\n🎣 Mengunduh sumber klip Hook kustom...")
        custom_hook_path = hook_manager.download_custom_hook(cfg)

    # Step 5.5 — Generate Voice-Over (if enabled)
    if getattr(cfg, "voiceover", False):
        from . import trim_core, voiceover, voiceover_core

        print(f"\n🎙️ Meng-generate Voice-Over untuk {len(hasil_json)} klip...")
        for klip in hasil_json:
            try:
                # 1. Generate commentary script from snippet
                start = float(klip["start_time"])
                end = float(klip["end_time"])
                spans = trim_core.studio_spans(klip, cfg, start, end)
                intervals = [(s["start_time"], s["end_time"]) for s in trim_core.source_segments(start, end, spans)]
                snippet_text = voiceover_core.studio_dialogue(data_segmen, intervals or [(start, end)])
                if not snippet_text:
                    print(f"   ⚠️ Voice-over Rank {klip['rank']} dilewati karena tidak ada dialog.")
                    continue

                script = voiceover.generate_commentary_script(
                    snippet_text,
                    cfg,
                    style=cfg.voiceover_style,
                    language=cfg.voiceover_lang,
                    length=cfg.voiceover_length,
                )

                if script:
                    # 2. Synthesize TTS
                    audio_path, vo_segments = voiceover.synthesize_voice(
                        script,
                        cfg.voiceover_voice,
                        cfg.outputs_dir,
                        str(klip["rank"])
                    )
                    
                    if os.path.exists(audio_path):
                        klip["voiceover"] = {
                            "script": script,
                            "audio_path": audio_path,
                            "segments": vo_segments,
                            "voice": cfg.voiceover_voice
                        }

            except Exception as e:
                print(f"   ⚠️ Gagal generate voice-over untuk Rank {klip['rank']}: {e}")

    total = len(hasil_json)
    for index, klip in enumerate(sorted(hasil_json, key=lambda x: x["rank"]), 1):
        checkpoint("render", f"Merender klip {index}/{total}", 60 + 35 * (index - 1) / total)
        if custom_hook_path:
            klip["custom_hook_info"] = {"file_path": custom_hook_path}

        event("clip_started", clip_index=index, clip_rank=klip["rank"])
        hasil_render = studio.proses_klip(
            klip["rank"],
            klip,
            cfg.pilihan_rasio,
            file_glitch_ts,
            data_segmen,
            cfg,
            video_encoder,
            diarization_data=diarization_data,
        )
        if not hasil_render and incremental:
            hasil_render = {"rank": klip["rank"], "status": "failed", "video_exists": False}
        succeeded = (isinstance(hasil_render, dict)
                     and hasil_render.get("status") == "success"
                     and hasil_render.get("video_exists") is True)
        event("clip_completed" if succeeded else "clip_failed",
              clip_index=index, clip_rank=klip["rank"])
        if hasil_render:
            if not hasil_render.get("source_url"):
                hasil_render["source_url"] = getattr(cfg, "url_youtube", None)
            render_manifest.append(hasil_render)
            if incremental:
                _save_manifest(manifest_path, render_manifest)
                if on_clip:
                    on_clip(hasil_render)
        checkpoint("render", f"Render klip {index}/{total} selesai",
                   60 + 35 * index / total, index, klip["rank"])

    checkpoint("finalize", "Menyelesaikan manifest", 98)
    if not incremental:
        _save_manifest(manifest_path, render_manifest)

    print(
        f"\n💾 Render manifest disimpan ke {manifest_path} ({len(render_manifest)} item)"
    )


    return render_manifest

