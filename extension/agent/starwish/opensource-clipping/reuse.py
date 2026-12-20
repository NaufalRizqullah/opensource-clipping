"""Replay completed clip decisions against the original media, without inference."""

import json
from pathlib import Path
import tempfile
import time

from bgm import BGM_TRACKS, validate_bgm_settings
from clip_batch import CALL_LIMIT, ClipBatch, DIRECT_CLIPS, DISK_LIMIT, FILE_LIMIT, TIME_LIMIT
from caption_timing import (DEFAULT_RENDER_HEIGHT, DEFAULT_WORDS_PER_SUB, clip_cues, saved_cues,
                            validate_font_style, validate_words_per_sub)
from clip_ranges import (REUSE_SETTINGS, WHITE_FLASH_FRAMES, hook_timeline, normalize_broll,
                         normalize_hook, normalize_ranges, validate_clip_count)
from agent_adapter import request_for
from render import RenderError, finish_render, render_interval
from framing import validate_speaker_focus
from studio_core import broll_module, trim_module
from hook_v2 import MAX_HOOK_V2_ITEMS, validate_hook_v2_items
from voiceover import validate_voiceover
from kinetic import validate_text_settings
from video_effects import validate_effects
from video_quality import quality_overrides
from watermark import normalize_watermark, take_logo
from social_metadata import SOCIAL_FIELDS


# Export fresh render details and filenames. Only carry forward editorial decisions.
ANALYSIS_FIELDS = ("selection_mode", "rank", "model", "provider", "quantization", "title", "source_platform",
                   "reason", "viral_score", "windows_evaluated", "subtitle_source", "caption_source",
                   "whisper_model", "whisper_device", "whisper_compute_type",
                   "caption_language", "caption_timebase", "hook_v2", "silence_trim",
                   "keep_segments", "pause_candidates", "trim_model", *SOCIAL_FIELDS)


def _inputs(root, overrides):
    files = {}
    for path in root.rglob("*"):
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            raise RenderError("Reuse requires regular attachments.")
        if path.is_file():
            if path.name in files:
                raise RenderError("Reuse requires unique attachment names.")
            files[path.name] = path
    for name in ("metadata.json", "transcript.json"):
        if name not in files:
            raise RenderError(f"Reuse requires {name} from the previous render.")
    metadata = json.loads(files.pop("metadata.json").read_text(encoding="utf-8-sig"))
    transcript = json.loads(files.pop("transcript.json").read_text(encoding="utf-8-sig"))
    if transcript["timebase"] != "absolute_source_seconds" or transcript["coverage"] != "full_source":
        raise RenderError("Reuse requires the original full-source transcript.json.")
    clips = metadata["clips"]
    validate_clip_count(len(clips))
    inserts = {clip["broll"]["file"] for clip in clips
               if "broll" in clip and clip["broll"].get("applied", True)}
    if not inserts.issubset(files) or len(inserts) > 1:
        raise RenderError("Attach the original B-roll MP4 using its saved filename.")
    source = [path for name, path in files.items() if name not in inserts]
    names = set()
    for clip in clips:
        mark = overrides.get("watermark", clip.get("watermark"))
        if mark is not None:
            edge = overrides.get("render_height", clip.get("render_height", DEFAULT_RENDER_HEIGHT))
            name = normalize_watermark(mark, short_edge=edge).get("image")
            if name:
                names.add(name)
    if len(names) > 1:
        raise RenderError("Reuse accepts a single watermark PNG for the job.")
    logo = take_logo(source, root, names.pop()) if names else None
    if len(source) != 1 or source[0].suffix.lower() != ".mp4":
        raise RenderError("Reuse requires one original source MP4.")
    return source[0], files, metadata, transcript, logo


def _cuts(clip, start, end):
    if not clip.get("silence_trim"):
        return []
    core = trim_module()
    try:
        spans = core.segment_frames(clip["keep_segments"], start, end, internal_only=True)
        return core.removed_spans(spans, core.frame_count(end - start))
    except (KeyError, ValueError) as exc:
        raise RenderError("Invalid saved keep_segments.") from exc


def _edits(clip, start, end, files):
    hook = clip.get("hook")
    if hook is not None:
        hook = normalize_hook({"start": hook["start"], "end": hook["end"]})
    intro = clip.get("hook_v2", {})
    parts = intro.get("items", [])
    limit = validate_hook_v2_items(intro.get("requested_items", MAX_HOOK_V2_ITEMS))
    if (not isinstance(parts, list) or len(parts) > limit or (parts and hook)
            or intro.get("returned_items", len(parts)) != len(parts)):
        raise RenderError("Invalid saved intro.")
    timeline = hook_timeline([hook] if hook else parts, end - start,
                             flash_frames=WHITE_FLASH_FRAMES if parts else 0)
    edits = dict(hook=hook, micro_hooks=parts, cuts=_cuts(clip, start, end))
    broll = clip.get("broll")
    if broll and broll.get("applied", True):
        core = broll_module()
        body_seconds = end - start - trim_module().removed_seconds(edits["cuts"])
        try:
            span = core.restore(broll, body_seconds, timeline[-1].offset_frames,
                                clip.get("voiceover_intro", {}).get("duration_frames", 0))
            asset = normalize_broll({"file": broll["file"], "duration": span.frames // core.FPS})
        except ValueError as exc:
            raise RenderError(str(exc)) from exc
        edits.update(broll_file=files[asset["file"]], broll_duration=asset["duration"],
                     broll_start_frame=span.first)
    return edits


def _prepare(input_dir, overrides):
    """Validate every saved interval before starting the first encode."""
    source, files, metadata, transcript, logo = _inputs(input_dir, overrides)
    clips = metadata["clips"]
    requested = metadata.get("requested_clips")
    if requested is not None and validate_clip_count(requested) < len(clips):
        raise RenderError("Invalid saved clip count.")
    ranges = normalize_ranges([{"start": c["start_seconds"], "end": c["end_seconds"]} for c in clips],
                              automatic=requested is not None)
    cues = saved_cues(transcript)
    plans = []
    for index, (clip, interval) in enumerate(zip(clips, ranges), 1):
        start, end = interval["start"], interval["end"]
        saved_limit = validate_words_per_sub(clip.get("words_per_sub", DEFAULT_WORDS_PER_SUB))
        words_per_sub = overrides.get("words_per_sub", saved_limit)
        local = clip_cues(cues, start, end, words_per_sub)
        if not local:
            for extra in transcript.get("supplements", []):
                if (extra["start_seconds"], extra["end_seconds"]) == (start, end):
                    local = clip_cues(saved_cues(extra), start, end, words_per_sub)
                    break
        if type(clip["caption_count"]) is not int or clip["caption_count"] < 0:
            raise RenderError("Invalid saved caption count.")
        voice_count = clip.get("voiceover_intro", {}).get("caption_count", 0)
        if type(voice_count) is not int or not 0 <= voice_count <= clip["caption_count"]:
            raise RenderError("Invalid saved voiceover caption count.")
        if clip["caption_count"] > voice_count and not local:
            raise RenderError("Saved transcript has no captions for this interval.")
        settings = {k: clip[k] for k in REUSE_SETTINGS if k in clip}
        if settings.get("voiceover", {}).get("mode") == "auto":
            raise RenderError("Saved voiceover needs a resolved script.")
        settings.update(overrides)
        if "voiceover" in settings:
            validate_voiceover(settings["voiceover"])
        if "speaker_focus" in settings:
            validate_speaker_focus(settings["speaker_focus"], settings.get("ratio", "9:16"))
        validate_bgm_settings(settings)
        if logo is not None and (settings.get("watermark") or {}).get("image"):
            settings["watermark_image"] = logo
        validate_text_settings(settings)
        validate_effects(settings)
        quality_overrides(settings)
        validate_font_style(settings["font_style"])
        settings.update(index=index, captions=local, thumbnail_title=clip.get("thumbnail_title"))
        settings.update(_edits(clip, start, end, files))
        # A saved batch can mix render settings. Never replace its intervals
        # with new highlight selection, even when requested_clips is present.
        request = request_for(
            source, len(clips), ratio=settings.get("ratio", "9:16"),
            subtitle_mode=settings.get("subtitle_mode", "karaoke"),
            bgm_mode=settings.get("bgm_mode", "off"), hook=settings.get("hook") or settings.get("micro_hooks"),
            broll=clip.get("broll"), video_scale_algo=settings.get("video_scale_algo", "auto"),
        )
        settings["ratio"] = request.aspect_ratio
        plans.append((clip, start, end, settings))
    reason = metadata.get("shortfall_reason")
    return source, plans, transcript, requested, reason if reason in (TIME_LIMIT, DISK_LIMIT, FILE_LIMIT, CALL_LIMIT) else None


def render_saved(input_dir, output_dir, overrides):
    started = time.monotonic()
    try:
        source, plans, transcript, requested, shortfall = _prepare(input_dir, overrides)
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise RenderError("Invalid saved metadata.json or transcript.json.") from exc
    large = len(plans) > DIRECT_CLIPS
    with tempfile.TemporaryDirectory(prefix="osc-reuse-", dir=output_dir.parent if large else None) as temp:
        stage = Path(temp)
        batch = ClipBatch(started, stage, output_dir) if large else None
        records = []
        for clip, start, end, settings in plans:
            if batch:
                batch.reason = batch.check(settings["index"], end - start)
                if batch.reason:
                    break
                clip_started = time.monotonic()
                with batch.rendering(settings["index"]):
                    record = render_interval(source, stage, start, end, **settings)
                if batch.reason or not batch.accept(settings["index"], record, clip_started):
                    break
            else:
                record = render_interval(source, stage, start, end, **settings)
            if ("speaker_focus" not in overrides and clip.get("speaker_turns_source") == "auto"
                    and "diarization" in clip and not settings.get("speaker_focus", {}).get("auto")):
                record.update(speaker_turns_source="auto", diarization=clip["diarization"])
            if "typography_plan" in clip and "typography_plan" not in overrides:
                record["typography_plan_source"] = "saved"
            if "voiceover_intro" in record and "voiceover" not in overrides:
                record["voiceover_intro"]["script_source"] = "saved"
            saved_count = clip["caption_count"] - clip.get("voiceover_intro", {}).get("caption_count", 0)
            rendered_count = record["caption_count"] - record.get("voiceover_intro", {}).get("caption_count", 0)
            saved_limit = clip.get("words_per_sub", DEFAULT_WORDS_PER_SUB)
            regrouped = (overrides.get("words_per_sub", saved_limit) != saved_limit
                         and any(c.words for c in settings["captions"]))
            if not regrouped and rendered_count != saved_count:
                raise RenderError("Caption count differs from metadata.json. Check the transcript.")
            record.update({k: clip[k] for k in ANALYSIS_FIELDS if k in clip}, analysis_reused=True)
            if ("bgm_track" not in overrides and record.get("bgm_track") in BGM_TRACKS
                    and clip.get("bgm_mood") == BGM_TRACKS[record["bgm_track"]].split("/")[0]):
                for key in ("bgm_mood", "bgm_mood_source", "bgm_mood_warning"):
                    if key in clip:
                        record[key] = clip[key]
            if "broll" in clip:
                record["broll"] = {**clip["broll"], **record.get("broll", {})}
            records.append(record)
        if batch and batch.reason:
            shortfall = batch.reason
        finish_render(stage, output_dir, records, transcript, requested,
                      **({"shortfall": shortfall} if shortfall else {}))
