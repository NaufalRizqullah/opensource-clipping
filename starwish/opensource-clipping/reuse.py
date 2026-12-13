"""Replay completed clip decisions against the original media, without inference."""

import json
import math
from pathlib import Path
import tempfile

from bgm import BGM_TRACKS, validate_bgm_settings
from caption_timing import DEFAULT_RENDER_HEIGHT, clip_cues, saved_cues, validate_font_style
from clip_ranges import (REUSE_SETTINGS, WHITE_FLASH_FRAMES, hook_timeline, normalize_broll,
                         normalize_hook, normalize_ranges, validate_clip_count)
from render import RenderError, finish_render, render_interval
from framing import validate_speaker_focus
from voiceover import validate_voiceover
from kinetic import validate_text_settings
from video_effects import validate_effects
from video_quality import quality_overrides
from watermark import normalize_watermark, take_logo
from social_metadata import SOCIAL_FIELDS


# Export fresh render details and filenames. Only carry forward editorial decisions.
ANALYSIS_FIELDS = ("selection_mode", "rank", "model", "provider", "quantization", "title",
                   "reason", "viral_score", "windows_evaluated", "caption_source",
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
    segments = [(s["start_time"], s["end_time"]) for s in clip["keep_segments"]]
    if (not segments or abs(segments[0][0] - start) > 1e-6 or abs(segments[-1][1] - end) > 1e-6
            or not all(start - 1e-6 <= a < b <= end + 1e-6 for a, b in segments)):
        raise RenderError("Invalid saved keep_segments.")
    cuts = [(round((a[1] - start) * 30), round((b[0] - start) * 30))
            for a, b in zip(segments, segments[1:])]
    if any(not 0 < a < b < math.ceil((end - start) * 30) for a, b in cuts):
        raise RenderError("Invalid saved pause boundaries.")
    return cuts


def _edits(clip, start, end, files):
    hook = clip.get("hook")
    if hook is not None:
        hook = normalize_hook({"start": hook["start"], "end": hook["end"]})
    parts = clip.get("hook_v2", {}).get("items", [])
    if not isinstance(parts, list) or len(parts) > 3 or (parts and hook):
        raise RenderError("Invalid saved intro.")
    timeline = hook_timeline([hook] if hook else parts, end - start,
                             flash_frames=WHITE_FLASH_FRAMES if parts else 0)
    edits = dict(hook=hook, micro_hooks=parts, cuts=_cuts(clip, start, end))
    broll = clip.get("broll")
    if broll and broll.get("applied", True):
        # Output metadata includes the intro. The renderer expects a frame on the
        # trimmed main timeline, excluding all hook footage and flash frames.
        length = broll["end_seconds"] - broll["start_seconds"]
        asset = normalize_broll({"file": broll["file"], "duration": round(length)})
        if abs(length - asset["duration"]) > 1e-6:
            raise RenderError("Invalid saved B-roll duration.")
        edits.update(broll_file=files[asset["file"]], broll_duration=asset["duration"],
                     broll_start_frame=round((broll["start_seconds"] - timeline[-1].offset) * 30)
                     - clip.get("voiceover_intro", {}).get("duration_frames", 0))
    return edits


def _prepare(input_dir, overrides):
    """Validate every saved interval before starting the first encode."""
    source, files, metadata, transcript, logo = _inputs(input_dir, overrides)
    clips = metadata["clips"]
    ranges = normalize_ranges([{"start": c["start_seconds"], "end": c["end_seconds"]} for c in clips])
    requested = metadata.get("requested_clips")
    if requested is not None and validate_clip_count(requested) < len(clips):
        raise RenderError("Invalid saved clip count.")
    cues = saved_cues(transcript)
    plans = []
    for index, (clip, interval) in enumerate(zip(clips, ranges), 1):
        start, end = interval["start"], interval["end"]
        local = clip_cues(cues, start, end)
        if not local:
            for extra in transcript.get("supplements", []):
                if (extra["start_seconds"], extra["end_seconds"]) == (start, end):
                    local = clip_cues(saved_cues(extra), start, end)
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
        plans.append((clip, start, end, settings))
    return source, plans, transcript, requested


def render_saved(input_dir, output_dir, overrides):
    try:
        source, plans, transcript, requested = _prepare(input_dir, overrides)
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise RenderError("Invalid saved metadata.json or transcript.json.") from exc
    with tempfile.TemporaryDirectory(prefix="osc-reuse-") as temp:
        stage = Path(temp)
        records = []
        for clip, start, end, settings in plans:
            record = render_interval(source, stage, start, end, **settings)
            if ("speaker_focus" not in overrides and clip.get("speaker_turns_source") == "auto"
                    and "diarization" in clip and not settings.get("speaker_focus", {}).get("auto")):
                record.update(speaker_turns_source="auto", diarization=clip["diarization"])
            if "typography_plan" in clip and "typography_plan" not in overrides:
                record["typography_plan_source"] = "saved"
            if "voiceover_intro" in record and "voiceover" not in overrides:
                record["voiceover_intro"]["script_source"] = "saved"
            saved_count = clip["caption_count"] - clip.get("voiceover_intro", {}).get("caption_count", 0)
            if record["caption_count"] - record.get("voiceover_intro", {}).get("caption_count", 0) != saved_count:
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
        finish_render(stage, output_dir, records, transcript, requested)
