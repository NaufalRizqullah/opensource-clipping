"""Entry point installed next to render.py on the Starwish workspace VM."""

import json
import math
import os
from dataclasses import asdict, replace
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from bgm import BGM_MOODS, BGM_TRACK, BGM_VOLUME_PERCENT, pick_track, validate_bgm_settings
from broll_placement import dialogue_windows
from framing import DEFAULT_TRACK_DEADZONE, validate_face_tracking, validate_speaker_focus, validate_track_deadzone
from voiceover import validate_voiceover
from media_parts import join_parts
from silence_trim import kept_spans, pause_candidates, retime_cues, validate_silence_trim
from clip_ranges import WHITE_FLASH_FRAMES, hook_timeline, normalize_broll, normalize_ranges, validate_clip_count, validate_hook_v2, validate_reuse
from hook_v2 import candidates as hook_candidates
from social_metadata import SOCIAL_FIELDS
from kinetic import candidates as typography_candidates, render_settings, validate_text_settings
from video_effects import effect_settings
from video_quality import VideoQuality
from watermark import normalize_watermark, take_logo
from caption_sources import WhisperTranscriber
from caption_timing import DEFAULT_RENDER_HEIGHT, clip_cues, saved_cues, shift_cue, validate_font_style, validate_render_size, validate_subtitle_mode
from render import FFMPEG, MP4_INPUT, RenderError, duration, finish_render, probe, render_interval, run_media, video_stream


TOOL_OUTPUT = Path("/job/tool-output")


def report_stage(stage):
    if dest := os.environ.get("OSC_RENDER_RECEIPT"):
        pending = Path(dest + ".new")
        pending.write_text(f"running {stage}\n", encoding="ascii")
        pending.replace(dest)


def tool_media(video_id, stage):
    candidates = list(TOOL_OUTPUT.glob(f"*/{video_id}.mp4"))
    candidates.extend(TOOL_OUTPUT.glob(f"*/{video_id}.parts.json"))
    if len(candidates) != 1:
        raise RenderError("The private YouTube download did not deliver the requested MP4.")
    source, = candidates
    if not source.is_file() or source.is_symlink() or source.parent.is_symlink():
        raise RenderError("Invalid private downloader output.")
    if source.suffix == ".json":
        assembled = stage / (video_id + ".mp4")
        join_parts(source, video_id, assembled)
        captions = source.with_name("captions.json")
        if captions.is_file() and not captions.is_symlink():
            shutil.copyfile(captions, stage / "captions.json")
        return assembled
    return source


def choose_highlights(cues, stage, count, *, social_video_id=None):
    if not cues:
        raise RenderError("Automatic selection needs speech or captions across the full video.")
    transcript = "\n".join(f"[{cue.start:.3f} - {cue.end:.3f}] {' '.join(cue.text.split())}" for cue in cues)
    output = stage / "selection.json"
    command = [sys.executable, str(Path(__file__).with_name("qwen_worker.py")), str(output), str(count)]
    if social_video_id is not None:
        command.append(social_video_id)
    result = subprocess.run(command, input=transcript, text=True, encoding="utf-8")
    if result.returncode or not output.is_file():
        raise RenderError("Qwen could not select a highlight. See the workspace log.")
    return json.loads(output.read_text(encoding="utf-8"))


def plan_music(excerpts, stage):
    """Use one Qwen process for all requested intervals, preserving clip order."""
    choices = [None] * len(excerpts)
    if any(text.strip() for text in excerpts):
        output = stage / "bgm-moods.json"
        command = [sys.executable, str(Path(__file__).with_name("qwen_worker.py")), str(output), "bgm_mood"]
        # Bound the prompt even for very long or malformed captions.
        samples = [text if len(text) <= 4000 else text[:2000] + " … " + text[-2000:] for text in excerpts]
        try:
            result = subprocess.run(command, input=json.dumps(samples, ensure_ascii=False), text=True, encoding="utf-8")
            selected = json.loads(output.read_text(encoding="utf-8")) if not result.returncode else None
            if isinstance(selected, list) and len(selected) == len(excerpts):
                choices = selected
        except (OSError, ValueError):
            pass  # Music is optional. Report the fallback separately on each clip.
    tracks = []
    for text, mood in zip(excerpts, choices):
        if text.strip() and mood in BGM_MOODS:
            tracks.append(pick_track(mood, "qwen"))
        else:
            name, detail = pick_track("chill", "fallback")
            detail["bgm_mood_warning"] = "Qwen mood unavailable." if text.strip() else "No dialogue in this clip."
            tracks.append((name, detail))
    return tracks


def add_social_drafts(records, excerpts, stage, video_id=None):
    """Share one worker across manual intervals without touching the edited timeline."""
    output = stage / "social-drafts.json"
    if not any(text.strip() for text in excerpts):
        for record in records:
            record["social_metadata_warnings"] = ["No dialogue in this clip."]
        return
    command = [sys.executable, str(Path(__file__).with_name("qwen_worker.py")), str(output), "social_metadata"]
    try:
        result = subprocess.run(command, input=json.dumps({"excerpts": excerpts, "video_id": video_id}),
                                text=True, encoding="utf-8")
        drafts = json.loads(output.read_text(encoding="utf-8")) if not result.returncode else None
    except (OSError, ValueError):
        drafts = None
    # A partial batch cannot be reliably matched to the already rendered files.
    if (not isinstance(drafts, list) or len(drafts) != len(records)
            or not all(isinstance(d, dict) for d in drafts)):
        for record in records:
            record["social_metadata_warnings"] = ["Qwen metadata generation was unavailable."]
        return
    for record, draft in zip(records, drafts):
        record.update({k: draft[k] for k in SOCIAL_FIELDS if k in draft})


def transcribe_audio(model, media_path, stage, language, *, local_start=0, length=None):
    """Keep decoded audio aligned to the media clock, including an initially delayed audio track."""
    wav = stage / "asr.wav"
    options = MP4_INPUT if media_path.suffix.lower() == ".mp4" else ["-protocol_whitelist", "file"]
    command = [*FFMPEG, "-ss", str(local_start), *options, "-i", str(media_path), "-map", "0:a:0"]
    if length is not None:
        command.extend(["-t", str(length)])
    run_media([*command, "-af", "aresample=16000:async=1:first_pts=0", "-ac", "1", "-c:a", "pcm_s16le",
               "-y", str(wav)], "Speech audio extraction")
    try:
        return model.transcribe(wav, language)
    finally:
        wav.unlink(missing_ok=True)


def plan_trim(source, start, end, cues, stage):
    length = end - start
    frames = math.ceil(length * 30)
    candidates = []
    if cues and any(s["codec_type"] == "audio" for s in probe(source)["streams"]):
        candidates = pause_candidates(source, start, length, cues, MP4_INPUT)
    cuts = []
    if candidates:
        with tempfile.TemporaryDirectory(dir=stage) as temp:
            output = Path(temp) / "cuts.json"
            run = subprocess.run([sys.executable, str(Path(__file__).with_name("qwen_worker.py")), str(output), "silence_trim"],
                                 input=json.dumps({"candidates": candidates, "frames": frames}), text=True, encoding="utf-8")
            if run.returncode or not output.is_file():
                raise RenderError("Qwen could not select keep_segments. See the workspace log.")
            cuts = json.loads(output.read_text(encoding="utf-8"))
        if cuts != [c["gap"] for c in candidates if c["gap"] in cuts]:
            raise RenderError("Qwen selected an interval outside the verified pauses.")
    segments = [{"start_time": round(start + a / 30, 6), "end_time": round(min(end, start + b / 30), 6)}
                for a, b in kept_spans(0, frames, cuts)]
    return cuts, {"silence_trim": True, "keep_segments": segments, "pause_candidates": len(candidates),
                  "trim_model": "Qwen/Qwen3-4B-GGUF" if candidates else None}


def plan_typography(cues, stage):
    words = typography_candidates(cues)[:192]
    worker = Path(__file__).with_name("qwen_worker.py")
    if not words or not worker.is_file():
        return None
    request = {"words": words, "dialogue": " ".join(c.text for c in cues)[:4000]}
    with tempfile.TemporaryDirectory(dir=stage) as temp:
        output = Path(temp) / "plan.json"
        try:
            subprocess.run([sys.executable, str(worker), str(output), "typography"],
                           input=json.dumps(request), text=True, encoding="utf-8", check=True)
            plan = json.loads(output.read_text(encoding="utf-8"))
            validate_text_settings({"typography_plan": plan})
        except (subprocess.CalledProcessError, OSError, ValueError):
            print("Typography selection unavailable. Using local keywords.", file=sys.stderr)
            return None
        if any(item["kata_utama"] not in words for item in plan):
            return None
        return plan or None


def plan_micro_hooks(cues, length, stage):
    options = hook_candidates(cues, length)
    if not options:
        return {"items": [], "duration_seconds": 0, "reason": "No caption-aligned excerpt of 3–6 seconds."}
    with tempfile.TemporaryDirectory(dir=stage) as temp:
        output = Path(temp) / "micro-hooks.json"
        command = [sys.executable, str(Path(__file__).with_name("qwen_worker.py")), str(output), "hook_v2"]
        run = subprocess.run(command, input=json.dumps(options, ensure_ascii=False), text=True, encoding="utf-8")
        if run.returncode or not output.is_file():
            raise RenderError("Qwen could not complete Hook V2 selection. See the workspace log.")
        ids = json.loads(output.read_text(encoding="utf-8"))
    if (not isinstance(ids, list) or len(ids) > 3
            or any(type(i) is not int or not 0 <= i < len(options) for i in ids) or len(set(ids)) != len(ids)):
        raise RenderError("Qwen returned invalid Hook V2 selections.")
    items = [{key: options[i][key] for key in ("start", "end", "text")} for i in ids]
    timeline = hook_timeline(items, length, flash_frames=WHITE_FLASH_FRAMES)
    return {"items": items, "timebase": "clip_seconds", "model": "Qwen/Qwen3-4B-GGUF",
            "duration_seconds": timeline[-1].offset, "transition": "white_flash",
            "transition_frames": WHITE_FLASH_FRAMES, "transition_sound": "rising_sweep",
            **({"reason": "Fewer than three distinct, eligible moments were selected."} if len(ids) < 3 else {})}


def plan_broll(cues, length, cuts, broll, stage):
    edited = retime_cues(cues, cuts) if cuts else cues
    length -= sum(end - start for start, end in cuts) / 30
    windows = dialogue_windows(edited, length, broll["duration"])
    if not windows:
        return None, {"reason": "No eligible dialogue window."}
    with tempfile.TemporaryDirectory(dir=stage) as temp:
        output = Path(temp) / "placement.json"
        request = {"description": broll["description"], "windows": [w["dialogue"] for w in windows]}
        proc = subprocess.run([sys.executable, str(Path(__file__).with_name("qwen_worker.py")), str(output), "broll"],
                              input=json.dumps(request, ensure_ascii=False), text=True, encoding="utf-8")
        if proc.returncode or not output.is_file():
            raise RenderError("Qwen could not choose the B-roll position.")
        choice = json.loads(output.read_text(encoding="utf-8"))
    if type(choice) is not int or not -1 <= choice < len(windows):
        raise RenderError("Qwen returned an invalid B-roll position.")
    if choice == -1:
        return None, {"reason": "Qwen found no matching dialogue."}
    return windows[choice]["frame"], {"dialogue": windows[choice]["dialogue"]}


def prepare_transcript(video_id, source, stage, model, language):
    if video_id is not None:
        track_path = source.with_name("captions.json")
        if track_path.is_file() and not track_path.is_symlink():
            track = json.loads(track_path.read_text(encoding="utf-8"))
            cues = saved_cues(track)
            if cues:
                return cues, track["language"], track["source"]
    if not any(s.get("codec_type") == "audio" for s in probe(source).get("streams", [])):
        return [], None, "none"
    cues, detected = transcribe_audio(model, source, stage, language)
    return cues, detected, model.source


def process(input_dir, output_dir, video_id, ranges=None, subtitle_language=None, clips=None, font_style="CLASSIC",
            ratio="9:16", watermark=None, render_height=DEFAULT_RENDER_HEIGHT, bgm_mode="off", hook=None,
            face_tracking=False, dynamic_split=False, track_deadzone=DEFAULT_TRACK_DEADZONE, subtitle_mode="karaoke",
            silence_trim=False, hook_v2=False, broll=None, social_metadata=None,
            advanced_text=False, advanced_text_hook=False, typography_plan=None,
            video_sharpen=False, edge_glow=False, edge_glow_mode="smooth",
            bgm_track=None, bgm_volume_percent=BGM_VOLUME_PERCENT, bgm_mood=None, bgm_normalize=True,
            speaker_focus=None, voiceover=None, **quality_options):
    # Validate before any download, transcription or model work.
    VideoQuality(**quality_options)
    effects = effect_settings(video_sharpen, edge_glow, edge_glow_mode)
    text_settings = render_settings(advanced_text, advanced_text_hook, typography_plan)
    validate_hook_v2(hook_v2, hook)
    validate_silence_trim(silence_trim)
    validate_subtitle_mode(subtitle_mode)
    music = {"bgm_mode": bgm_mode, "bgm_volume_percent": bgm_volume_percent, "bgm_normalize": bgm_normalize}
    if bgm_track is not None:
        music["bgm_track"] = bgm_track
    if bgm_mood is not None:
        music["bgm_mood"] = bgm_mood
    validate_bgm_settings(music)
    mood = bgm_mood if bgm_mode != "off" and bgm_volume_percent else None
    validate_face_tracking(face_tracking, ratio)
    validate_face_tracking(dynamic_split, ratio, "dynamic_split")
    if speaker_focus is not None:
        validate_speaker_focus(speaker_focus, ratio)
    if voiceover is not None:
        validate_voiceover(voiceover)
    validate_track_deadzone(track_deadzone)
    validate_render_size(ratio, render_height)
    validate_font_style(font_style)
    automatic = video_id is not None and ranges is None
    if social_metadata is None:
        social_metadata = automatic
    if type(social_metadata) is not bool:
        raise ValueError("social_metadata must be a boolean.")
    if not automatic and clips is not None:
        raise ValueError("Use clips with a YouTube URL and omit manual ranges.")
    requested = validate_clip_count(1 if clips is None else clips) if automatic else None
    intervals = normalize_ranges(ranges) if ranges is not None else [{"start": 0.2, "end": 59.6}]
    files = [p for p in input_dir.rglob("*") if p.is_file() or p.is_symlink()]
    logo = None
    if watermark is not None:
        watermark = normalize_watermark(watermark, short_edge=render_height)
        if "image" in watermark:
            logo = take_logo(files, input_dir, watermark["image"])
    insert = {}
    if broll is not None:
        broll = normalize_broll(broll)
        matches = [p for p in files if p.name == broll["file"]]
        if (len(matches) != 1 or matches[0].is_symlink() or not matches[0].is_file()
                or not matches[0].resolve().is_relative_to(input_dir.resolve())):
            raise RenderError("Attach exactly one MP4 matching broll.file.")
        insert = {"broll_file": matches[0], "broll_duration": broll["duration"]}
        files.remove(matches[0])
    if video_id is None:
        if (len(files) != 1 or files[0].is_symlink() or files[0].suffix.lower() != ".mp4"
                or not files[0].resolve().is_relative_to(input_dir.resolve())):
            raise RenderError("Attach one MP4 or provide the youtube_url parameter.")
    elif files or not isinstance(video_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise RenderError("Choose exactly one source: an MP4 or a supported public YouTube video.")
    with tempfile.TemporaryDirectory(prefix="cpu-video-job-", dir=output_dir.parent if video_id else None) as temp:
        stage = Path(temp)
        report_stage("source")
        source = files[0] if files else tool_media(video_id, stage)
        model = WhisperTranscriber()
        report_stage("captions")
        cues, language, origin = prepare_transcript(video_id, source, stage, model, subtitle_language)
        selections = []
        if automatic:
            # Release Whisper's GPU weights before starting the llama.cpp process.
            model.model = None
            # A final subtitle can extend past the last video frame. Keep the
            # candidates within the playable duration at our timestamp precision.
            media = probe(source)
            limit = math.floor(duration(media, video_stream(media)) * 1000) / 1000
            selection_cues = [replace(c, end=min(c.end, limit)) for c in cues if c.start < limit]
            report_stage("selecting")
            selections = choose_highlights(selection_cues, stage, requested,
                                           social_video_id=video_id if social_metadata else None)
            intervals = normalize_ranges([{"start": pick["start"], "end": pick["end"]} for pick in selections])
        transcript = {"timebase": "absolute_source_seconds", "coverage": "full_source", "source": origin,
                      "language": language, "cues": [asdict(c) for c in cues], "supplements": []}
        records = []
        excerpts = []
        plans = []
        for index, interval in enumerate(intervals, start=1):
            start, end = interval["start"], interval["end"]
            local = clip_cues(cues, start, end)
            clip_origin, clip_language = origin, language
            if not local and origin.startswith("youtube_"):
                has_audio = any(s.get("codec_type") == "audio" for s in probe(source).get("streams", []))
                if has_audio:
                    extra, clip_language = transcribe_audio(model, source, stage, subtitle_language or language,
                                                           local_start=start, length=end - start)
                    absolute = [shift_cue(c, start) for c in extra]
                    local = clip_cues(absolute, start, end)
                    clip_origin = model.source
                    transcript["supplements"].append({"source": clip_origin, "language": clip_language,
                        "start_seconds": start, "end_seconds": end, "cues": [asdict(c) for c in absolute]})
            style = interval.get("font_style", font_style)
            title = selections[index - 1]["title"] if automatic else interval.get("title")
            trim_meta = {}
            edits = {**text_settings, **effects, **quality_options}
            if logo is not None:
                edits["watermark_image"] = logo
            if text_settings and typography_plan is None and subtitle_mode != "off":
                model.model = None
                edits["plan_selector"] = plan_typography
            qwen_broll = broll is not None and broll.get("placement") == "qwen"
            if hook_v2 or silence_trim or qwen_broll:
                model.model = None
            if hook_v2:
                intro = plan_micro_hooks(local, end - start, stage)
                edits["micro_hooks"] = intro["items"]
            if silence_trim:
                cuts, trim_meta = plan_trim(source, start, end, local, stage)
                edits["cuts"] = cuts
            if (social_metadata and not automatic) or mood == "auto":
                # Use the edited main dialogue once, before adding any repeated hook.
                dialogue = retime_cues(local, edits["cuts"]) if edits.get("cuts") else local
                excerpts.append(" ".join(c.text for c in dialogue))
            clip_insert = insert
            if qwen_broll:
                frame, decision = plan_broll(local, end - start, edits.get("cuts", []), broll, stage)
                clip_insert = {} if frame is None else {**insert, "broll_start_frame": frame}
            settings = dict(index=index, captions=local, font_style=style, thumbnail_title=title,
                            **edits, **clip_insert)
            details = dict(caption_source=clip_origin, caption_language=clip_language,
                           caption_timebase="clip_seconds", **trim_meta)
            if qwen_broll:
                details["broll"] = {**broll, "applied": frame is not None, **decision}
            if hook_v2:
                details["hook_v2"] = intro
            if automatic:
                selection = selections[index - 1]
                details.update(rank=index, selection_mode="automatic", model="Qwen/Qwen3-4B-GGUF",
                               quantization="Q4_K_M", provider="llama.cpp",
                               title=selection["title"], reason=selection["reason"], viral_score=selection["viral_score"],
                               windows_evaluated=selection["windows_evaluated"])
                details.update({key: selection[key] for key in SOCIAL_FIELDS if key in selection})
            plans.append((start, end, settings, details))
        model.model = None
        if mood == "auto":
            report_stage("bgm-mood")
            tracks = plan_music(excerpts, stage)
        elif mood:
            tracks = [pick_track(mood, "manual") for _ in plans]
        else:
            tracks = [(bgm_track or BGM_TRACK, {}) for _ in plans]
        for (start, end, settings, details), (track, selection_info) in zip(plans, tracks, strict=True):
            report_stage(f"render-{settings['index']}")
            record = render_interval(source, stage, start, end, source_offset=0, ratio=ratio,
                                     watermark=watermark, render_height=render_height, bgm_mode=bgm_mode, hook=hook,
                                     bgm_track=track, bgm_volume_percent=bgm_volume_percent, bgm_normalize=bgm_normalize,
                                     face_tracking=face_tracking, dynamic_split=dynamic_split, track_deadzone=track_deadzone,
                                     subtitle_mode=subtitle_mode, speaker_focus=speaker_focus, voiceover=voiceover, **settings)
            if "broll" in details:
                details["broll"].update(record.get("broll", {}))
            record.update(details, **selection_info)
            records.append(record)
        if social_metadata and not automatic and excerpts:
            report_stage("social-metadata")
            add_social_drafts(records, excerpts, stage, video_id)
        finish_render(stage, output_dir, records, transcript, requested)


def run_job(input_dir, output_dir, job):
    params = dict(job)
    video_id = params.pop("video_id")
    validate_reuse(params)
    validate_bgm_settings(params)
    if params.pop("reuse", False):
        from reuse import render_saved

        if video_id is not None:
            raise ValueError("Reuse requires the original attached MP4.")
        return render_saved(input_dir, output_dir, params)
    return process(input_dir, output_dir, video_id, **params)


if __name__ == "__main__":
    try:
        run_job(Path("/job/input"), Path("/job/output"), json.load(sys.stdin))
    except (RenderError, ValueError, OSError) as exc:
        sys.exit(f"Render failed: {exc}")
    print("STARWISH_CPU_CLIP_COMPLETE")
