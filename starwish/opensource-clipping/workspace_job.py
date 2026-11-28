"""Entry point installed next to render.py on the Starwish workspace VM."""

import json
import math
from dataclasses import asdict, replace
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from clip_ranges import normalize_ranges
from caption_sources import WhisperTranscriber, get_youtube_track
from caption_timing import clip_cues
from render import FFMPEG, MP4_INPUT, RenderError, finish_render, probe, render_interval, run_media


def download_section(video_id, source_path, start, end):
    # Decode from the exact padded boundary; stream-copy can start at an earlier keyframe.
    section_start = max(0, math.floor(start) - 5)
    section_end = math.ceil(end) + 5
    args = [
        sys.executable, "-m", "yt_dlp", "--ignore-config", "--no-playlist", "--no-cache-dir", "--no-progress",
        "--js-runtimes", "node", "--match-filters", "!is_live", "--download-sections",
        f"*{section_start}-{section_end}",
    ]
    if section_start:
        args.append("--force-keyframes-at-cuts")
    args.extend([
        "-f", "bv[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720][ext=mp4]/bv[height<=720][ext=mp4]+ba/bv[height<=720][ext=mp4]",
        "-S", "vcodec:h264,acodec:aac",
        "--merge-output-format", "mp4", "-o", str(source_path.with_suffix(".%(ext)s")),
        "--", "https://www.youtube.com/watch?v=" + video_id,
    ])
    result = subprocess.run(args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if result.returncode or not source_path.is_file():
        raise RenderError("Public YouTube section unavailable. Submit an authorized MP4 attachment instead.")
    return section_start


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


def prepare_transcript(video_id, attached, stage, model, language):
    if video_id is not None:
        cues, detected, origin = get_youtube_track(video_id, stage, language)
        if cues:
            return cues, detected, origin, "full_source"
        # Transcribe the complete audio-only stream once so later highlights can reuse it.
        # If only combined video/audio is offered, use the already requested sections.
        audio = stage / "whole-audio.media"
        fetch = subprocess.run([
            sys.executable, "-m", "yt_dlp", "--ignore-config", "--no-playlist", "--no-cache-dir",
            "--js-runtimes", "node", "--match-filters", "!is_live", "-f", "ba[ext=m4a]/ba",
            "-o", str(audio), "--", "https://www.youtube.com/watch?v=" + video_id,
        ], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if fetch.returncode or not audio.is_file():
            return [], language, "none", "requested_ranges"
    else:
        audio = attached
        if not any(s.get("codec_type") == "audio" for s in probe(audio).get("streams", [])):
            return [], None, "none", "full_source"
    cues, detected = transcribe_audio(model, audio, stage, language)
    return cues, detected, model.source, "full_source"


def to_source_clock(cue, offset):
    words = tuple(replace(w, start=w.start + offset, end=w.end + offset) for w in cue.words)
    return replace(cue, start=cue.start + offset, end=cue.end + offset, words=words)


def process(input_dir, output_dir, video_id, ranges=None, subtitle_language=None):
    intervals = normalize_ranges([{"start": 0.2, "end": 59.6}] if ranges is None else ranges)
    files = [p for p in input_dir.rglob("*") if p.is_file() or p.is_symlink()]
    if video_id is None:
        if (len(files) != 1 or files[0].is_symlink() or files[0].suffix.lower() != ".mp4"
                or not files[0].resolve().is_relative_to(input_dir.resolve())):
            raise RenderError("Attach one MP4 or provide the youtube_url parameter.")
    elif files or not isinstance(video_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise RenderError("Choose exactly one source: an MP4 or a supported public YouTube video.")
    with tempfile.TemporaryDirectory(prefix="cpu-video-job-") as temp:
        stage = Path(temp)
        source = files[0] if files else stage / "source.mp4"
        model = WhisperTranscriber()
        cues, language, origin, scope = prepare_transcript(video_id, source, stage, model, subtitle_language)
        transcript = {"timebase": "absolute_source_seconds", "coverage": scope, "source": origin,
                      "language": language, "cues": [asdict(c) for c in cues], "supplements": []}
        records = []
        for index, interval in enumerate(intervals, start=1):
            start, end = interval["start"], interval["end"]
            source_offset = 0
            if video_id is not None:
                source_offset = download_section(video_id, source, start, end)
            local = clip_cues(cues, start, end)
            clip_origin, clip_language = origin, language
            if not local and (scope == "requested_ranges" or origin.startswith("youtube_")):
                has_audio = any(s.get("codec_type") == "audio" for s in probe(source).get("streams", []))
                if has_audio:
                    extra, clip_language = transcribe_audio(model, source, stage, subtitle_language or language,
                                                           local_start=start - source_offset, length=end - start)
                    absolute = [to_source_clock(c, start) for c in extra]
                    local = clip_cues(absolute, start, end)
                    clip_origin = model.source
                    transcript["supplements"].append({"source": clip_origin, "language": clip_language,
                        "start_seconds": start, "end_seconds": end, "cues": [asdict(c) for c in absolute]})
            record = render_interval(source, stage, start, end, source_offset=source_offset, index=index,
                                     captions=local)
            record.update(caption_source=clip_origin, caption_language=clip_language,
                          caption_timebase="clip_seconds", word_timed_cues=sum(bool(c.words) for c in local))
            records.append(record)
            if video_id is not None:
                source.unlink()
        finish_render(stage, output_dir, records, transcript)


if __name__ == "__main__":
    try:
        job = json.load(sys.stdin)
        process(Path("/job/input"), Path("/job/output"), job["video_id"], job.get("ranges"),
                job.get("subtitle_language"))
    except (RenderError, ValueError, OSError) as exc:
        sys.exit(f"Render failed: {exc}")
    print("STARWISH_CPU_CLIP_COMPLETE")
