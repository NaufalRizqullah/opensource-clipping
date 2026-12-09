"""Render one local MP4 on the CPU for a Starwish job."""

import argparse
import errno
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from bgm import BGM_MODES, BGM_TRACK, BGM_VOLUME, music_input_and_filter, validate_bgm_mode
from caption_timing import ASPECT_RATIOS, DEFAULT_RENDER_HEIGHT, RENDER_HEIGHTS, prepend_hook_cues, render_dimensions, validate_subtitle_mode, write_captions, write_thumbnail_title
from clip_ranges import normalize_hook
from dynamic_split import layout_at, layout_filter, sample_layout, write_layout_commands
from framing import DEFAULT_TRACK_DEADZONE, position_at, sample_positions, smooth_positions, validate_face_tracking, validate_track_deadzone, write_crop_commands
from watermark import DEFAULT_OPACITY, DEFAULT_POSITION, POSITIONS, drawtext_filter, normalize_watermark


FFMPEG = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror"]
# Accept only local MP4/MOV demuxer input. Never follow references to other files.
MP4_INPUT = ["-protocol_whitelist", "file", "-f", "mov", "-enable_drefs", "0"]
SAR = "if(gt(sar,0),sar,1)"


class RenderError(Exception):
    pass


def run_media(command, stage, *, cwd=None):
    with tempfile.TemporaryFile() as errors:
        completed = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=errors, cwd=cwd)
        if completed.returncode:
            errors.seek(max(0, errors.tell() - 2048))
            detail = errors.read().decode("utf-8", errors="replace").strip()
            message = f"{stage} failed (exit {completed.returncode})."
            raise RenderError(f"{message}\n{detail}" if detail else message)
    return completed.stdout


def probe(path):
    entries = "format=duration:stream=index,codec_type,codec_name,width,height,duration:stream_disposition=attached_pic"
    options = MP4_INPUT if path.suffix.lower() == ".mp4" else []
    return json.loads(run_media([
        "ffprobe", "-v", "error", *options, "-show_entries", entries, "-of", "json", str(path)
    ], "Media inspection"))


def video_stream(media):
    for stream in media.get("streams", ()):
        if stream.get("codec_type") == "video" and not stream.get("disposition", {}).get("attached_pic"):
            return stream
    raise RenderError("No video track found.")


def duration(media, video):
    for value in (video.get("duration"), media.get("format", {}).get("duration")):
        if value not in (None, "N/A"):
            seconds = float(value)
            if math.isfinite(seconds) and seconds > 0:
                return seconds
    raise RenderError("The video duration is unavailable.")


def finish_render(stage, output_dir, records, transcript=None, requested_clips=None):
    metadata = stage / "metadata.json"
    manifest = {**records[0], "clips": records}
    if requested_clips is not None:
        manifest.update(requested_clips=requested_clips, returned_clips=len(records))
        if len(records) < requested_clips:
            manifest["shortfall_reason"] = "Fewer non-overlapping 20-60 second candidates were available in the shortlist."
    names = [record[field] for record in records for field in ("video", "thumbnail", "subtitle") if record.get(field)]
    if transcript is not None:
        manifest["transcript"] = "transcript.json"
        (stage / "transcript.json").write_text(json.dumps(transcript, ensure_ascii=False) + "\n", encoding="utf-8")
        names.append("transcript.json")
    metadata.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    output_dir.mkdir(parents=True, exist_ok=True)
    # Jobs may mount /tmp and /job/output on different filesystems. Deliver metadata last.
    created = []
    try:
        for name in [*names, metadata.name]:
            dest = output_dir / name
            try:
                os.link(stage / name, dest)
            except OSError as exc:
                if exc.errno != errno.EXDEV:
                    raise
                with (stage / name).open("rb") as src, dest.open("xb") as target:
                    created.append(dest)
                    shutil.copyfileobj(src, target)
            else:
                created.append(dest)
    except OSError:
        for dest in created:
            dest.unlink()
        raise


def hook_media_args(source, seek, main_length, video_index, has_audio, hook, frames, vf):
    """Seek independently into the same MP4; join dialogue before the single music mix."""
    # Keep the frame already on screen at the hook start, even when that point
    # falls after the last frame timestamp of a low-frame-rate source.
    inputs = ["-threads", "2", "-ss", f'{seek + hook["start"]:.6f}', "-noaccurate_seek", *MP4_INPUT, "-i", str(source),
              "-threads", "2", "-ss", f"{seek:.6f}", "-t", f"{main_length:.6f}", *MP4_INPUT, "-i", str(source)]
    intro_duration = frames / 30
    # A few pixels of chroma separation on the last four intro frames. Keep the
    # subtitle/watermark layer downstream so its lettering stays sharp.
    graph = [
        f"[0:{video_index}]tpad=stop_mode=clone:stop=1,fps=30:start_time=0,trim=end_frame={frames},"
        f"chromashift=cbh=4:crh=-4:enable='gte(n,{max(0, frames - 4)})'[intro]",
        f"[1:{video_index}]setpts=PTS-STARTPTS,fps=30[main]",
        f"[intro][main]concat=n=2:v=1:a=0,setpts=N/(30*TB),{vf}[outv]",
    ]
    mapping = ["-map", "[outv]"]
    if has_audio:
        for i, length in enumerate((intro_duration, main_length)):
            stop = hook["end"] - hook["start"] if i == 0 else main_length
            graph.append(f"[{i}:a:0]atrim=start=0:end={stop:.6f},aresample=async=1:first_pts=0,apad,atrim=duration={length:.6f},"
                         f"asetpts=PTS-STARTPTS[a{i}]")
        graph.append("[a0][a1]concat=n=2:v=0:a=1[outa]")
        mapping += ["-map", "[outa]"]
    return [*inputs, "-filter_complex_threads", "2", "-filter_complex", ";".join(graph), *mapping]


def render_interval(source, stage, start, end, *, source_offset=0.0, index=1, captions=(),
                    font_style="CLASSIC", thumbnail_title=None, ratio="9:16", watermark=None,
                    render_height=DEFAULT_RENDER_HEIGHT, bgm_mode="off", hook=None, face_tracking=False, dynamic_split=False,
                    track_deadzone=DEFAULT_TRACK_DEADZONE, subtitle_mode="karaoke"):
    validate_subtitle_mode(subtitle_mode)
    validate_face_tracking(face_tracking, ratio)
    validate_face_tracking(dynamic_split, ratio, "dynamic_split")
    validate_track_deadzone(track_deadzone)
    validate_bgm_mode(bgm_mode)
    width, height = render_dimensions(ratio, render_height)
    if watermark is not None:
        watermark = normalize_watermark(watermark)
    if not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end:
        raise RenderError("Use a finite interval with 0 <= start < end (seconds).")
    if not math.isfinite(source_offset) or not 0 <= source_offset <= start:
        raise RenderError("The source section does not include the requested start.")
    source = source.resolve()
    if source.suffix.lower() != ".mp4" or not source.is_file():
        raise RenderError("Provide a local MP4 file.")
    media = probe(source)
    original = video_stream(media)
    if end - source_offset > duration(media, original):
        raise RenderError("The requested end exceeds the source video duration.")
    has_audio = any(s["codec_type"] == "audio" for s in media["streams"])
    main_length = end - start
    length = main_length
    if hook is not None:
        hook = normalize_hook(hook)
        if hook["end"] > main_length + 1e-9:
            raise RenderError(f"Hook end exceeds the duration of clip {index} ({main_length:.3f} seconds).")
        hook_frames = math.floor((hook["end"] - hook["start"]) * 30 + 0.5)
        hook_duration = hook_frames / 30
        captions = prepend_hook_cues(captions, hook, hook_duration)
        length += hook_duration

    suffix = "" if index == 1 else f"_{index}"
    clip = stage / f"clip{suffix}.mp4"
    thumb = stage / f"thumbnail{suffix}.jpg"
    crop = (f"w='max(2,trunc(min(iw,ih*{width}/{height}/{SAR})/2)*2)':"
            f"h='max(2,trunc(min(ih,iw*{SAR}*{height}/{width})/2)*2)'")
    scale = f"scale={width}:{height},setsar=1,fps=30"
    frame_filter = f"crop={crop},{scale}"
    vf = frame_filter
    subtitle = None
    encode_options = {}
    seek = start - source_offset
    tracking_path = []
    face_samples = 0
    layouts = []
    if dynamic_split:
        layouts = sample_layout(source, seek, main_length, original["index"], FFMPEG, MP4_INPUT, track_deadzone=track_deadzone)
        commands = stage / f"layout{suffix}.txt"
        write_layout_commands(layouts, commands, main_length, hook, hook_duration if hook else 0)
        initial = layout_at(layouts, hook["start"] if hook else 0)
        vf = layout_filter(width, height, SAR, initial, commands.name)
        encode_options["cwd"] = stage
    elif face_tracking:
        centers, aspect = sample_positions(source, seek, main_length, original["index"], FFMPEG, MP4_INPUT)
        face_samples = sum(x is not None for x in centers)
        crop_fraction = (width / height) / aspect
        if crop_fraction < 1:
            tracking_path = smooth_positions(centers, crop_fraction)
        if tracking_path:
            commands = stage / f"framing{suffix}.txt"
            write_crop_commands(tracking_path, commands, main_length, hook, hook_duration if hook else 0)
            vf = (f"setpts=PTS-STARTPTS,sendcmd=f={commands.name},crop@follow={crop}:"
                  f"x='iw*{tracking_path[0]:.9f}-ow/2',{scale}")
            encode_options["cwd"] = stage
    if watermark:
        vf += "," + drawtext_filter(watermark, stage, width, height)
        encode_options["cwd"] = stage
    if captions:
        srt, ass = clip.with_suffix(".srt"), clip.with_suffix(".ass")
        write_captions(captions, srt, ass, font_style, ratio, subtitle_mode)
        if subtitle_mode != "off":
            # The ASS events use clip-relative time. Only a generated basename enters this filter.
            vf += f",setpts=PTS-STARTPTS,ass=filename={ass.name}"
            encode_options["cwd"] = stage
        subtitle = srt.name
    if hook is None:
        media_args = ["-threads", "2", "-ss", f"{seek:.6f}", *MP4_INPUT, "-i", str(source),
                      "-map", f"0:{original['index']}", "-map", "0:a:0?", "-vf", vf]
    else:
        media_args = hook_media_args(source, seek, main_length, original["index"], has_audio, hook, hook_frames, vf)
    run_media([
        *FFMPEG, "-filter_threads", "2", *media_args, "-t", f"{length:.6f}", "-map_metadata", "-1", "-map_chapters", "-1",
        "-c:v", "libx264", "-threads", "2", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(clip),
    ], "CPU clip encoding", **encode_options)
    if bgm_mode != "off":
        mixed = clip.with_suffix(".mix.mp4")
        run_media([*FFMPEG, *MP4_INPUT, "-i", str(clip), *music_input_and_filter(bgm_mode, has_audio, length),
                   "-t", f"{length:.6f}", "-map", "0:v:0", "-map", "[a_out]", "-c:v", "copy",
                   "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(mixed)], "BGM mixing")
        mixed.replace(clip)
    result = probe(clip)
    video = video_stream(result)
    actual = duration(result, video)
    audio = next((s for s in result["streams"] if s["codec_type"] == "audio"), None)
    if (video["width"], video["height"], video["codec_name"]) != (width, height, "h264"):
        raise RenderError("The rendered video has unexpected dimensions or codec.")
    if (has_audio or bgm_mode != "off") and (audio is None or audio["codec_name"] != "aac"):
        raise RenderError("The rendered audio track is missing or has the wrong codec.")
    if abs(actual - length) > 0.1:
        raise RenderError("The rendered duration does not match the requested interval.")
    run_media([*FFMPEG, "-i", str(clip), "-map", "0:v:0", "-map", "0:a:0?", "-f", "null", "-"],
              "Clip decode verification")
    if thumbnail_title or watermark:
        # Generate the cover from the source to keep the video watermark off the JPEG.
        seek = start - source_offset
        cover_time = min(5, main_length / 2) if thumbnail_title else 0
        vf = frame_filter
        if layouts:
            vf = layout_filter(width, height, SAR, layout_at(layouts, cover_time))
        elif tracking_path:
            x = position_at(tracking_path, cover_time)
            vf = f"crop={crop}:x='iw*{x:.9f}-ow/2',{scale}"
        if thumbnail_title:
            title_track = thumb.with_suffix(".ass")
            write_thumbnail_title(title_track, thumbnail_title, font_style, ratio)
            seek += cover_time
            vf += f",setpts=PTS-STARTPTS,drawbox=color=black@0.5:t=fill,ass=filename={title_track.name}"
        run_media([*FFMPEG, "-ss", f"{seek:.6f}", *MP4_INPUT, "-i", str(source), "-map", f"0:{original['index']}",
                   "-vf", vf, "-frames:v", "1", "-q:v", "2", str(thumb)], "Thumbnail encoding", cwd=stage)
    else:
        run_media([*FFMPEG, "-i", str(clip), "-map", "0:v:0", "-frames:v", "1", "-q:v", "2", str(thumb)],
                  "Thumbnail encoding")
    image = video_stream(probe(thumb))
    if (image["codec_name"], image["width"], image["height"]) != ("mjpeg", width, height):
        raise RenderError("The thumbnail failed verification.")
    return {
        "start_seconds": start, "end_seconds": end, "duration_seconds": actual,
        "ratio": ratio, "render_height": render_height, "width": width, "height": height, "has_audio": audio is not None,
        "bgm_mode": bgm_mode,
        "face_tracking": face_tracking,
        **({"dynamic_split": True, "framing": "dynamic_split", "track_deadzone": track_deadzone} if dynamic_split else {}),
        **({"framing": "face" if tracking_path else "center", "samples_with_face": face_samples}
           if face_tracking and not dynamic_split else {}),
        **({"hook": {**hook, "duration_seconds": hook_duration}} if hook else {}),
        **({"bgm_track": BGM_TRACK, "bgm_volume": BGM_VOLUME} if bgm_mode != "off" else {}),
        "font_style": font_style, "subtitle_mode": subtitle_mode, "thumbnail_title": thumbnail_title,
        **({"watermark": watermark} if watermark else {}),
        "video": clip.name, "thumbnail": thumb.name, "subtitle": subtitle, "caption_count": len(captions),
        "word_timed_cues": sum(bool(c.words) for c in captions),
    }


def render(source, output_dir, start, end, ratio="9:16", watermark=None, render_height=DEFAULT_RENDER_HEIGHT,
           bgm_mode="off", hook=None, face_tracking=False, dynamic_split=False, track_deadzone=DEFAULT_TRACK_DEADZONE):
    with tempfile.TemporaryDirectory(prefix="cpu-video-render-") as temp:
        stage = Path(temp)
        record = render_interval(source, stage, start, end, ratio=ratio, watermark=watermark,
                                 render_height=render_height, bgm_mode=bgm_mode, hook=hook, face_tracking=face_tracking,
                                 dynamic_split=dynamic_split, track_deadzone=track_deadzone)
        finish_render(stage, output_dir, [record])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ratio", choices=ASPECT_RATIOS, default="9:16")
    parser.add_argument("--bgm-mode", choices=BGM_MODES, default="off")
    parser.add_argument("--face-tracking", action="store_true", help="Follow a face horizontally in 9:16 output.")
    parser.add_argument("--dynamic-split", action="store_true", help="Stack two face crops when multiple faces share a 9:16 shot.")
    parser.add_argument("--track-deadzone", type=float, default=DEFAULT_TRACK_DEADZONE,
                        help="Dynamic split motion tolerance as a fraction of the 9:16 crop width.")
    parser.add_argument("--hook", nargs=2, metavar=("START", "END"),
                        help="Prepend this clip-relative teaser, e.g. --hook 00:43.201 00:45.801.")
    parser.add_argument("--render-height", type=int, choices=RENDER_HEIGHTS, default=DEFAULT_RENDER_HEIGHT,
                        help="Short edge of the output MP4 and JPEG in pixels (default: 1080).")
    parser.add_argument("--watermark-text", help="Optional text to place on the video.")
    parser.add_argument("--watermark-position", choices=POSITIONS, default=DEFAULT_POSITION)
    parser.add_argument("--watermark-opacity", type=int, default=DEFAULT_OPACITY,
                        help="Text opacity in percent (1–100, default 70).")
    parser.add_argument("--start", type=float, default=0.2, help="Start time in seconds")
    parser.add_argument("--end", type=float, default=59.6, help="End time in seconds")
    args = parser.parse_args()
    watermark = None if args.watermark_text is None else {
        "text": args.watermark_text, "position": args.watermark_position, "opacity": args.watermark_opacity,
    }
    try:
        hook = dict(zip(("start", "end"), args.hook)) if args.hook else None
        render(args.input, args.output_dir, args.start, args.end, args.ratio, watermark, args.render_height,
               args.bgm_mode, hook, args.face_tracking, args.dynamic_split, args.track_deadzone)
    except (RenderError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    except OSError as exc:
        parser.exit(1, f"Workspace error: {exc.strerror or type(exc).__name__}.\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
