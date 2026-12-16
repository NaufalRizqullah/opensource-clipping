"""Render one local MP4 for a Starwish job."""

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
import zipfile

from bgm import (BGM_MODES, BGM_MOODS, BGM_TRACK, BGM_TRACKS, BGM_VOLUME_PERCENT,
                 music_input_and_filter, pick_track, studio_mix, validate_bgm)
from caption_timing import (ASPECT_RATIOS, DEFAULT_RENDER_HEIGHT, DEFAULT_WORDS_PER_SUB, RENDER_HEIGHTS,
                            prepend_hook_cues, render_dimensions, validate_subtitle_mode, validate_words_per_sub,
                            thumbnail_font, write_captions, write_thumbnail_title)
from ai_settings import provider_name
from clip_batch import (ARCHIVE_NAME, BatchLimit, DIRECT_CLIPS, DISK_LIMIT, MAX_FILE_BYTES, TIME_LIMIT,
                        media_names, media_timeout)
from kinetic import candidates as typography_candidates, local_plan, render_settings
from video_effects import GLOW_MODES, SHARPEN, effect_settings, glow_filter, glow_overlay, hook_cut_filter
from video_quality import ENCODERS, PRESETS, SCALE_ALGOS, VideoQuality
from voiceover import audio_intro, insert_cues, prepare_intro, validate_voiceover, video_intro
from clip_ranges import WHITE_FLASH_FRAMES, hook_timeline, normalize_hook
from studio_core import broll_module, hook_module, thumbnail_module, trim_module
from social_metadata import preview_records
from silence_trim import retime_cues, trim_filters
from dynamic_split import focus_layout, layout_at, layout_filter, sample_layout, write_layout_commands
from framing import (DEFAULT_TRACK_DEADZONE, position_at, sample_positions, smooth_positions,
                     validate_face_tracking, validate_speaker_focus, validate_track_deadzone, write_crop_commands)
from watermark import (DEFAULT_OPACITY, DEFAULT_POSITION, DEFAULT_SCALE, POSITIONS, drawtext_filter,
                       image_overlay, load_png, normalize_watermark)


FFMPEG = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror"]
# Accept only local MP4/MOV demuxer input. Never follow references to other files.
MP4_INPUT = ["-protocol_whitelist", "file", "-f", "mov", "-enable_drefs", "0"]
SAR = "if(gt(sar,0),sar,1)"


class RenderError(Exception):
    pass


def run_media(command, stage, *, cwd=None):
    with tempfile.TemporaryFile() as errors:
        timeout = media_timeout()
        try:
            completed = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=errors,
                                       cwd=cwd, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise BatchLimit(TIME_LIMIT) from None
        if completed.returncode:
            errors.seek(max(0, errors.tell() - 2048))
            detail = errors.read().decode("utf-8", errors="replace").strip()
            if timeout is not None and "No space left on device" in detail:
                raise BatchLimit(DISK_LIMIT)
            message = f"{stage} failed (exit {completed.returncode})."
            raise RenderError(f"{message}\n{detail}" if detail else message)
    return completed.stdout


def probe(path):
    entries = "format=duration:stream=index,codec_type,codec_name,width,height,duration,avg_frame_rate:stream_disposition=attached_pic"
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


def integrated_lufs(clip, seconds, *, muted_mix=None):
    """Meter the edited clip or its dialogue through the same mixer with a silent bed."""
    if seconds < 0.4:  # EBU R128 needs at least one 400 ms block.
        return None
    args = [*FFMPEG, *MP4_INPUT, "-i", str(clip)]
    graph = "[0:a:0]"
    if muted_mix is not None:
        args += ["-f", "lavfi", "-i", f"anullsrc=r=48000:cl=stereo:d={seconds:.6f}"]
        graph = studio_mix(muted_mix, seconds, 0) + ";[a_out]"
    graph += (f"atrim=duration={seconds:.6f},ebur128=metadata=1,"
              "ametadata=mode=print:key=lavfi.r128.I:file=-[meter]")
    data = run_media([*args, "-filter_complex", graph, "-map", "[meter]", "-f", "null", "-"],
                     "BGM loudness measurement")
    for line in reversed(data.splitlines()):
        if line.startswith(b"lavfi.r128.I="):
            value = float(line.split(b"=", 1)[1])
            return value if math.isfinite(value) and value > -70 else None
    return None


def mix_background_music(clip, length, mode, track, percent, *, has_audio, micro_hooks, normalize):
    gain = None
    report = {}
    if normalize and has_audio:
        original = integrated_lufs(clip, length)
        dialogue = integrated_lufs(clip, length, muted_mix=mode) if original is not None else None
        if dialogue is not None:
            # The music itself must not influence the dialogue reference. Bound
            # corrections for material close to the EBU absolute gate.
            gain = round(max(-6.0, min(6.0, original - dialogue)), 3)
            report = {"source_lufs": original, "dialogue_before_gain_lufs": dialogue, "gain_db": gain}
    mixed = clip.with_suffix(".mix.mp4")
    music = music_input_and_filter(mode, has_audio or bool(micro_hooks), length, track, percent, gain_db=gain)
    output = "[matched]" if gain is not None else "[a_out]"
    run_media([*FFMPEG, *MP4_INPUT, "-i", str(clip), *music,
               "-t", f"{length:.6f}", "-map", "0:v:0", "-map", output, "-c:v", "copy",
               "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(mixed)], "BGM mixing")
    mixed.replace(clip)
    if report:
        report["output_lufs"] = integrated_lufs(clip, length)
    elif normalize:
        report["skipped"] = "no_measurable_audio" if has_audio else "no_source_audio"
    return report


def finish_render(stage, output_dir, records, transcript=None, requested_clips=None, *, shortfall=None):
    if not records:
        raise RenderError(shortfall or "No complete clip to deliver.")
    metadata = stage / "metadata.json"
    manifest = {**records[0], "clips": records}
    if requested_clips is not None:
        manifest.update(requested_clips=requested_clips, returned_clips=len(records))
        if len(records) < requested_clips:
            manifest["shortfall_reason"] = shortfall or "Fewer non-overlapping 20-60 second candidates were available in the shortlist."
    names = [name for record in records[:DIRECT_CLIPS] for name in media_names(record)]
    extra = records[DIRECT_CLIPS:]
    if extra:
        manifest["clips_archive"] = ARCHIVE_NAME
        for record in extra:
            record["archive"] = ARCHIVE_NAME
    preview = preview_records(records)
    if preview:
        manifest["metadata_preview"] = "metadata_preview.json"
        (stage / "metadata_preview.json").write_text(
            json.dumps(preview, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        names.append("metadata_preview.json")
    if transcript is not None:
        manifest["transcript"] = "transcript.json"
        (stage / "transcript.json").write_text(json.dumps(transcript, ensure_ascii=False) + "\n", encoding="utf-8")
        names.append("transcript.json")
    metadata.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    output_dir.mkdir(parents=True, exist_ok=True)
    # Jobs may mount /tmp and /job/output on different filesystems. Deliver metadata last.
    created = []
    try:
        if extra:
            # Stream once directly into the delivery filesystem. MP4 and JPEG
            # are already compressed. Do not spend CPU deflating them again.
            archive = output_dir / ARCHIVE_NAME
            with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_STORED) as bundle:
                created.append(archive)
                for record in extra:
                    for name in media_names(record):
                        bundle.write(stage / name, arcname=name)
            if archive.stat().st_size > MAX_FILE_BYTES:
                raise RenderError("The clip archive exceeds the Starwish file size limit.")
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
    except (OSError, RenderError, zipfile.LargeZipFile):
        for dest in created:
            dest.unlink()
        raise


def hook_media_args(source, seek, video_index, has_audio, timeline, vf, audio_filter="", extra_inputs=(),
                    voice_index=None, voice_frames=None):
    """Join selected source spans before framing, burning captions or mixing music."""
    inputs, graph = [], []
    audio_labels = []
    add_audio = has_audio or voice_index is not None or any(span.flash_frames for span in timeline)
    for i, span in enumerate(timeline):
        inputs.extend(["-threads", "2", "-ss", f"{seek + span.start:.6f}"])
        if i < len(timeline) - 1:
            # Retain the frame on screen at the seek point on low-fps sources.
            inputs.append("-noaccurate_seek")
            frames = span.frames
            video = f"tpad=stop_mode=clone:stop=1,fps=30:start_time=0,trim=end_frame={frames}"
            if span.flash_frames:
                # Reserve the transition frames. Paint them after captions and layout below.
                video += f",tpad=stop_mode=clone:stop={span.flash_frames}"
            else:
                video += "," + hook_cut_filter(frames)
        else:
            inputs.extend(["-t", f"{span.duration:.6f}"])
            video = "setpts=PTS-STARTPTS,fps=30"
        inputs.extend([*MP4_INPUT, "-i", str(source)])
        graph.append(f"[{i}:{video_index}]{video}[v{i}]")
        if add_audio:
            dialogue = (f"[{i}:a:0]atrim=start=0:end={span.content_end-span.start:.6f},aresample=async=1:first_pts=0,apad"
                        if has_audio else "anullsrc=r=48000:cl=stereo")
            graph.append(f"{dialogue},atrim=duration={span.duration:.6f},asetpts=PTS-STARTPTS[a{i}]")
            audio_labels.append(f"[a{i}]")
            if span.flash_frames:
                graph.append(hook_module().transition_audio(span.flash_frames, sweep=True) + f"[fx{i}]")
                audio_labels.append(f"[fx{i}]")
    count = len(timeline)
    video_labels = "".join(f"[v{i}]" for i in range(count))
    graph.append(f"{video_labels}concat=n={count}:v=1:a=0,setpts=N/(30*TB),{vf}[outv]")
    mapping = ["-map", "[outv]"]
    if add_audio:
        sound = f"{''.join(audio_labels)}concat=n={len(audio_labels)}:v=0:a=1"
        if audio_filter:
            sound += "," + audio_filter
        if voice_index is None:
            graph.append(sound + "[outa]")
        else:
            graph.append(sound + ",aresample=48000,aformat=channel_layouts=stereo,asetpts=N/SR/TB[edited]")
            graph.append(audio_intro(voice_index, timeline[-1].offset_frames, voice_frames))
        mapping += ["-map", "[outa]"]
    # Concat can leave the output rate unspecified even when every span is 30 fps.
    return [*inputs, *extra_inputs, "-filter_complex_threads", "2", "-filter_complex", ";".join(graph),
            *mapping, "-r", "30", "-fps_mode", "cfr"]


def encode_clip(clip, media_args, length, quality, maxrate, **options):
    """Retry only the final encode when the requested NVIDIA encoder is unavailable."""
    def encode(nvenc):
        codec = "h264_nvenc" if nvenc else "libx264"
        run_media([
            *FFMPEG, "-filter_threads", "2", *media_args, "-t", f"{length:.6f}",
            "-map_metadata", "-1", "-map_chapters", "-1", "-c:v", codec, "-threads", "2",
            *quality.encoder_args(maxrate, nvenc=nvenc), "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(clip),
        ], "GPU clip encoding" if nvenc else "CPU clip encoding", **options)
        return codec

    if quality.video_encoder == "cpu":
        return encode(False), None
    if quality.video_crf == 0:
        return encode(False), "lossless_requires_cpu"

    # The job's staging path must be new. Only remove an incomplete MP4
    # created by this attempt before rerunning the same graph on the CPU.
    if clip.exists():
        raise RenderError("Clip output already exists.")
    try:
        return encode(True), None
    except RenderError as exc:
        detail = str(exc).lower()
        if not any(marker in detail for marker in (
            "nvenc", "libnvidia-encode", "libcuda", "cuda_error", "no capable devices found",
        )):
            raise
        clip.unlink(missing_ok=True)
        print("NVENC unavailable. Retrying clip encoding with libx264.", file=sys.stderr, flush=True)
        return encode(False), "nvenc_unavailable"


def render_interval(source, stage, start, end, *, source_offset=0.0, index=1, captions=(),
                    font_style="CLASSIC", thumbnail_title=None, ratio="9:16", watermark=None, watermark_image=None,
                    render_height=DEFAULT_RENDER_HEIGHT, bgm_mode="off", hook=None, face_tracking=False, dynamic_split=False,
                    track_deadzone=DEFAULT_TRACK_DEADZONE, subtitle_mode="karaoke", cuts=(), micro_hooks=(),
                    broll_file=None, broll_duration=broll_module().DEFAULT_DURATION, broll_start_frame=None, advanced_text=False,
                    advanced_text_hook=False, typography_plan=None, plan_selector=None,
                    video_sharpen=False, edge_glow=False, edge_glow_mode="smooth",
                    bgm_track=BGM_TRACK, bgm_volume_percent=BGM_VOLUME_PERCENT, bgm_normalize=True,
                    speaker_focus=None, voiceover=None, words_per_sub=DEFAULT_WORDS_PER_SUB, **quality_options):
    validate_subtitle_mode(subtitle_mode)
    validate_words_per_sub(words_per_sub)
    narrate = voiceover is not None and validate_voiceover(voiceover)["mode"] != "off"
    quality = VideoQuality(**quality_options)
    effects = effect_settings(video_sharpen, edge_glow, edge_glow_mode)
    text_settings = render_settings(advanced_text, advanced_text_hook, typography_plan)
    validate_face_tracking(face_tracking, ratio)
    validate_face_tracking(dynamic_split, ratio, "dynamic_split")
    focus = speaker_focus is not None and validate_speaker_focus(speaker_focus, ratio)["mode"] != "off"
    validate_track_deadzone(track_deadzone)
    validate_bgm(bgm_mode, bgm_track, bgm_volume_percent, bgm_normalize)
    mix_music = bgm_mode != "off" and bgm_volume_percent > 0
    if not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end:
        raise RenderError("Use a finite interval with 0 <= start < end (seconds).")
    if not math.isfinite(source_offset) or not 0 <= source_offset <= start:
        raise RenderError("The source section does not include the requested start.")
    source = source.resolve()
    if source.suffix.lower() != ".mp4" or not source.is_file():
        raise RenderError("Provide a local MP4 file.")
    media = probe(source)
    original = video_stream(media)
    width, height = render_dimensions(ratio, render_height, source_size=(original.get("width"), original.get("height")))
    short_edge = min(width, height)
    maxrate = quality.maxrate(short_edge)
    if watermark is not None:
        watermark = normalize_watermark(watermark, short_edge=short_edge)
        if "image" in watermark and watermark_image is None:
            raise RenderError("Attach the PNG named by watermark.image.")
    if end - source_offset > duration(media, original):
        raise RenderError("The requested end exceeds the source video duration.")
    has_audio = any(s["codec_type"] == "audio" for s in media["streams"])
    main_length = end - start
    if hook is not None:
        hook = normalize_hook(hook)
        if hook["end"] > main_length + 1e-9:
            raise RenderError(f"Hook end exceeds the duration of clip {index} ({main_length:.3f} seconds).")
        if micro_hooks:
            raise RenderError("Choose either a single hook or micro-hooks.")
    timeline = hook_timeline([hook] if hook else micro_hooks, main_length,
                             flash_frames=WHITE_FLASH_FRAMES if micro_hooks else 0)
    hook_duration = timeline[-1].offset
    hook_frames = timeline[-1].offset_frames
    length = main_length + hook_duration
    if hook_frames:
        captions = prepend_hook_cues(captions, timeline, words_per_sub)

    suffix = "" if index == 1 else f"_{index}"
    clip = stage / f"clip{suffix}.mp4"
    thumb = stage / f"thumbnail{suffix}.jpg"
    crop = (f"w='max(2,trunc(min(iw,ih*{width}/{height}/{SAR})/2)*2)':"
            f"h='max(2,trunc(min(ih,iw*{SAR}*{height}/{width})/2)*2)'")
    scale = quality.scale_filter(width, height) + ",fps=30"
    frame_filter = f"crop={crop},{scale}"
    vf = frame_filter
    subtitle = None
    encode_options = {}
    seek = start - source_offset
    tracking_path = []
    face_samples = 0
    layouts = []
    speaker_meta = {}
    if dynamic_split or focus:
        layouts = sample_layout(source, seek, main_length, original["index"], FFMPEG, MP4_INPUT, track_deadzone=track_deadzone)
        if focus and speaker_focus.get("auto"):
            from speaker_focus import analyze_speakers

            if has_audio:
                turns, analysis = analyze_speakers(source, seek, start, main_length, original["index"],
                                                   layouts, FFMPEG, MP4_INPUT, run_media)
            else:
                turns, analysis = [], {"turns": [], "matched_intervals": 0, "reason": "no_audio"}
            speaker_meta = {"speaker_turns_source": "auto", "diarization": analysis}
            if turns:
                # Save source-timed decisions so reuse needs no voice model.
                speaker_focus = {"mode": speaker_focus["mode"], "turns": turns}
            else:
                focus = False
                dynamic_split = True
                analysis.setdefault("reason", "no_confident_match")
        if focus:
            layouts = focus_layout(layouts, start, end, speaker_focus)
            speaker_meta.setdefault("speaker_turns_source", "provided")
            speaker_meta.update(speaker_focus=speaker_focus, framing="speaker_" + speaker_focus["mode"],
                                track_deadzone=track_deadzone)
        commands = stage / f"layout{suffix}.txt"
        write_layout_commands(layouts, commands, timeline)
        initial = layout_at(layouts, timeline[0].start)
        vf = layout_filter(width, height, SAR, initial, commands.name, quality=quality,
                           dimming=any(p.dim for p in layouts))
        encode_options["cwd"] = stage
    elif face_tracking:
        centers, aspect = sample_positions(source, seek, main_length, original["index"], FFMPEG, MP4_INPUT)
        face_samples = sum(x is not None for x in centers)
        crop_fraction = (width / height) / aspect
        if crop_fraction < 1:
            tracking_path = smooth_positions(centers, crop_fraction)
        if tracking_path:
            commands = stage / f"framing{suffix}.txt"
            write_crop_commands(tracking_path, commands, timeline)
            vf = (f"setpts=PTS-STARTPTS,sendcmd=f={commands.name},crop@follow={crop}:"
                  f"x='iw*{tracking_path[0]:.9f}-ow/2',{scale}")
            encode_options["cwd"] = stage
    if micro_hooks or broll_file is not None:
        # After concat the last frame may have no duration. Keep the full
        # 30 fps timeline through the last frame before trimming or overlay.
        vf += f",tpad=stop_mode=clone:stop=-1,trim=end_frame={round(length * 30)},settb=1/30,setpts=N"
    elif not hook_frames and not narrate:
        # At EOF fps may drop one *source* frame, which spans six output
        # frames for a 5 fps video. The output -t still caps the hold.
        rate = original.get("avg_frame_rate", "0/0").split("/")
        hold = 1
        if len(rate) == 2 and all(s.isdigit() for s in rate) and int(rate[0]):
            hold = max(1, min(30, math.ceil(30 * int(rate[1]) / int(rate[0]))))
            if main_length * int(rate[0]) <= int(rate[1]) + 1e-6:
                # With a single source frame, fps can discard it before the final hold.
                vf = "tpad=stop_mode=clone:stop=1," + vf
        vf += f",tpad=stop_mode=clone:stop={hold}"
    video_trim = audio_filter = ""
    burn_cues = None
    trim = trim_module()
    removed = trim.removed_seconds(cuts)
    if cuts:
        output_cuts = [(a + hook_frames, b + hook_frames) for a, b in cuts]
        video_trim, audio_filter = trim_filters(output_cuts)
        # ASS is burned before the select filter. Exclude deleted speech on
        # both tracks, but shift timestamps only once on each output frame.
        original_cues = tuple(captions)
        burn_cues = retime_cues(original_cues, output_cuts, before_video_trim=True)
        captions = retime_cues(original_cues, output_cuts)
        length -= removed
    extra_inputs = []
    next_input = len(timeline)  # One input for each hook excerpt and the main interval.
    insert_meta = {}
    insert = None
    if broll_file is not None:
        asset = probe(broll_file)
        track = video_stream(asset)
        core = broll_module()
        try:
            body = core.place(main_length - removed, broll_duration, first=broll_start_frame,
                              footage_seconds=duration(asset, track))
        except ValueError as exc:
            raise RenderError(str(exc)) from exc
        insert = body.shifted(hook_frames)
        if video_trim:
            # Position both the insert and its overlaid captions on the final edited timeline.
            vf += "," + video_trim
            video_trim = ""
            burn_cues = None
        extra_inputs = ["-threads", "2", "-t", str(broll_duration), *MP4_INPUT, "-i", str(broll_file.resolve())]
        insert_stream = f"[{next_input}:{track['index']}]"
        next_input += 1
    finishing = "," + SHARPEN if video_sharpen else ""
    if watermark and "image" in watermark:
        logo_args, overlay_filter = image_overlay(watermark, watermark_image, stage, width, height, next_input)
        extra_inputs.extend(logo_args)
        finishing += overlay_filter
        next_input += 1
    elif watermark:
        finishing += "," + drawtext_filter(watermark, stage, width, height)
        encode_options["cwd"] = stage
    if insert is None:
        vf += finishing
    voice_index = None
    if narrate:
        dialogue = [cue for cue in captions if cue.start >= hook_duration]
        intro = prepare_intro(voiceover, dialogue, stage, suffix)
        if video_trim:
            vf += "," + video_trim
            video_trim = ""
            burn_cues = None
        voice_index = next_input
        extra_inputs.extend(["-i", str(intro.path.resolve())])
        next_input += 1
        if not edge_glow:
            glow_path, _, loop = glow_overlay(stage, width, height, intro.duration, "smooth")
            if loop:
                extra_inputs.extend(["-stream_loop", "-1"])
            extra_inputs.extend([*MP4_INPUT, "-i", str(glow_path.resolve())])
            next_input += 1
        vf += video_intro(voice_index, hook_frames, intro.frames, width, height, not edge_glow)
        captions = insert_cues(captions, intro, hook_duration)
        length += intro.duration
        # A second fps filter after concat may discard the last body frame
        # when its duration is unknown. Hold the last picture until audio ends.
        vf += f",tpad=stop_mode=clone:stop=-1,trim=end_frame={round(length * 30)},settb=1/30,setpts=N"
        if insert is not None:
            insert = insert.shifted(intro.frames)
        insert_meta.update(voiceover=intro.settings, voiceover_intro={
            "script_source": intro.source, "tts": "Supertonic 3", "start_seconds": hook_duration,
            "duration_frames": intro.frames, "duration_seconds": intro.duration, "caption_count": len(intro.cues)})
    if insert is not None:
        # Compose on the final clock. An insert at body frame zero must not
        # become the frozen background of the preceding narration card.
        vf += (f"[body];{insert_stream}setpts=PTS-STARTPTS,crop={crop},{scale},"
               f"settb=1/{core.FPS},setpts=N+{insert.first}[insert];[body][insert]"
               f"overlay=enable='between(round(t*{core.FPS}),{insert.first},{insert.stop-1})'"
               + finishing)
        insert_meta["broll"] = {"file": broll_file.name, **insert.timestamps()}
    caption_count = word_timed_cues = 0
    plan_source = "provided" if typography_plan is not None else None
    if captions:
        if (advanced_text or advanced_text_hook) and subtitle_mode != "off" and typography_plan is None:
            targets = [c for c in captions if c.words and
                       (advanced_text_hook if c.start < hook_duration else advanced_text)]
            if targets:
                # Replays never receive a selector, even in the full workspace.
                selected = plan_selector(targets, stage) if plan_selector else None
                text_settings["typography_plan"] = selected or local_plan(typography_candidates(targets))
                plan_source = provider_name() if selected else "local"
        srt, ass = clip.with_suffix(".srt"), clip.with_suffix(".ass")
        caption_count, word_timed_cues = write_captions(
            captions, srt, ass, font_style, ratio, subtitle_mode, burn_cues=burn_cues,
            hook_duration=hook_duration, **text_settings)
        if subtitle_mode != "off":
            # The ASS events use clip-relative time. Only a generated basename enters this filter.
            vf += f",setpts=PTS-STARTPTS,ass=filename={ass.name}"
            encode_options["cwd"] = stage
        subtitle = srt.name
    if micro_hooks:
        # Cover even the split-screen divider and watermark for the whole flash.
        vf += "," + hook_module().flash_overlay(timeline)
    if video_trim:
        # Keep each word on exactly the same source frames, including the first frame after a splice.
        vf += "," + video_trim
    if edge_glow:
        overlay, count, loop = glow_overlay(stage, width, height, length, edge_glow_mode)
        glow_media = probe(overlay)
        if abs(duration(glow_media, video_stream(glow_media)) * 30 - count) > 0.5:
            raise RenderError("Studio edge glow did not cover the requested frames.")
        vf += glow_filter(next_input)
        if loop:
            extra_inputs += ["-stream_loop", "-1"]
        extra_inputs += ["-threads", "2", *MP4_INPUT, "-i", str(overlay.resolve())]
    if not hook_frames and not narrate:
        input_limit = ["-t", f"{main_length:.6f}"] if cuts else []
        media_args = ["-threads", "2", "-ss", f"{seek:.6f}", *input_limit, *MP4_INPUT, "-i", str(source)]
        if extra_inputs:
            media_args += [*extra_inputs, "-filter_complex_threads", "2", "-filter_complex",
                           f"[0:{original['index']}]{vf}[outv]", "-map", "[outv]", "-map", "0:a:0?"]
        else:
            media_args += ["-map", f"0:{original['index']}", "-map", "0:a:0?", "-vf", vf]
        if has_audio and audio_filter:
            media_args += ["-af", audio_filter]
        media_args += ["-r", "30", "-fps_mode", "cfr"]
    else:
        media_args = hook_media_args(source, seek, original["index"], has_audio, timeline, vf, audio_filter, extra_inputs,
                                     voice_index, intro.frames if narrate else None)
    encoder, fallback = encode_clip(clip, media_args, length, quality, maxrate, **encode_options)
    loudness = {}
    if mix_music:
        loudness = mix_background_music(clip, length, bgm_mode, bgm_track, bgm_volume_percent,
                                        has_audio=has_audio or narrate, micro_hooks=micro_hooks, normalize=bgm_normalize)
    result = probe(clip)
    video = video_stream(result)
    actual = duration(result, video)
    audio = next((s for s in result["streams"] if s["codec_type"] == "audio"), None)
    if (video["width"], video["height"], video["codec_name"]) != (width, height, "h264"):
        raise RenderError("The rendered video has unexpected dimensions or codec.")
    if (has_audio or micro_hooks or mix_music or narrate) and (audio is None or audio["codec_name"] != "aac"):
        raise RenderError("The rendered audio track is missing or has the wrong codec.")
    if abs(actual - length) > 0.1:
        raise RenderError("The rendered duration does not match the requested interval.")
    run_media([*FFMPEG, "-i", str(clip), "-map", "0:v:0", "-map", "0:a:0?", "-f", "null", "-"],
              "Clip decode verification")
    if thumbnail_title or watermark:
        # Generate the cover from the source to keep the video watermark off the JPEG.
        seek = start - source_offset
        covers = thumbnail_module()
        _, frame = covers.pick_frame([trim.frame_count(main_length - removed)], titled=bool(thumbnail_title))
        cover_time = trim.source_time(frame / covers.FPS, cuts)
        seek += cover_time
        vf = frame_filter
        if layouts:
            vf = layout_filter(width, height, SAR, layout_at(layouts, cover_time), quality=quality)
        elif tracking_path:
            x = position_at(tracking_path, cover_time)
            vf = f"crop={crop}:x='iw*{x:.9f}-ow/2',{scale}"
        face = thumbnail_font(font_style)[2] if thumbnail_title else None
        if thumbnail_title and face is None:
            # Local FFmpeg-only installations can still use system fonts.
            title_track = thumb.with_suffix(".ass")
            write_thumbnail_title(title_track, thumbnail_title, font_style, ratio)
            vf += f",setpts=PTS-STARTPTS,format=yuv444p,drawbox=color=black@0.5:t=fill,ass=filename={title_track.name}"
        # Keep the frame spanning the seek point even between the last two
        # timestamps of low-fps media. The first output frame is at the seek.
        vf = "tpad=stop_mode=clone:stop=1,fps=30:start_time=0," + vf
        command = [*FFMPEG, "-ss", f"{seek:.6f}", "-noaccurate_seek", *MP4_INPUT, "-i", str(source),
                   "-map", f"0:{original['index']}", "-vf", vf, "-frames:v", "1"]
        if face is None:
            run_media([*command, "-q:v", "2", str(thumb)], "Thumbnail encoding", cwd=stage)
        else:
            from PIL import Image

            # Use the exact measured font file. System font lookup can silently
            # substitute another family even when the requested file is present.
            pixels = run_media([*command, "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
                               "Thumbnail extraction", cwd=stage)
            if len(pixels) != width * height * 3:
                raise RenderError("No complete frame available for the thumbnail.")
            frame_image = Image.frombytes("RGB", (width, height), pixels)
            covers.draw_title(frame_image, thumbnail_title, face).save(thumb, quality=92)
    else:
        run_media([*FFMPEG, "-i", str(clip), "-map", "0:v:0", "-frames:v", "1", "-q:v", "2", str(thumb)],
                  "Thumbnail encoding")
    image = video_stream(probe(thumb))
    if (image["codec_name"], image["width"], image["height"]) != ("mjpeg", width, height):
        raise RenderError("The thumbnail failed verification.")
    return {
        "start_seconds": start, "end_seconds": end, "duration_seconds": actual,
        "ratio": ratio, "render_height": render_height, "width": width, "height": height, "has_audio": audio is not None,
        "video_encoder": quality.video_encoder, "video_encoder_used": encoder,
        **({"video_encoder_fallback": fallback} if fallback else {}),
        "video_crf": quality.video_crf, "video_preset": quality.preset, "video_bitrate": quality.video_bitrate,
        "video_maxrate": maxrate, "video_scale_algo": quality.video_scale_algo,
        "bgm_mode": bgm_mode, "bgm_normalize": bgm_normalize,
        **({"bgm_loudness": loudness} if loudness else {}),
        **insert_meta,
        "face_tracking": face_tracking,
        **({"dynamic_split": True, "framing": "dynamic_split", "track_deadzone": track_deadzone} if dynamic_split else {}),
        **({"framing": "face" if tracking_path else "center", "samples_with_face": face_samples}
           if face_tracking and not dynamic_split and not focus else {}),
        **speaker_meta,
        **({"hook": {**hook, "duration_seconds": hook_duration}} if hook else {}),
        **({"bgm_track": bgm_track, "bgm_volume_percent": bgm_volume_percent,
            "bgm_volume": bgm_volume_percent / 100} if bgm_mode != "off" else {}),
        "font_style": font_style, "subtitle_mode": subtitle_mode, "words_per_sub": words_per_sub,
        "thumbnail_title": thumbnail_title,
        **effects,
        **text_settings,
        **({"typography_plan_source": plan_source} if plan_source else {}),
        **({"watermark": watermark} if watermark else {}),
        "video": clip.name, "thumbnail": thumb.name, "subtitle": subtitle, "caption_count": caption_count,
        "word_timed_cues": word_timed_cues,
    }


def render(source, output_dir, start, end, ratio="9:16", watermark=None, render_height=DEFAULT_RENDER_HEIGHT,
           bgm_mode="off", hook=None, face_tracking=False, dynamic_split=False, track_deadzone=DEFAULT_TRACK_DEADZONE,
           *, watermark_image=None, video_sharpen=False, edge_glow=False, edge_glow_mode="smooth",
           bgm_track=None, bgm_volume_percent=BGM_VOLUME_PERCENT, bgm_mood=None, bgm_normalize=True, **quality_options):
    if bgm_mood is not None and (bgm_mood not in BGM_MOODS or bgm_track is not None):
        raise ValueError("Choose either a fixed Studio bgm_mood or bgm_track.")
    selection = {}
    if bgm_mood and bgm_mode != "off" and bgm_volume_percent:
        bgm_track, selection = pick_track(bgm_mood, "manual")
    if bgm_track is None:
        bgm_track = BGM_TRACK
    with tempfile.TemporaryDirectory(prefix="cpu-video-render-") as temp:
        stage = Path(temp)
        record = render_interval(source, stage, start, end, ratio=ratio, watermark=watermark,
                                 watermark_image=watermark_image,
                                 render_height=render_height, bgm_mode=bgm_mode, hook=hook, face_tracking=face_tracking,
                                 bgm_track=bgm_track, bgm_volume_percent=bgm_volume_percent, bgm_normalize=bgm_normalize,
                                 dynamic_split=dynamic_split, track_deadzone=track_deadzone,
                                 video_sharpen=video_sharpen, edge_glow=edge_glow, edge_glow_mode=edge_glow_mode,
                                 **quality_options)
        record.update(selection)
        finish_render(stage, output_dir, [record])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ratio", choices=ASPECT_RATIOS, default="9:16")
    parser.add_argument("--bgm-mode", choices=BGM_MODES, default="off")
    parser.add_argument("--bgm-normalize", action=argparse.BooleanOptionalAction, default=True,
                        help="Match dialogue loudness when mixing music (default on).")
    tracks = parser.add_mutually_exclusive_group()
    tracks.add_argument("--bgm-track", choices=tuple(BGM_TRACKS), help="Studio MP3 filename.")
    tracks.add_argument("--bgm-mood", choices=BGM_MOODS, help="Pick a Studio track from this music category.")
    parser.add_argument("--bgm-volume-percent", "--bgm-volume", type=int, default=BGM_VOLUME_PERCENT,
                        help="Base music volume in percent (0–100, default 25).")
    parser.add_argument("--video-sharpen", action="store_true", help="Sharpen the picture before adding text.")
    parser.add_argument("--edge-glow", action="store_true", help="Apply Studio ambient lighting around the frame.")
    parser.add_argument("--edge-glow-mode", choices=GLOW_MODES, default="smooth")
    parser.add_argument("--video-encoder", choices=ENCODERS, default=VideoQuality.video_encoder,
                        help="Use CPU (default) or request NVENC with automatic CPU fallback.")
    parser.add_argument("--video-crf", type=int, default=VideoQuality.video_crf, help="libx264 quality, 0–51.")
    parser.add_argument("--video-preset", choices=PRESETS, default=VideoQuality.video_preset)
    parser.add_argument("--video-bitrate", default=VideoQuality.video_bitrate, help="off, auto, 8M, 1500k, etc.")
    parser.add_argument("--video-scale-algo", choices=SCALE_ALGOS, default=VideoQuality.video_scale_algo)
    parser.add_argument("--face-tracking", action="store_true", help="Follow a face horizontally in 9:16 output.")
    parser.add_argument("--dynamic-split", action="store_true", help="Stack two face crops when multiple faces share a 9:16 shot.")
    parser.add_argument("--track-deadzone", type=float, default=DEFAULT_TRACK_DEADZONE,
                        help="Dynamic split motion tolerance as a fraction of the 9:16 crop width.")
    parser.add_argument("--hook", nargs=2, metavar=("START", "END"),
                        help="Prepend this clip-relative teaser, e.g. --hook 00:43.201 00:45.801.")
    parser.add_argument("--render-height", type=lambda value: value if value == "source" else int(value),
                        choices=RENDER_HEIGHTS, default=DEFAULT_RENDER_HEIGHT,
                        help="MP4 and JPEG short edge in pixels, or source to match the input (default: 1080).")
    marks = parser.add_mutually_exclusive_group()
    marks.add_argument("--watermark-text", help="Optional text to place on the video.")
    marks.add_argument("--watermark-image", type=Path, help="Static PNG logo with optional alpha.")
    parser.add_argument("--watermark-scale", type=int, default=DEFAULT_SCALE, help="Logo height as a percentage.")
    parser.add_argument("--watermark-padding", "--padding", type=int,
                        help="Margin in pixels. Omit for 2%% of the short edge, use 0 for no margin.")
    parser.add_argument("--watermark-font-size", type=int,
                        help="Text watermark size in pixels, 0 for automatic sizing.")
    parser.add_argument("--watermark-position", choices=POSITIONS, default=DEFAULT_POSITION)
    parser.add_argument("--watermark-opacity", type=int, default=DEFAULT_OPACITY,
                        help="Watermark opacity in percent (1–100, default 70).")
    parser.add_argument("--start", type=float, default=0.2, help="Start time in seconds")
    parser.add_argument("--end", type=float, default=59.6, help="End time in seconds")
    args = parser.parse_args()
    watermark = None
    try:
        logo = None
        if args.watermark_image or args.watermark_text is not None:
            mark = {"position": args.watermark_position, "opacity": args.watermark_opacity}
            if args.watermark_padding is not None:
                mark["padding"] = args.watermark_padding
            if args.watermark_font_size is not None:
                mark["font_size"] = args.watermark_font_size
            if args.watermark_image:
                mark.update(image=args.watermark_image.name, scale=args.watermark_scale)
            else:
                mark["text"] = args.watermark_text
            watermark = normalize_watermark(mark, short_edge=args.render_height)
            if args.watermark_image:
                logo = load_png(args.watermark_image)
        elif args.watermark_padding is not None or args.watermark_font_size is not None:
            parser.error("Watermark spacing and size require --watermark-text or --watermark-image.")
        hook = dict(zip(("start", "end"), args.hook)) if args.hook else None
        render(args.input, args.output_dir, args.start, args.end, args.ratio, watermark, args.render_height,
               args.bgm_mode, hook, args.face_tracking, args.dynamic_split, args.track_deadzone,
               bgm_track=args.bgm_track, bgm_volume_percent=args.bgm_volume_percent, bgm_mood=args.bgm_mood,
               bgm_normalize=args.bgm_normalize,
               watermark_image=logo, video_sharpen=args.video_sharpen, edge_glow=args.edge_glow,
               edge_glow_mode=args.edge_glow_mode,
               video_encoder=args.video_encoder, video_crf=args.video_crf,
               video_preset=args.video_preset, video_bitrate=args.video_bitrate,
               video_scale_algo=args.video_scale_algo)
    except (RenderError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    except OSError as exc:
        parser.exit(1, f"Workspace error: {exc.strerror or type(exc).__name__}.\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
