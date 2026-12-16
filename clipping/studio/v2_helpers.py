"""
Build the Studio Hook V2 intro in a single FFmpeg pass.

The standalone white-flash and glitch generators remain available for callers
that need an individual transition file.
"""

import subprocess

from clipping import hook_core, video_effects_core


def intro_command(source, crops, spans, *, glitch, sharpen):
    """Encode one intro so AAC priming and container timestamps cannot accumulate per cut."""
    if not spans or len(crops) != len(spans):
        raise ValueError("Every Hook V2 excerpt requires one crop.")
    fps = hook_core.FPS
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    filters, video, audio = [], [], []
    for i, (crop, span) in enumerate(zip(crops, spans)):
        command.extend(["-threads", "2", "-i", crop, "-ss", str(span.start),
                        "-to", str(span.content_end), "-i", source])
        # Cover the reserved frames with the transition only after concatenation.
        count = span.frames + span.flash_frames
        filters.append(f"[{2*i}:v:0]fps={fps},tpad=stop_mode=clone:stop=-1,"
                       f"trim=end_frame={count},setpts=PTS-STARTPTS[v{i}]")
        video.append(f"[v{i}]")
        filters.append(f"[{2*i+1}:a:0]aresample=48000,aformat=channel_layouts=stereo,apad,"
                       f"atrim=end_sample={span.frames * 48000 // fps},asetpts=N/SR/TB[a{i}]")
        filters.append(hook_core.transition_audio(span.flash_frames) + f"[gap{i}]")
        audio.extend((f"[a{i}]", f"[gap{i}]"))
    picture = f"{''.join(video)}concat=n={len(video)}:v=1:a=0,setpts=N/({fps}*TB)"
    if sharpen:
        picture += "," + video_effects_core.SHARPEN
    filters.append(picture + "," + hook_core.flash_overlay(spans, glitch=glitch) + "[picture]")
    filters.append(f"{''.join(audio)}concat=n={len(audio)}:v=0:a=1,asetpts=N/SR/TB[sound]")
    return command + ["-filter_complex_threads", "2", "-filter_complex", ";".join(filters),
                      "-map", "[picture]", "-map", "[sound]"]


def _create_transition(output_path, duration, fps, width, height, *, glitch):
    frames = hook_core.transition_frames(duration, fps)
    color = hook_core.GLITCH_COLOR if glitch else hook_core.FLASH_COLOR
    cmd = [
        "ffmpeg", "-y", "-f", "lavfi",
        "-i", f"color=c={color}:s={width}x{height}:r={fps}",
        "-f", "lavfi", "-i", hook_core.transition_audio(frames, fps=fps),
        "-t", f"{frames / fps:.9f}",
    ]
    if glitch:
        cmd += ["-vf", hook_core.glitch_filter()]
    cmd += [
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", output_path,
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return output_path


def create_white_flash_transition(
    output_path: str,
    duration: float = hook_core.DEFAULT_FLASH_SECONDS,
    fps: int = hook_core.FPS,
    width: int = 1080,
    height: int = 1920,
) -> str:
    """Generate a solid white flash clip."""
    return _create_transition(output_path, duration, fps, width, height, glitch=False)


def create_glitch_transition(
    output_path: str,
    duration: float = hook_core.DEFAULT_FLASH_SECONDS,
    fps: int = hook_core.FPS,
    width: int = 1080,
    height: int = 1920,
) -> str:
    """Generate an RGB-shift glitch noise clip."""
    return _create_transition(output_path, duration, fps, width, height, glitch=True)
