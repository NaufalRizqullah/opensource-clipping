"""CPU media operations. All user media is local, never an FFmpeg URL."""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from .captions import fonts, fonts_dir

INPUT = ["-protocol_whitelist", "file", "-format_whitelist", "mov,matroska,webm,avi,flv,mpegts"]
ENCODE = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
          "-threads", "3", "-movflags", "+faststart"]


class Cancelled(Exception):
    pass


def fingerprint(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def require_space(folder, size):
    if shutil.disk_usage(folder).free < size + 32 * 1024**2:
        raise OSError(28, "Ruang penyimpanan tidak cukup.")


def probe(path):
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", *INPUT, "-show_streams", "-show_format", "-of", "json", str(path)],
            capture_output=True, check=True, timeout=20)
        data = json.loads(result.stdout)
        streams = data["streams"]
        video = next(s for s in streams if s["codec_type"] == "video" and not s.get("disposition", {}).get("attached_pic"))
        w, h = video["width"], video["height"]
        seconds = float(video.get("duration") or data["format"]["duration"])
        if not (math.isfinite(seconds) and 0 < seconds <= 86400 and w > 0 and h > 0 and w*h <= 8192*4320):
            raise ValueError
        audio = next((s["codec_name"] for s in streams if s["codec_type"] == "audio"), None)
        rotation = next((int(x["rotation"]) for x in video.get("side_data_list", []) if "rotation" in x),
                        int(video.get("tags", {}).get("rotate", 0))) % 360
        return dict(duration=round(seconds*1000), width=w, height=h, audio=audio, codec=video["codec_name"],
                    rotation=rotation, start_pts=video.get("start_pts", 0), time_base=video.get("time_base"),
                    container=data["format"]["format_name"], pixel_format=video.get("pix_fmt"))
    except (KeyError, StopIteration, subprocess.SubprocessError, ValueError, TypeError) as exc:
        raise ValueError("Video tidak dapat dibaca. Periksa format, durasi dan resolusi.") from exc


def execute(args, folder, duration, report=lambda _: None):
    """Keep subprocess lifetime inside the worker slot, including on cancellation."""
    progress = folder / "progress.txt"
    progress.unlink(missing_ok=True)
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-progress", str(progress), *args]
    with tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen(cmd, cwd=folder, stdout=subprocess.DEVNULL, stderr=errors)
        started = time.monotonic()
        percent = 0
        try:
            while proc.poll() is None:
                if time.monotonic() - started > max(90, duration / 1000 * 12):
                    raise ValueError("Render melewati batas waktu.")
                if progress.exists():
                    for line in reversed(progress.read_text(errors="ignore").splitlines()[-30:]):
                        if line.startswith("out_time_us=") and line[12:].isdigit():
                            percent = min(95, int(line[12:]) // max(1, duration * 10))
                            break
                report(max(1, percent))
                time.sleep(.15)
            if proc.returncode:
                errors.seek(0)
                if b"No space left" in errors.read():
                    raise OSError(28, "Disk penuh.")
                raise ValueError("FFmpeg gagal memproses video. Periksa berkas dan ruang penyimpanan.")
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
    report(96)


def make_master(source, dest, start, stop, report, *, layout=None):
    vf = "fps=30,scale=trunc(iw/2)*2:trunc(ih/2)*2,setsar=1"
    if layout:
        crop, width, height = layout
        vf = (f"fps=30,crop={crop.width}:{crop.height}:{crop.x}:{crop.y}:exact=1,"
              f"scale={width}:{height},setsar=1")
    execute([*INPUT, "-ss", str(start/1000), "-i", str(source), "-t", str((stop-start)/1000),
             "-map", "0:v:0", "-map", "0:a:0?", "-map_metadata", "-1", "-sn",
             "-vf", vf,
             *ENCODE, "-c:a", "aac", "-ar", "48000", "-b:a", "192k", str(dest)],
            dest.parent, stop-start, report)
    return verify(dest, stop-start)


def verify(dest, duration, original=None):
    actual = probe(dest)
    if (abs(actual["duration"]-duration) > 100 or (original and
            any(actual[k] != original[k] for k in ("width", "height", "audio")))):
        raise ValueError("Durasi, ukuran atau audio hasil tidak cocok.")
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(dest),
                    "-frames:v", "1", "-f", "null", "-"], check=True, timeout=30)
    return actual


def subtitle_filter():
    # Never place user input in a filter expression. libass loads our bundled fonts.
    return "subtitles=captions.ass:fontsdir=fonts"


def prepare(folder, ass):
    (folder / "captions.ass").write_text(ass, encoding="utf-8")
    dest = folder / "fonts"
    dest.mkdir(exist_ok=True)
    for name in {name for pair in fonts().values() for name in pair}:
        shutil.copyfile(fonts_dir() / name, dest / name)


def render(master, dest, ass, info, report=lambda _: None):
    require_space(dest.parent, master.stat().st_size * 2)
    if "Dialogue:" not in ass:
        shutil.copyfile(master, dest)
    else:
        prepare(dest.parent, ass)
        execute(["-i", str(master), "-map", "0:v:0", "-map", "0:a:0?", "-sn",
                 "-vf", subtitle_filter(), *ENCODE, "-c:a", "copy", str(dest)],
                dest.parent, info["duration"], report)
    report(98)
    verify(dest, info["duration"], info)


def preview(master, ass, ms):
    with tempfile.TemporaryDirectory() as tmp:
        prepare(Path(tmp), ass)
        # Preserve program time through a fast seek, including for cues already playing.
        return subprocess.run(["ffmpeg", "-v", "error", "-ss", str(ms/1000), "-i", str(master),
                               "-vf", f"setpts=PTS+{ms}/1000/TB," + subtitle_filter(),
                               "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
                              cwd=tmp, capture_output=True, timeout=15, check=True).stdout


def check_tools():
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        from .captions import compile_ass, Draft, Style, Word, fonts
        if not fonts():
            raise ValueError("Font editor tidak ditemukan.")
        draft = Draft(style=Style(preset=next(iter(fonts()))), words=[Word(text="Tes", start=0, end=200)])
        prepare(folder, compile_ass(draft, dict(width=160, height=90, duration=200)))
        dest = folder / "check.mp4"
        execute(["-f", "lavfi", "-i", "color=s=160x90:r=30:d=0.2", "-f", "lavfi", "-i",
                 "anullsrc=r=48000:d=0.2", "-vf", subtitle_filter(), *ENCODE, "-c:a", "aac", str(dest)],
                folder, 200)
        verify(dest, 200)
