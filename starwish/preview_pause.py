"""Remove one manually chosen pause from a finished Starwish MP4 and its matching SRT."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import tempfile


def srt_millis(timestamp):
    clock, ms = timestamp.split(",")
    h, m, s = map(int, clock.split(":"))
    return ((h * 60 + m) * 60 + s) * 1000 + int(ms)


def srt_stamp(ms):
    secs, ms = divmod(ms, 1000)
    mins, secs = divmod(secs, 60)
    hours, mins = divmod(mins, 60)
    return f"{hours:02}:{mins:02}:{secs:02},{ms:03}"


def retime_srt(text, start_ms, end_ms):
    """Map both ends of each cue onto the edited timeline, preserving its original text."""
    def mapped(t):
        return round(t - max(0, min(t, end_ms) - start_ms))

    if not text.strip():
        return ""
    blocks = []
    for block in text.strip().split("\n\n"):
        _, times, caption = block.split("\n", 2)
        begin, end = (mapped(srt_millis(stamp)) for stamp in times.split(" --> "))
        if end > begin:
            blocks.append(f"{len(blocks) + 1}\n{srt_stamp(begin)} --> {srt_stamp(end)}\n{caption}\n\n")
    return "".join(blocks)


def preview_pause(video, srt, output_dir, start, end):
    """Cut on the existing 30 fps frame grid and use those same bounds for audio and text."""
    if output_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {output_dir}")
    streams = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "stream=codec_type,nb_frames,r_frame_rate",
        "-of", "json", str(video),
    ]))["streams"]
    picture = next(s for s in streams if s["codec_type"] == "video")
    if Fraction(picture["r_frame_rate"]) != 30:
        raise ValueError("This preview expects a 30 fps Starwish render.")
    first, resume = round(start * 30), round(end * 30)
    frames = int(picture["nb_frames"])
    if not 0 < first < resume < frames:
        raise ValueError("Choose a pause of at least one frame inside the clip.")
    left, right = Fraction(first, 30), Fraction(resume, 30)
    captions = retime_srt(srt.read_text(encoding="utf-8-sig"), left * 1000, right * 1000)
    vf = f"select='lt(n,{first})+gte(n,{resume})',settb=1/30,setpts=N"
    args = ["-map", "0:v:0", "-vf", vf]
    if any(s["codec_type"] == "audio" for s in streams):
        audio = (f"[0:a:0]asplit=2[a][b];[a]atrim=end={float(left):.9f},asetpts=PTS-STARTPTS[before];"
                 f"[b]atrim=start={float(right):.9f},asetpts=PTS-STARTPTS[after];"
                 "[before][after]concat=n=2:v=0:a=1[out]")
        args += ["-filter_complex", audio, "-map", "[out]", "-c:a", "aac", "-b:a", "192k"]

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        subprocess.run([
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror", "-i", str(video),
            *args, "-r", "30", "-fps_mode", "cfr", "-t", f"{(frames - resume + first) / 30:.9f}",
            "-c:v", "libx264", "-preset", "veryfast",
            "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(stage / "clip.mp4"),
        ], check=True)
        (stage / "clip.srt").write_text(captions, encoding="utf-8")
        stage.rename(output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("srt", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--cut", nargs=2, required=True, type=Fraction, metavar=("START", "END"),
                        help="Pause start and end in seconds from the beginning of the clip.")
    args = parser.parse_args()
    preview_pause(args.video, args.srt, args.output_dir, *args.cut)
