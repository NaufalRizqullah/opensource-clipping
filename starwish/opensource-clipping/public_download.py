#!/usr/bin/python3
"""Download one public MP4 on Starwish without the YouTube tool's credentials."""

import contextlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent / ".publicdeps"))

from media_parts import split_file
from video_sources import PUBLIC_PLATFORMS, parse_video_url
from youtube_download import DownloadFailure, runtime_ca


def _drive(url, path, budget):
    import gdown

    def check_size(done, total):
        if done > budget or (total is not None and total > budget):
            raise DownloadFailure("Google Drive video exceeds the available disk space.")

    # Explicit output name. Never use the remote filename or a saved Google session.
    gdown.download(url=url, output=str(path), use_cookies=False, quiet=True, timeout=(20, 60),
                   verify=os.environ.get("SSL_CERT_FILE") or True, progress=check_size)


def _social(video, path, budget):
    from yt_dlp import YoutubeDL

    tiktok = video.platform == "tiktok"
    options = {
        "allowed_extractors": ["^tiktok$", r"^vm\.tiktok$"] if tiktok else ["^instagram$"],
        "compat_opts": {"no-certifi"}, "nocheckcertificate": False,
        "quiet": True, "no_warnings": True, "noprogress": True, "cachedir": False, "noplaylist": True,
        "socket_timeout": 30, "max_filesize": budget,
        "outtmpl": str(path.with_suffix(".%(ext)s")),
        "format": "bv[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/bv[ext=mp4]",
        "format_sort": ["res:1080", "vcodec:h264", "acodec:aac"],
        "merge_output_format": "mp4",
    }
    with YoutubeDL(options) as ydl:
        # Inspect the extractor result before yt-dlp can iterate a carousel or follow another extractor.
        info = ydl.extract_info(video.url, download=False, process=False)
        if tiktok and info and info.get("extractor_key") == "TikTokVM" and info.get("_type") == "url":
            target = parse_video_url(info["url"], "tiktok")
            info = ydl.extract_info(target.url, download=False, process=False)
        if (not info or info.get("_type", "video") != "video" or "entries" in info
                or info.get("extractor_key") != ("TikTok" if tiktok else "Instagram")
                or info.get("availability") not in (None, "public") or info.get("is_live")
                or info.get("live_status") in ("is_live", "is_upcoming", "post_live")):
            raise DownloadFailure("Choose a single public video, not a live stream, private post or carousel.")
        ydl.process_ie_result(info, download=True)


def _verify_video(path):
    if path.is_symlink() or not path.is_file() or not path.stat().st_size:
        raise DownloadFailure("No MP4 was downloaded. Check public access or attach the MP4.")
    # Restrict the demuxer to local MP4 media. An HTML login page, audio file or cover art is not a video.
    result = subprocess.run([
        "ffprobe", "-v", "error", "-protocol_whitelist", "file", "-f", "mov", "-enable_drefs", "0",
        "-select_streams", "V:0", "-show_entries", "stream=width,height", "-of", "json", str(path),
    ], capture_output=True, timeout=60)
    if result.returncode or not any(s.get("width", 0) > 0 and s.get("height", 0) > 0
                                    for s in json.loads(result.stdout).get("streams", [])):
        raise DownloadFailure("No playable MP4 video track. Provide a public video or attach the original MP4.")


def fetch(platform, url, output):
    if platform not in PUBLIC_PLATFORMS:
        raise ValueError("Unsupported public video platform.")
    video = parse_video_url(url, platform)
    with tempfile.TemporaryDirectory(dir=output) as temp, runtime_ca(Path(temp)):
        stage = Path(temp)
        path = stage / "source.mp4"
        budget = shutil.disk_usage(stage).free - 64 * 1024 * 1024
        if budget <= 0:
            raise DownloadFailure("Insufficient disk for a public video.")
        if platform == "gdrive":
            _drive(video.url, path, budget)
        else:
            _social(video, path, budget)
        _verify_video(path)
        manifest = split_file(path, stage, platform)
        for part in stage.glob(f"{platform}.*.part"):
            part.rename(output / part.name)
        receipt = stage / f"{platform}.parts.json"
        receipt.rename(output / receipt.name)
        return manifest


def main(argv):
    if not argv or argv in (["--help"], ["--version"]):
        print("Download a public Google Drive, TikTok or Instagram video.")
        return 0
    if len(argv) != 2 or argv[0] not in PUBLIC_PLATFORMS:
        return 2
    try:
        # Third-party errors and logs may contain signed CDN links. Report only local diagnostics.
        with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            receipt = fetch(argv[0], argv[1], Path(os.environ["STARWISH_OUTPUT_DIR"]))
    except DownloadFailure as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Public {argv[0]} download failed ({type(exc).__name__}). Check access or attach an MP4.",
              file=sys.stderr)
        return 1
    print(f"PUBLIC_SOURCE_READY parts={receipt['parts']} bytes={receipt['bytes']} sha256={receipt['sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
