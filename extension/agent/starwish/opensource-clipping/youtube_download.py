#!/usr/bin/python3
"""Authenticated public YouTube download on the private Starwish tool VM."""

import contextlib
from dataclasses import asdict
import io
from importlib import metadata
import json
import math
import os
from pathlib import Path
import re
import shutil
import ssl
import subprocess
import sys
import tempfile
import traceback


class DownloadFailure(Exception):
    """Only fixed, credential-free diagnostics produced by this module."""


def format_summary(fmt):
    height = fmt.get("height")
    size = f"{height}p" if type(height) is int and 0 < height <= 32768 else "?"
    ext = fmt.get("ext")
    if ext not in ("mp4", "m4a", "webm", "mkv", "3gp", "mhtml"):
        ext = "other"
    def codec(field):
        name = str(fmt.get(field) or "").lower().split(".", 1)[0]
        return name if name in {
            "none", "avc1", "h264", "vp9", "vp09", "vp8", "av01", "hvc1", "hev1",
            "mp4a", "aac", "opus", "vorbis", "mp3",
        } else "unknown"
    return f"{size}/{ext}/{codec('vcodec')}/{codec('acodec')}"


class DownloadLogger:
    """Only print fixed warning categories; extractor messages can contain credentials."""

    def __init__(self):
        self.seen = set()

    def debug(self, message):
        pass

    def error(self, message):
        pass  # main() reports the sanitized exception chain.

    def warning(self, message):
        lower = str(message).lower()
        phrases = {
            "no supported javascript runtime": "no supported JavaScript runtime",
            "n challenge solving failed": "player n challenge failed",
            "signature": "player signature warning",
            "challenge solver": "JavaScript solver warning",
            "missing a url": "media formats skipped because their URL is missing",
            "sabr": "SABR streaming reported",
            "po token": "PO token warning",
            "only images": "only images offered",
            "does not support cookies": "client does not support cookies",
            "no longer valid": "session cookies reported invalid",
            "sign in": "sign-in requested",
            "unable to download": "extractor request failed",
            "http error 403": "HTTP 403", "http error 429": "HTTP 429",
        }
        labels = [value for phrase, value in phrases.items() if phrase in lower]
        for label in labels or ["other extractor warning (text withheld)"]:
            if label not in self.seen:
                self.seen.add(label)
                print(f"yt-dlp warning: {label}", file=sys.__stderr__, flush=True)


def report_js_runtime(ydl):
    # Use yt-dlp's own runtime probe so "supported" reflects this exact build.
    deno = ydl._js_runtimes.get("deno")
    info = deno.info if deno else None
    version = str(info.version) if info else ""
    version = version if re.fullmatch(r"[0-9]+(?:\.[0-9]+){1,3}", version) else "unknown"
    status = ("supported" if info.supported else "unsupported") if info else "unavailable"
    print(f"JS runtime: deno {version} ({status})", file=sys.__stderr__, flush=True)
    for package in ("yt-dlp", "yt-dlp-ejs"):
        try:
            value = metadata.version(package)
        except metadata.PackageNotFoundError:
            value = "missing"
        safe = value if re.fullmatch(r"[0-9]+(?:\.[0-9]+){1,4}|missing", value) else "unknown"
        print(f"{package} version: {safe}", file=sys.__stderr__, flush=True)


RESERVE_BYTES = 16 * 1024 * 1024


def track_size(ydl, fmt, duration):
    """Return bytes and whether a safety margin is needed for a size estimate."""
    from urllib.parse import urlsplit
    from yt_dlp.networking import HEADRequest
    from yt_dlp.networking.exceptions import RequestError

    if fmt.get("filesize", 0) and fmt["filesize"] > 0:
        return int(fmt["filesize"]), "metadata"
    # A HEAD on the direct media URL can establish the exact length. A playlist's
    # Content-Length only describes its manifest, never the whole video.
    url = fmt.get("url") or ""
    host = urlsplit(url).hostname or ""
    if fmt.get("protocol") == "https" and host.endswith(".googlevideo.com"):
        try:
            with ydl.urlopen(HEADRequest(url, headers=fmt.get("http_headers") or {},
                                         extensions={"timeout": 4})) as res:
                mime = res.headers.get("Content-Type", "").split(";")[0]
                size = res.headers.get("Content-Length", "")
                if (res.status == 200 and mime.startswith(("video/", "audio/", "application/octet-stream"))
                        and size.isdecimal() and int(size) > 0):
                    return int(size), "content-length"
        except (RequestError, OSError):
            pass
    if fmt.get("filesize_approx", 0) and fmt["filesize_approx"] > 0:
        return math.ceil(fmt["filesize_approx"]), "estimate"
    if duration and fmt.get("tbr") and duration > 0 and fmt["tbr"] > 0:
        return math.ceil(duration * fmt["tbr"] * 1000 / 8), "bitrate"
    return None, "unknown"


def direct_mp4(track):
    from urllib.parse import urlsplit
    url = urlsplit(track.get("url", ""))
    return (track.get("protocol") == url.scheme == "https" and url.hostname
            and url.hostname.endswith(".googlevideo.com") and track.get("ext") in ("mp4", "m4a")
            and type(track.get("filesize")) is int and track["filesize"] > 0)


def copy_remote_track(ydl, track, output):
    """Read the selected direct track in bounded HTTP ranges through yt-dlp's verified transport."""
    from yt_dlp.networking import Request
    size = track["filesize"]
    offset = 0
    while offset < size:
        end = min(size, offset + 8 * 1024 * 1024) - 1
        headers = dict(track.get("http_headers") or {})
        headers.update({"Range": f"bytes={offset}-{end}", "Accept-Encoding": "identity"})
        with ydl.urlopen(Request(track["url"], headers=headers)) as response:
            if response.status == 200 and offset == 0:
                end = size - 1
            elif response.status != 206 or response.headers.get("Content-Range") != f"bytes {offset}-{end}/{size}":
                raise DownloadFailure("The source returned an unexpected media byte range.")
            while offset <= end:
                data = response.read(min(256 * 1024, end - offset + 1))
                if not data:
                    raise DownloadFailure("The source ended before the selected track was complete.")
                output.write(data)
                offset += len(data)
            if response.read(1):
                raise DownloadFailure("The source returned excess media bytes.")


def stream_mux_parts(ydl, tracks, directory, video_id):
    from concurrent.futures import ThreadPoolExecutor
    from media_parts import PART_BYTES, part_path, split_stream

    video, audio = tracks
    # FFmpeg can seek the audio. Hold the first output parts in RAM until the
    # audio file is released, so both copies never compete for disk space.
    audio_path = directory / "mux-audio.m4a"
    with audio_path.open("xb") as sound:
        copy_remote_track(ydl, audio, sound)
    held = {}
    hold_count = (audio_path.stat().st_size + PART_BYTES - 1) // PART_BYTES

    def open_part(index):
        if index < hold_count:
            held[index] = io.BytesIO()
            return contextlib.nullcontext(held[index])
        return part_path(directory, video_id, index).open("xb")

    with tempfile.TemporaryFile() as errors:
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-xerror", "-nostdin",
               "-protocol_whitelist", "pipe", "-i", "pipe:0",
               "-protocol_whitelist", "file", "-i", str(audio_path),
               "-map", "0:v:0", "-map", "1:a:0", "-map_metadata", "-1", "-c", "copy",
               "-movflags", "+empty_moov+frag_keyframe+default_base_moof", "-f", "mp4", "pipe:1"]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors) as proc, ThreadPoolExecutor(max_workers=1) as pool:
            def feed_video():
                with proc.stdin as incoming:
                    copy_remote_track(ydl, video, incoming)
            feeder = pool.submit(feed_video)
            try:
                manifest = split_stream(proc.stdout, directory, video_id, open_part=open_part)
            except BaseException:
                proc.kill()
                raise
            finally:
                proc.stdout.close()
                status = proc.wait()
                if status:
                    errors.seek(0)
                    report_ffmpeg_failure(RuntimeError(errors.read(16384).decode(errors="replace")))
                try:
                    feeder.result()
                except BrokenPipeError:
                    if not status:
                        raise
            if status:
                raise DownloadFailure(f"Streaming FFmpeg exited with status {status}.")

    audio_path.unlink()
    for index, buffer in held.items():
        with buffer, part_path(directory, video_id, index).open("xb") as output:
            output.write(buffer.getbuffer())
    return manifest


def select_source_formats(ydl, ctx, source_height, scratch, output, duration, *, exact=False):
    formats = ctx["formats"]
    offered = sorted({format_summary(fmt) for fmt in formats})
    print("Offered formats (height/container/video/audio): " + (", ".join(offered[:60]) or "none"),
          file=sys.__stderr__, flush=True)
    scratch_free = shutil.disk_usage(scratch).free
    output_free = shutil.disk_usage(output).free
    report = {"cap": source_height, "scratch_free": scratch_free, "output_free": output_free,
              "reserve": RESERVE_BYTES, "offers": {}, "selected": None}
    # yt-dlp already sorted by resolution, container preference and quality.
    audio = [f for f in reversed(formats) if f.get("vcodec") == "none" and f.get("acodec") not in (None, "none")]
    sizes = {}
    choice = None
    selector = ydl.build_format_selector("bv*+ba/b[vcodec!=none][acodec!=none]")
    for video in reversed(formats):
        sides = [n for n in (video.get("width"), video.get("height")) if type(n) is int and n > 0]
        if video.get("vcodec") in (None, "none") or not sides or min(sides) > source_height:
            continue
        if exact and min(sides) != source_height:
            continue
        for sound in ([None] if video.get("acodec") not in (None, "none") else audio):
            tracks = [sound, video] if sound else [video]
            for track in tracks:
                if id(track) not in sizes:
                    sizes[id(track)] = track_size(ydl, track, duration)
            measurements = [sizes[id(track)] for track in tracks]
            if any(n is None for n, _ in measurements):
                report["offers"].setdefault(min(sides), None)
                continue
            source_bytes = sum(n for n, _ in measurements)
            # Exact input sizes already include their container overhead.
            budget = sum(math.ceil(n * (1.25 if kind in ("bitrate", "estimate") else 1))
                         for n, kind in measurements)
            candidate = next(iter(selector({**ctx, "formats": tracks})), None)
            if not candidate:
                continue
            # yt-dlp may retain inputs while merging, applying an HLS fixup, or converting.
            fixup = any(t.get("protocol", "").startswith("m3u8") or t.get("stretched_ratio") for t in tracks)
            conversion = candidate.get("ext") != "mp4"
            # A stream-copy merge rewrites the container but preserves the encoded packets.
            final_bytes = (budget * 2 if conversion else
                           math.ceil(budget * 1.02) if sound or fixup else budget)
            peak = budget + final_bytes if sound or fixup or conversion else budget
            streaming = bool(exact and sound and all(direct_mp4(t) for t in tracks)
                             and sound["filesize"] <= 64 * 1024 * 1024)
            if streaming:
                peak = final_bytes
            needed = peak + RESERVE_BYTES
            entry = {"source_bytes": source_bytes, "scratch_needed": needed,
                     "size_basis": [kind for _, kind in measurements]}
            previous = report["offers"].get(min(sides))
            if previous is None or needed < previous["scratch_needed"]:
                report["offers"][min(sides)] = entry
            if choice is None and needed <= scratch_free and final_bytes + RESERVE_BYTES <= output_free:
                choice = dict(candidate, _osc_stream_mux=True) if streaming else candidate
                report["selected"] = dict(entry, resolution=min(sides),
                                          tracks=[format_summary(t) for t in (candidate.get("requested_formats") or [candidate])])
    print("DISK_FORMAT_REPORT " + json.dumps(report, separators=(",", ":")), file=sys.__stderr__, flush=True)
    if choice is not None:
        print("Selected source: " + " + ".join(report["selected"]["tracks"]), file=sys.__stderr__, flush=True)
        yield choice


@contextlib.contextmanager
def runtime_ca(scratch):
    """Let yt-dlp/OpenSSL use the private tool VM's trust store and runtime CA bundles."""
    defaults = ssl.get_default_verify_paths()
    file_var, dir_var = defaults.openssl_cafile_env, defaults.openssl_capath_env
    original = {key: os.environ.get(key) for key in (file_var, dir_var)}
    base_file = original[file_var] or defaults.cafile
    if not base_file and Path("/etc/ssl/certs/ca-certificates.crt").is_file():
        base_file = "/etc/ssl/certs/ca-certificates.crt"
    files = []
    directories = []
    labels = ["system"]
    for name in (file_var, "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "NODE_EXTRA_CA_CERTS"):
        value = base_file if name == file_var else os.environ.get(name)
        if not value:
            continue
        path = Path(value)
        if path.is_file():
            if path not in files:
                files.append(path)
        elif name in ("REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE") and path.is_dir():
            directories.append(str(path))
        else:
            raise DownloadFailure(f"Configured CA source {name} is unavailable in the private tool.")
        if os.environ.get(name):
            labels.append(name)
    try:
        if len(files) > 1:
            bundle = scratch / "trusted-ca.pem"
            bundle.write_bytes(b"\n".join(path.read_bytes() for path in files))
            os.environ[file_var] = str(bundle)
        elif files:
            os.environ[file_var] = str(files[0])
        if directories:
            existing = original[dir_var] or defaults.capath
            os.environ[dir_var] = os.pathsep.join(filter(None, [existing, *directories]))
        # This line contains only fixed configuration names, never paths or credential values.
        print("TLS certificate verification enabled. CA sources: " + ", ".join(labels),
              file=sys.__stderr__, flush=True)
        yield
    finally:
        for key, value in original.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def report_ffmpeg_failure(exc):
    # Pinned yt-dlp retains the process status and stderr in real_run_ffmpeg's
    # traceback. Its public exception carries only the last stderr line.
    stderr = str(exc)
    for frame, _ in traceback.walk_tb(exc.__traceback__):
        if (frame.f_globals.get("__name__") == "yt_dlp.postprocessor.ffmpeg"
                and frame.f_code.co_name == "real_run_ffmpeg"):
            code = frame.f_locals.get("returncode")
            if type(code) is int:
                print(f"  FFmpeg exit code {code}", file=sys.stderr)
            captured = frame.f_locals.get("stderr")
            if isinstance(captured, str):
                stderr = captured
            break

    # Emit only fixed FFmpeg phrases. Any line (even an error line) can also
    # carry input URLs, auth headers, cookie values, or untrusted media metadata.
    phrases = (
        "No space left on device", "Disk quota exceeded", "File too large",
        "Cannot allocate memory", "Permission denied", "Read-only file system",
        "No such file or directory", "Input/output error", "Broken pipe",
        "moov atom not found", "partial file", "Invalid data found when processing input",
        "does not contain any stream", "matches no streams", "Could not find codec parameters",
        "Could not find tag for codec", "not currently supported in container",
        "Could not write header", "Error writing trailer", "Error closing file",
        "Error opening input", "Error opening output", "Invalid argument",
        "Protocol not found", "Server returned 403 Forbidden", "Connection timed out",
        "Error splitting the argument list", "Unrecognized option", "Conversion failed",
    )
    lower = stderr.lower()
    matches = [phrase for phrase in phrases if phrase.lower() in lower]
    for phrase in matches:
        print(f"  FFmpeg: {phrase}", file=sys.stderr)
    if not matches:
        print("  FFmpeg: no recognized diagnostic in stderr", file=sys.stderr)


def report_scratch_media(root):
    # Stat only our generated filenames, while TemporaryDirectory still exists.
    # Print fixed labels and measurements, never content, headers or paths.
    try:
        print(f"  Temporary disk free: {shutil.disk_usage(root).free} bytes", file=sys.__stderr__)
        for path in sorted(root.glob("source.*")):
            if not re.fullmatch(r"source(?:\.(?:f[0-9]+|temp))?\.(?:mp4|m4a|webm|mkv|3gp)", path.name):
                continue
            with path.open("rb") as source:
                head = source.read(256)
            signature = "unrecognized"
            if head[4:8] in (b"ftyp", b"styp", b"moof"):
                signature = "ISO base media"
            elif head.startswith(bytes.fromhex("1a45dfa3")):
                signature = "Matroska/WebM"
            elif head.lstrip().lower().startswith((b"<!doctype html", b"<html")):
                signature = "HTML"
            print(f"  {path.name}: {path.stat().st_size} bytes, signature={signature}", file=sys.__stderr__)
    except OSError:
        print("  Scratch media measurements unavailable", file=sys.__stderr__)


def report_source_cause(exc):
    """yt-dlp stores extractor and transport errors separately from the wrapper traceback."""
    seen = set()
    while isinstance(exc, BaseException) and id(exc) not in seen:
        seen.add(id(exc))
        exc_info = getattr(exc, "exc_info", None)
        if exc_info and exc_info[1] is not None and exc_info[1] is not exc:
            exc = exc_info[1]
        else:
            exc = getattr(exc, "cause", None) or exc.__cause__ or exc.__context__
        if not isinstance(exc, BaseException) or id(exc) in seen:
            break
        detail = type(exc).__name__
        if detail == "FFmpegPostProcessorError" and type(exc).__module__ == "yt_dlp.postprocessor.ffmpeg":
            report_ffmpeg_failure(exc)
        if isinstance(exc, ssl.SSLCertVerificationError) and type(getattr(exc, "verify_code", None)) is int:
            detail += f" (OpenSSL verify_code {exc.verify_code})"
        status = getattr(exc, "status", None)
        if type(status) is int and 100 <= status <= 599:
            detail += f" (HTTP {status})"
        else:
            # Some extractors retain the HTTP status only in their error text.
            http = re.search(r"\bHTTP(?: Error| status(?: code)?)?[: ]+([1-5][0-9]{2})\b", str(exc), re.I)
            if http:
                detail += f" (HTTP {http[1]})"
            elif isinstance(exc, OSError) and type(exc.errno) is int:
                detail += f" (errno {exc.errno})"
        if exc.__traceback__:
            frame, line = list(traceback.walk_tb(exc.__traceback__))[-1]
            detail += f" at {Path(frame.f_code.co_filename).name}:{line} ({frame.f_code.co_name})"
        print(f"  caused by {detail}", file=sys.stderr)


def fetch(video_id, language, output, source_height=1080, formats_only=False, verify_fit=False, exact=False,
          use_replay_heatmap=True):
    from media_parts import split_file
    from caption_sources import read_youtube_track
    from youtube_cookies import for_download
    from yt_dlp import YoutubeDL

    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id) or not re.fullmatch(r"auto|skip|[a-z]{2}", language):
        raise ValueError("Invalid video ID or subtitle language.")
    if type(source_height) is not int or source_height not in (1080, 1440, 2160):
        raise ValueError("Unsupported source resolution cap.")
    url = "https://www.youtube.com/watch?v=" + video_id
    try:
        data = for_download("youtube", url, os.environ.get("OSC_YOUTUBE_COOKIES"))
    except (ValueError, OSError):
        raise DownloadFailure("The tool could not read a current Netscape-format YouTube credential.") from None
    if not data:
        raise DownloadFailure("The private tool did not receive OSC_YOUTUBE_COOKIES.")

    duration = None

    def public_only(info, *, incomplete=False):
        nonlocal duration
        if info.get("duration"):
            duration = info["duration"]
        if not incomplete and (info.get("availability") != "public" or info.get("id") != video_id
                               or info.get("is_live")):
            return "Only a public, non-live video is supported."
        return None

    with tempfile.TemporaryDirectory() as temp, runtime_ca(Path(temp)):
        root = Path(temp)
        options = {
            "compat_opts": {"no-certifi"}, "nocheckcertificate": False,
            "cookiefile": io.StringIO(data.decode("utf-8")), "quiet": True, "logger": DownloadLogger(),
            "noprogress": True, "cachedir": False, "noplaylist": True, "match_filter": public_only,
            "js_runtimes": {"deno": {"path": str(Path(__file__).resolve().parent / ".ytdeps/bin/deno")}},
            "extractor_args": {"youtube": {"skip": ["translated_subs"]}},
            "format": lambda ctx: select_source_formats(ydl, ctx, source_height, root, output, duration, exact=exact),
            "format_sort": ["res", "ext:mp4:m4a", "hasaud"], "format_sort_force": True,
            "postprocessors": [{"key": "FFmpegVideoConvertor", "preferedformat": "mp4"}],
            "outtmpl": str(root / "source.%(ext)s"),
            "socket_timeout": 25,
        }
        with YoutubeDL(options) as ydl:
            report_js_runtime(ydl)
            cookie_status = "present" if ydl.cookiejar.get_cookie_header(url) else "absent"
            print(f"YouTube watch URL cookie header: {cookie_status}", file=sys.__stderr__, flush=True)
            try:
                peaks = []
                if use_replay_heatmap and not (formats_only or verify_fit):
                    from studio_core import replay_module
                    info, peaks = replay_module().extract_with_replay(ydl, url, download=not exact)
                else:
                    info = ydl.extract_info(url, download=not (formats_only or exact))
            except Exception:
                report_scratch_media(root)
                raise
            media = root / "source.mp4"
            if not info or public_only(info):
                raise DownloadFailure("yt-dlp could not confirm that this video is public and non-live.")
            if formats_only:
                tracks = info.get("requested_formats") or [info]
                if not all(any(t.get(codec) not in (None, "", "none") for t in tracks)
                           for codec in ("vcodec", "acodec")):
                    raise DownloadFailure("Selected formats do not confirm both video and audio.")
                return [format_summary(t) for t in tracks]
            streaming = info.get("_osc_stream_mux", False)
            if exact:
                actual = [info.get("width"), info.get("height")]
                if not all(type(v) is int and v > 0 for v in actual) or min(actual) != source_height:
                    raise DownloadFailure("Selected media does not match the required source resolution.")
                if not streaming:
                    ydl.process_info(info)
            if not streaming and not media.is_file():
                raise DownloadFailure("yt-dlp finished without producing the merged MP4.")
            if verify_fit and not streaming:
                # Exercise the same final move, including a cross-filesystem copy if needed.
                moved = output / (video_id + ".mp4")
                try:
                    shutil.move(str(media), moved)
                    size = moved.stat().st_size
                    if not size:
                        raise DownloadFailure("Verification produced an empty MP4.")
                    print(f"VERIFIED_MP4_BYTES {size}", file=sys.__stderr__, flush=True)
                finally:
                    moved.unlink(missing_ok=True)
                return [format_summary(t) for t in info.get("requested_formats") or [info]]
            if peaks:
                # Keep cookies, URLs and arbitrary extractor metadata in this tool.
                with contextlib.suppress(OSError):
                    (output / "replay.json").write_text(json.dumps(peaks), encoding="utf-8")
            if language != "skip":
                cues, lang, source = read_youtube_track(ydl, info, None if language == "auto" else language)
                if cues:
                    # Only sanitized caption fields leave the tool with the media.
                    track = {"source": source, "language": lang, "cues": [asdict(cue) for cue in cues]}
                    (output / "captions.json").write_text(json.dumps(track), encoding="utf-8")
            with tempfile.TemporaryDirectory(dir=output) as staging:
                folder = Path(staging)
                manifest = (stream_mux_parts(ydl, info["requested_formats"], folder, video_id) if streaming
                            else split_file(media, folder, video_id))
                for part in sorted(folder.glob("*.part")):
                    part.rename(output / part.name)
                receipt = folder / f"{video_id}.parts.json"
                receipt.rename(output / receipt.name)
            print(f"TOOL_MP4_PARTS parts={manifest['parts']} bytes={manifest['bytes']} sha256={manifest['sha256']}",
                  file=sys.__stderr__, flush=True)


def main(argv):
    if not argv or argv in (["--help"], ["--version"]):
        print("Fetch one public YouTube video for a Starwish job.")
        return 0
    formats_only = argv[0] == "--formats-only"
    verify_fit = argv[0] == "--verify-fit"
    if formats_only or verify_fit:
        argv = argv[1:]
    options = {}
    if len(argv) == 5 and argv[-1] in ("auto", "off"):
        options["use_replay_heatmap"] = argv[-1] == "auto"
        argv = argv[:-1]
    exact = len(argv) == 4 and argv[-1] == "exact"
    if exact:
        options["exact"] = True
    if len(argv) == 4 and argv[-1] in ("exact", "up-to"):
        argv = argv[:-1]
    if len(argv) not in (2, 3) or (len(argv) == 3 and argv[2] not in ("1080", "1440", "2160")):
        return 2
    # Keep all downloader and FFmpeg diagnostics private. They can contain signed URLs.
    try:
        with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            tracks = fetch(argv[0], argv[1], Path(os.environ["STARWISH_OUTPUT_DIR"]),
                           int(argv[2]) if len(argv) == 3 else 1080, formats_only, verify_fit, **options)
    except Exception as exc:
        msg = str(exc).lower()
        if isinstance(exc, DownloadFailure):
            print(str(exc), file=sys.stderr)
        elif "not a bot" in msg or "sign in" in msg or "cookies are no longer valid" in msg:
            print("YouTube declined this authenticated session.", file=sys.stderr)
        elif "requested format is not available" in msg:
            print("YouTube did not offer a playable video and audio combination.", file=sys.stderr)
        elif "403" in msg or "429" in msg:
            print("The source server denied or rate-limited the media request.", file=sys.stderr)
        elif "ffmpeg" in msg or "ffprobe" in msg:
            print("Download or merging failed in FFmpeg/ffprobe.", file=sys.stderr)
        elif isinstance(exc, ImportError):
            print("The private downloader is missing a runtime dependency.", file=sys.stderr)
        elif isinstance(exc, OSError):
            print(f"Private downloader filesystem or network failure (errno {exc.errno}).", file=sys.stderr)
        else:
            print(f"Private YouTube downloader failed ({type(exc).__name__}).", file=sys.stderr)
        # Report code locations only. Exception messages, locals and source text can contain session data.
        frames = list(traceback.walk_tb(exc.__traceback__))
        for frame, line in frames:
            if frame.f_globals.get("__name__") == __name__ or frame is frames[-1][0]:
                code = frame.f_code
                print(f"  at {Path(code.co_filename).name}:{line} ({code.co_name})", file=sys.stderr)
        report_source_cause(exc)
        return 1
    print("YOUTUBE_FORMATS_READY " + json.dumps(tracks) if formats_only or verify_fit else "YOUTUBE_SOURCE_READY")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent / ".ytdeps"))
    sys.exit(main(sys.argv[1:]))
