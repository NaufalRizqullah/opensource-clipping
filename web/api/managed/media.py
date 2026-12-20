"""Private MP4 ingress and verified, job-relative output references."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
from urllib.parse import urlsplit

import httpx

from .store import JobError


def url_id(url):
    return hashlib.sha256(url.encode("utf-8")).hexdigest()


def approved_urls(config):
    # The operator authorizes an exact direct MP4 URL for one account. Never
    # accept a user-supplied hostname, redirect or provider configuration.
    sources = {}
    for owner, urls in config.items():
        if not isinstance(urls, list):
            raise ValueError("Expected a list of approved URLs per owner")
        for url in urls:
            parts = urlsplit(url)
            if (parts.scheme != "https" or not parts.hostname or parts.username is not None
                    or parts.fragment or parts.port not in (None, 443)
                    or not url.isascii() or re.search(r"[\s\\\x00-\x1f]", url)):
                raise ValueError("Invalid approved HTTPS URL")
            sources[owner, url_id(url)] = url
    return sources


def probe(path: Path, max_seconds=None):
    try:
        result = subprocess.run([
            "ffprobe", "-v", "error", "-protocol_whitelist", "file", "-f", "mov",
            "-select_streams", "V:0", "-show_entries", "stream=width,height,duration:format=duration",
            "-of", "json", str(path),
        ], capture_output=True, check=True, timeout=20)
        info = json.loads(result.stdout)
        video = info["streams"][0]
        duration = float(info["format"]["duration"])
        length = float(video.get("duration", duration))
        if (not video["width"] or not video["height"]
                or not all(math.isfinite(t) and t > 0 for t in (duration, length))):
            raise ValueError
    except FileNotFoundError:
        raise JobError(503, "PROBE_UNAVAILABLE") from None
    except (OSError, subprocess.SubprocessError, KeyError, TypeError, ValueError, IndexError):
        raise JobError(422, "INVALID_VIDEO") from None
    if max_seconds is not None and max(duration, length) > max_seconds:
        raise JobError(413, "DURATION_LIMIT")
    return math.ceil(max(duration, length) * 1000) if max_seconds is not None else None


def check_source(path, limits):
    if (path.resolve() != path or not path.is_file() or not path.stat().st_size):
        raise JobError(422, "INVALID_VIDEO")
    if path.stat().st_size > limits.max_bytes:
        raise JobError(413, "SIZE_LIMIT")
    return probe(path, limits.max_seconds)


def fetch(url, path, limits, cancelled, transport=None):
    try:
        with httpx.Client(transport=transport, trust_env=False, follow_redirects=False,
                          timeout=20, headers={"Accept-Encoding": "identity"}) as client:
            with client.stream("GET", url) as response:
                if response.status_code in (408, 429, 500, 502, 503, 504):
                    raise JobError(503, "SOURCE_BUSY")
                if response.status_code != 200 or response.headers.get("content-encoding", "identity") != "identity":
                    raise JobError(422, "SOURCE_REJECTED")
                with path.open("xb") as out:
                    for chunk in response.iter_bytes(1024 * 256):
                        if cancelled():
                            raise JobError(409, "CANCELLED")
                        if out.tell() + len(chunk) > limits.max_bytes:
                            raise JobError(413, "SIZE_LIMIT")
                        out.write(chunk)
    except httpx.TransportError:
        raise JobError(503, "SOURCE_BUSY") from None


SUFFIXES = {"video": (".mp4",), "subtitle": (".srt", ".ass", ".vtt"),
            "thumbnail": (".jpg", ".jpeg", ".png", ".webp")}


def valid_file(root, name, kind):
    if not isinstance(name, str) or not name or kind not in SUFFIXES:
        return None
    try:
        path = root / name
        if (path.is_relative_to(root) and path.resolve() == path
                and path.suffix.lower() in SUFFIXES[kind] and path.is_file()
                and path.stat().st_size > 0):
            return path
    except (OSError, ValueError, RuntimeError):
        pass
    return None


def read_receipt(index, limit):
    """Validate a previously promoted directory independently of SQLite."""
    try:
        receipt = json.loads(index.read_text(encoding="utf-8"))
        status, clips, error = receipt["status"], receipt["clips"], receipt["error"]
        if (status not in ("completed", "partial", "cancelled", "failed")
                or not isinstance(clips, list) or len(clips) > limit
                or (not clips and status in ("completed", "partial"))
                or (error is not None and not re.fullmatch("[A-Z0-9_]{1,64}", error))):
            raise ValueError
        for clip in clips:
            rank, files = clip["rank"], clip["artifacts"]
            if (type(rank) is not int or rank < 1 or not isinstance(files, dict)
                    or "video" not in files or set(clip) != {"rank", "artifacts"}):
                raise ValueError
            for kind, name in files.items():
                path = valid_file(index.parent, name, kind)
                if not path or name != f"{rank}-{kind}{path.suffix}":
                    raise ValueError
                if kind == "video":
                    probe(path)
        return dict(status=status, clips=clips, error=error)
    except (ValueError, TypeError, KeyError, JobError):
        return dict(status="failed", clips=[], error="INVALID_ARTIFACT")


def publish(work, outputs, candidates, *, limit, status, error):
    """Promote one complete delivery directory before committing the SQLite status."""
    pending = work / "pending"
    if pending.exists():
        shutil.rmtree(pending)
    pending.mkdir()
    clips = []
    seen = set()
    for rank, sources in candidates:
        if type(rank) is not int or rank < 1 or rank in seen or len(clips) >= limit:
            continue
        video = valid_file(outputs, sources.get("video"), "video")
        if not video:
            continue
        try:
            probe(video)
        except JobError:
            continue
        artifacts = {}
        for kind in SUFFIXES:
            source = valid_file(outputs, sources.get(kind), kind)
            if source:
                name = f"{rank}-{kind}{source.suffix.lower()}"
                shutil.copyfile(source, pending / name)
                artifacts[kind] = name
        clips.append({"rank": rank, "artifacts": artifacts})
        seen.add(rank)
    if status != "cancelled" and len(clips) < len(candidates):
        status, error = ("partial" if clips else "failed"), "INVALID_ARTIFACT"
    if status != "cancelled" and not clips:
        status, error = "failed", error or "NO_ARTIFACT"
    receipt = dict(status=status, clips=clips, error=error)
    (pending / "index.json").write_text(json.dumps(receipt), encoding="utf-8")
    pending.rename(work.parent / "files")
    return receipt
