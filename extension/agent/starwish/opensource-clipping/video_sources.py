"""Parse one Studio source. Only canonical links reach the public download tool."""

import re
from typing import NamedTuple
from urllib.parse import parse_qs, urlsplit


PUBLIC_PLATFORMS = ("gdrive", "tiktok", "instagram")


class PublicVideo(NamedTuple):
    platform: str
    url: str


def _query_id(query, key):
    values = parse_qs(query, keep_blank_values=True).get(key, [])
    return values[0] if len(values) == 1 else ""


def parse_video_url(url, platform=None):
    """Return a YouTube ID for the private tool or a public single-video link."""
    if (not isinstance(url, str) or not 1 <= len(url) <= 4096 or not url.isprintable()
            or any(c.isspace() for c in url) or "\\" in url):
        raise ValueError("Provide one HTTPS video URL.")
    parsed = urlsplit(url)
    host, path = parsed.netloc.lower(), parsed.path
    if parsed.scheme != "https":
        raise ValueError("Video URLs must use HTTPS.")
    if host in ("www.youtube.com", "youtube.com", "m.youtube.com", "youtu.be"):
        if platform not in (None, "youtube"):
            raise ValueError("The video URL does not match source.")
        if host == "youtu.be":
            video_id = path.removeprefix("/")
        elif path == "/watch":
            video_id = _query_id(parsed.query, "v")
        else:
            video_id = path.removeprefix("/shorts/") if path.startswith("/shorts/") else ""
        if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
            raise ValueError("Use an HTTPS YouTube watch, shorts or youtu.be link to one video.")
        return video_id
    if platform == "youtube":
        raise ValueError("youtube_url requires an HTTPS YouTube video.")
    if host == "drive.google.com":
        match = re.fullmatch(r"/file/d/([\w-]+)(?:/(?:view|preview|edit))?/?", path, re.ASCII)
        file_id = match[1] if match else _query_id(parsed.query, "id") if path in ("/open", "/uc") else ""
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,256}", file_id):
            raise ValueError("Use a public Google Drive file link, not a folder.")
        video = PublicVideo("gdrive", f"https://drive.google.com/uc?id={file_id}")
    elif host in ("www.tiktok.com", "tiktok.com", "m.tiktok.com", "vm.tiktok.com", "vt.tiktok.com"):
        if host in ("vm.tiktok.com", "vt.tiktok.com"):
            valid = re.fullmatch(r"/[A-Za-z0-9_-]{1,64}/?", path)
        else:
            host = "www.tiktok.com"
            valid = re.fullmatch(r"/(?:@[A-Za-z0-9_.-]{1,64}/video/[0-9]{1,32}|t/[A-Za-z0-9_-]{1,64})/?", path)
        if not valid:
            raise ValueError("Use a single TikTok video link.")
        video = PublicVideo("tiktok", f"https://{host}{path}")
    elif host in ("www.instagram.com", "instagram.com"):
        match = re.fullmatch(r"/(?:[A-Za-z0-9_.]+/)?(p|reels?|tv)/([A-Za-z0-9_-]{1,64})/?", path)
        if not match:
            raise ValueError("Use an Instagram Reel or single video post.")
        video = PublicVideo("instagram", f"https://www.instagram.com/{match[1]}/{match[2]}/")
    else:
        raise ValueError("Use an HTTPS YouTube, Google Drive, TikTok or Instagram video link.")
    if platform is not None and platform != video.platform:
        raise ValueError("The video URL does not match source.")
    return video


def source_from_params(params):
    if "youtube_url" in params:
        if "url" in params or "source" in params:
            raise ValueError("Use youtube_url alone or the Studio url and source fields.")
        return parse_video_url(params["youtube_url"], "youtube")
    if "source" in params:
        if params["source"] not in ("youtube", *PUBLIC_PLATFORMS):
            raise ValueError("source must be youtube, gdrive, tiktok or instagram.")
        if "url" not in params:
            raise ValueError("source requires a video url.")
    if "url" in params:
        return parse_video_url(params["url"], params.get("source"))
    return None
