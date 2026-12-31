"""Optional downloader. No mounts, cookies, user files or published ports."""
import asyncio
import ipaddress
import json
import os
import signal
import socket
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
slot = asyncio.Semaphore(1)
LIMIT = 1024**3


def public_address(host):
    ip = ipaddress.ip_address(host)
    if ip.version == 6 and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return ip.is_global and not ip.is_multicast and not ip.is_reserved


def restrict_network(event, args):
    # Enforce at connect time too, after DNS, on redirects and extractor requests.
    if event == "socket.connect":
        _, addr = args
        if not isinstance(addr, tuple) or addr[1] not in (80, 443) or not public_address(addr[0]):
            raise PermissionError("non-public media address")


def download(url):
    import yt_dlp
    u = urlsplit(url)
    if (u.scheme != "https" or not u.hostname or u.port not in (None, 443)
            or u.username is not None or u.password is not None):
        raise ValueError("HTTPS required")
    if not all(public_address(x[4][0]) for x in socket.getaddrinfo(u.hostname, 443)):
        raise ValueError("Non-public host")
    sys.addaudithook(restrict_network)
    # Only native HTTP downloads. FFmpeg can mux downloaded files, never playlists.
    def allowed(row, *, incomplete):
        if row.get("is_live") or (row.get("duration") or 0) > 7200:
            return "live or too long"

    def limit(_):
        if sum(p.stat().st_size for p in Path.cwd().iterdir() if p.is_file()) > LIMIT:
            raise ValueError("Too large")

    with yt_dlp.YoutubeDL({
        "noplaylist": True, "playlistend": 1, "max_downloads": 1,
        "format": ("bv[protocol=https][height<=1080]+ba[protocol=https]/"
                   "b[protocol=https][height<=1080]/b[protocol=https]"),
        "outtmpl": "video.%(ext)s", "merge_output_format": "mp4",
        "max_filesize": LIMIT, "progress_hooks": [limit], "match_filter": allowed,
        "socket_timeout": 20, "retries": 2, "extractor_retries": 1,
        "js_runtimes": {"node": {}}, "cachedir": False, "proxy": "",
        "allowed_extractors": ["youtube", "tiktok", "instagram", "generic"],
        "quiet": True, "no_warnings": True,
    }) as ydl:
        try:
            ydl.extract_info(url, download=True)
        except yt_dlp.utils.MaxDownloadsReached:
            pass


@app.post("/video")
async def video(request: Request):
    if request.headers.get("origin") or request.headers.get("content-type") != "application/json":
        raise HTTPException(403)
    url = (await request.json()).get("url")
    if not isinstance(url, str) or not 1 <= len(url) <= 4096:
        raise HTTPException(422)
    async with slot:
        folder = tempfile.TemporaryDirectory()
        try:
            proc = await asyncio.create_subprocess_exec(
                sys.executable, __file__, cwd=folder.name, stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
                start_new_session=True)
            try:
                async with asyncio.timeout(900):
                    proc.stdin.write(json.dumps(url).encode())
                    proc.stdin.close()
                    while proc.returncode is None:
                        if await request.is_disconnected():
                            raise HTTPException(499)
                        await asyncio.sleep(.4)
            finally:
                if proc.returncode is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                    await proc.wait()
            files = [p for p in Path(folder.name).glob("video.*")
                     if p.suffix.lower() in {".mp4", ".webm", ".mov", ".mkv", ".avi", ".flv", ".m4v"}
                     and not p.is_symlink()]
            if proc.returncode or len(files) != 1 or not 0 < files[0].stat().st_size <= LIMIT:
                raise HTTPException(422)
            return FileResponse(files[0], media_type="application/octet-stream",
                                background=BackgroundTask(folder.cleanup))
        except BaseException:
            folder.cleanup()
            raise


if __name__ == "__main__":
    download(json.load(sys.stdin))
