"""Offline Auto Clip jobs. Only the optional link service can fetch remote media."""
import http.client
import json
import os
import re
import select
import time
import urllib.parse
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

from fastapi import HTTPException
from pydantic import Field

from .. import store as jobs, worker
from ..config_adapter import resolve_upload_path
from ..models import ClipDetail, JobStatus
from ..routes.files import _output_path
from . import detection, highlights, render, store, tasks, timeline
from .captions import Cut, Strict, fonts
from .capture import Capture
from .framing import Framing, View, oriented


class Options(Strict):
    upload_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")
    url: str = Field(default="", max_length=4096)
    count: int = Field(default=3, ge=1, le=10)
    seconds: int = Field(default=30, ge=3, le=120)
    language: Literal["", "id", "en", "ms"] = ""
    topic: str = Field(default="", max_length=160)
    ratio: Literal["9:16", "16:9", "1:1", "3:4", "4:5"] = "9:16"
    srt: str = Field(default="", max_length=512000)


def resolve(options, host):
    url = options.url.strip()
    if bool(url) == bool(options.upload_id):
        raise HTTPException(422, "Pilih satu sumber video.")
    if options.upload_id:
        return store.upload_name(options.upload_id), None, None
    try:
        u = urllib.parse.urlsplit(url)
        if not u.hostname or u.username is not None or u.password is not None:
            raise ValueError
        if u.scheme in ("http", "https") and (u.netloc == host or u.hostname in ("localhost", "127.0.0.1", "::1")):
            match = re.fullmatch(r"/job/([a-f0-9]{12})(?:/clip/([a-f0-9]{32})/edit)?/?", u.path)
            if not match or not jobs.get_job(match[1]):
                raise HTTPException(422, "Gunakan link halaman video atau klip dari pustaka ini.")
            clips = store.generations(match[1])
            if not clips:
                raise HTTPException(422, "Video ini belum memiliki sumber yang dapat digunakan.")
            return None, store.get(match[1], match[2] or clips[0]["id"]), None
        if u.scheme != "https" or u.port not in (None,443) or "\\" in url:
            raise ValueError
    except ValueError:
        raise HTTPException(422, "Gunakan link HTTPS publik atau link video pustaka.") from None
    if os.getenv("OSC_LINK_IMPORT") != "1":
        raise HTTPException(422, "Pengunduh tidak aktif. Pilih video lokal atau link pustaka.")
    return None, None, url


def start(options, host):
    name, previous, url = resolve(options, host)
    # Never persist a signed URL, raw transcript or client-supplied path.
    label = ("Video dari " + urllib.parse.urlsplit(url).hostname if url else
             "Pustaka · " + previous["job"] if previous else name[13:])
    config = options.model_dump(exclude={"url","srt","upload_id"})
    job = jobs.create_job(upload_filename=name, source="local", config=dict(auto=True, label=label, **config))
    worker.schedule(job, generate, job, options, name, previous, url)
    return job


def download(url, target, report):
    limit = 1024**3
    conn = http.client.HTTPConnection("links", 8090, timeout=20)
    try:
        conn.request("POST", "/video", json.dumps({"url":url}), {"Content-Type":"application/json"})
        # The sidecar sends headers once the download is ready. Keep the job
        # cancellable while waiting, so a slow remote host cannot block exports.
        deadline = time.monotonic()+920
        while not select.select([conn.sock], [], [], .5)[0]:
            report(0)
            if time.monotonic() >= deadline:
                raise ValueError("Waktu unduhan habis. Coba lagi atau gunakan file lokal.")
        response = conn.getresponse()
        total = int(response.getheader("Content-Length") or "0")
        if response.status != 200 or not 0 < total <= limit:
            raise ValueError("Link tidak dapat diunduh. Gunakan video publik non-live atau unggah berkas.")
        render.require_space(target.parent,total*2)
        with target.open("xb") as out:
            while chunk := response.read(1024*512):
                out.write(chunk)
                report(out.tell()*100//total)
            if out.tell() != total:
                raise ValueError("Unduhan terputus. Coba lagi atau unggah berkas.")
    except (http.client.HTTPException, OSError) as exc:
        if getattr(exc,"errno",None) == 28:
            raise
        raise ValueError("Pengunduh tidak terhubung. Periksa internet atau gunakan video lokal.") from None
    finally:
        conn.close()


def make_clip(capture, options, rank, span, work, report):
    start, stop, text = span
    media = capture.media
    first = timeline.frame(start)
    last = max(first+1,timeline.frame(stop))
    start, stop = timeline.millis(first), min(media["duration"],timeline.millis(last))
    cut = Cut(id="main",first=first,stop=last)
    lock = None
    if detection.available():
        proxy = dict(job=capture.job, generation=capture.generation, info=dict(
            source_hash=capture.source_hash,source_media=media,parts=[]))
        try:
            lock = detection.detect(proxy,work,lambda p:report(p//8),cut,False)["detected"]
        except ValueError:
            pass  # Center crop is always editable.
    w,h = oriented(media)
    framing = Framing(ratio=options.ratio, source_width=w, source_height=h,
                      render_height="720", default=View(mode="auto",detected=lock))
    (width,height),layouts = framing.resolve(media,[cut])
    target = _output_path(capture.job, f"clip-{rank:02d}.mp4")
    staged = target.with_suffix(".part.mp4")
    src = capture.folder / "source.media"
    info = render.make_master(src, staged, start, stop, lambda p:report(12+p//2),
                              layout=(layouts[cut.id].game,width,height))
    preset = "HORMOZI" if "HORMOZI" in fonts() else next(iter(fonts()))
    cfg = SimpleNamespace(use_advanced_text=False, use_advanced_text_on_hook=False,
                          render_output_height="720", gaya_font_aktif=preset, no_subs=False,
                          use_karaoke_effect=True, max_kata_per_subtitle=5)
    row = dict(rank=rank, ratio=options.ratio, status="success")
    capture.finalize(cfg,row,staged,[staged],voice_segments=[],overlays=[],bgm=None,speakers=[],
                     split=False,main=staged,hook=None,voice=None,bounds=(start/1000,stop/1000),
                     spans=None,hook_bounds=None,hook_spans=None,custom_hook=False,
                     report=lambda p:report(62+p*37//100))
    report(99)
    staged.replace(target)
    row = capture.publish(row)
    if not row.get("editor_id"):
        target.unlink(missing_ok=True)
        raise ValueError("Klip gagal disimpan ke editor.")
    title = " ".join(text.split()[:11]) or f"Klip {rank}"
    return ClipDetail(rank=rank,filename=target.name,title=title,duration=info["duration"]/1000,
                      start_time=start/1000,end_time=stop/1000,
                      download_url=f"/api/outputs/{capture.job}/{target.name}",
                      metadata=dict(editor_id=row["editor_id"], auto=True, ratio=options.ratio,
                                    captions=bool(text), crop="face" if lock else "center"))


def generate(job, options, name, previous, url):
    capture = Capture(job)
    clips = []
    last = None

    def progress(step, number, text, value):
        nonlocal last
        if jobs.is_cancel_requested(job):
            raise render.Cancelled
        key = (step,text,int(value))
        if key != last:
            jobs.update_progress(job,step,number,7,text,int(value))
            last = key

    try:
        with tasks.workspace() as work:
            jobs.set_status(job, JobStatus.DOWNLOADING)
            progress("download",1,"Mengambil video" if url else "Membuka sumber lokal",1)
            if url:
                source = work / "video.media"
                download(url, source, lambda p:progress("download",1,"Mengunduh video",1+p//10))
            elif previous:
                source, _ = timeline.source(previous)
                if not source:
                    raise ValueError("Sumber asli tidak tersedia. Hubungkan kembali melalui editor.")
            else:
                source = Path(resolve_upload_path(name))
            meta = render.probe(source)
            if not 1000 <= meta["duration"] <= 7200000:
                raise ValueError("Auto Clip mendukung video antara satu detik dan dua jam.")
            render.require_space(work, source.stat().st_size + meta["duration"]*34)
            jobs.set_status(job, JobStatus.TRANSCRIBING)
            def speech(p):
                progress("transcribe",2,"Membaca SRT" if options.srt else "Transkripsi lokal · Whisper",12+p*38//100)
            speech(0)
            segments, origin = highlights.transcribe(source,meta,work,options,speech)
            capture.source(source, segments, origin)
            if not capture.ready:
                raise ValueError("Sumber gagal disimpan. Periksa ruang penyimpanan.")
            jobs.set_status(job, JobStatus.ANALYZING)
            def analyze(p):
                progress("analyze",3,"Memilih bagian video · MiniLM",51+p//10)
            analyze(0)
            spans = highlights.select(capture.words,meta["duration"],options.count,options.seconds,
                                      options.topic.strip(),analyze)
            jobs.set_status(job, JobStatus.RENDERING)
            _output_path(job).mkdir(parents=True, exist_ok=True)
            for rank,span in enumerate(spans,1):
                def advance(p):
                    progress("render",6,f"Menyiapkan klip {rank} dari {len(spans)}",
                             62+37*((rank-1)*100+p)//(100*len(spans)))
                advance(0)
                clips.append(make_clip(capture,options,rank,span,work,advance))
                # Each card is ready as soon as its own master and draft are durable.
                jobs.update_job(job, clips=clips.copy())
            jobs.finish_job(job, clips=clips)
    except render.Cancelled:
        jobs.finish_job(job, clips=clips)
    except Exception as exc:
        jobs.finish_job(job, clips=clips, error=tasks.message(exc))
    finally:
        capture.finish()
        for file in _output_path(job).glob("clip-*.part.mp4"):
            file.unlink(missing_ok=True)
