"""Offline web editor. Each media handle must belong to the job in the route."""
import asyncio
from typing import Literal
import re
import shutil
from pathlib import Path
from contextlib import closing, contextmanager
from threading import BoundedSemaphore

from fastapi import APIRouter, Depends, HTTPException, Request, Query, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import Field

from .. import store as jobs, worker
from ..config_adapter import resolve_upload_path
from ..editor import offline, render, store, tasks, timeline, media as program
from ..editor.captions import Composition, Cut, Draft, Strict, compile_ass, fonts, fonts_dir
from ..editor import arrange, detection, diagnostics, library
from ..editor import auto
from ..editor.framing import Framing
from .files import UPLOAD_DIR, _output_path

router = APIRouter(prefix="/api", tags=["editor"])
clips = APIRouter(prefix="/jobs/{job_id}/clips/{clip_id}")
_preview_slots = BoundedSemaphore(2)
_ready = False


class Upload(Strict):
    upload_id: str = Field(pattern="^[a-f0-9]{32}$")


class Import(Upload):
    start: int = Field(default=0, ge=0)
    end: int | None = Field(default=None, gt=0)
    srt: str = Field(default="", max_length=512000)


class Version(Strict):
    version: int = Field(ge=0)


class Save(Version):
    draft: Draft


class Sequence(Strict):
    cuts: list[Cut] = Field(min_length=1,max_length=128)


class Program(Strict):
    cuts: list[Cut] | None = Field(default=None,min_length=1,max_length=128)
    framing: Framing | None = None
    composition: Composition | None = None


class Revise(Strict):
    draft: Draft
    composition: Composition
    link: bool = False


class Music(Strict):
    mood: str = Field(default="chill",max_length=24)
    track: str | None = Field(default=None,pattern=r"^[a-f0-9]{64}$")


class Detect(Strict):
    cut: Cut
    gaming: bool


class Recut(Sequence):
    draft: Draft
    copies: dict[str,str] = Field(default_factory=dict,max_length=128)


class Export(Version):
    key: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,80}$")
    retry: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")


def startup():
    global _ready
    store.initialize()
    render.check_tools()
    _ready = True


@contextmanager
def validate():
    try:
        yield
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except OSError as error:
        raise HTTPException(507 if error.errno == 28 else 503, tasks.message(error)) from error


def scope(job_id: str, clip_id: str):
    if not jobs.get_job(job_id):
        raise HTTPException(404, "Job tidak ditemukan.")
    return store.get(job_id, clip_id)


def master(clip):
    path = store.clip_dir(clip["id"]) / "master.mp4"
    if not path.is_file() or path.is_symlink():
        raise HTTPException(409, "Master bersih tidak tersedia. Unduh versi yang masih tersimpan.")
    return path


@router.get("/editor/ready")
def ready():
    if offline():
        return diagnostics.status(_ready)
    return {"ready": _ready, "offline": offline(), "fonts": fonts(), "schema_version": 1,
            "capabilities": {"import_srt": True, "frame_preview": True, "recut": True, "reframe": True, "composition": True,
                             "detector": detection.available(),
                             "generation": not offline()}}


@router.get("/editor/fonts/{name}")
def font(name: str):
    if name not in {item for pair in fonts().values() for item in pair}:
        raise HTTPException(404)
    return FileResponse(fonts_dir() / name, media_type="font/ttf")


@router.post("/editor/auto", status_code=202)
async def generate(options: auto.Options, request: Request):
    if not offline() or not _ready or not diagnostics.auto_available():
        raise HTTPException(503, "Paket Auto Clip lokal belum terpasang.")
    return {"id": auto.start(options, request.url.netloc)}


@router.post("/editor/imports", status_code=202)
async def create(request: Import):
    name = store.upload_name(request.upload_id)
    if request.end is not None and request.end <= request.start:
        raise HTTPException(422, "Waktu akhir harus lebih besar dari awal.")
    return {"id": tasks.start_import(name, request)}


@router.post("/jobs/{job_id}/cancel-auto")
async def cancel_auto(job_id: str):
    if not (jobs.get_job(job_id) or {}).get("config", {}).get("auto"):
        raise HTTPException(404, "Job Auto Clip tidak ditemukan.")
    return {"requested": worker.cancel_job(job_id)}


@router.get("/jobs/{job_id}/generations")
def history(job_id: str):
    if not jobs.get_job(job_id):
        raise HTTPException(404)
    return store.generations(job_id)


@router.post("/jobs/{job_id}/prepare/{rank}", status_code=202)
async def prepare(job_id: str, rank: int):
    """An old clean render can be imported without trusting a client-supplied path."""
    job = jobs.get_job(job_id)
    if not job or job.get("config", {}).get("no_subs") is not True:
        raise HTTPException(409, "Tidak ada bukti master bebas subtitle aplikasi.")
    if worker.is_job_active(job_id) or store.job_busy(job_id):
        raise HTTPException(409, "Tunggu pemrosesan selesai.")
    for clip in job.get("clips", []):
        item = clip if isinstance(clip, dict) else clip.model_dump()
        if item["rank"] != rank or item.get("metadata", {}).get("editor_id"):
            continue
        path = _output_path(job_id, item["filename"])
        if path.is_file() and path.suffix.lower() == ".mp4":
            # Copy the verified input into a new independent job before allowing reuse.
            name = store.uid()[:12] + "_" + path.name
            target = Path(UPLOAD_DIR) / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with validate():
                render.require_space(target.parent, path.stat().st_size)
                store.preparing.add(job_id)
                try:
                    await asyncio.to_thread(shutil.copyfile, path, target)
                    request = Import(upload_id=store.remember_upload(name))
                    return {"id": tasks.start_import(name, request, final_mix=True)}
                finally:
                    store.preparing.discard(job_id)
    raise HTTPException(404, "Video asli tidak tersedia.")


@clips.get("/editor")
def read(clip=Depends(scope)):
    info = {k: clip["info"][k] for k in ("width", "height", "duration", "audio", "seam", "parts",
                                        "layout", "split", "camera_switch")
            if k in clip["info"]}
    info.update(detector=detection.available(), overlays=bool(clip["info"].get("overlays")))
    raw = clip["info"]
    info.update(mixed=bool(raw.get("bgm") or raw.get("final_mix")),final_mix=bool(raw.get("final_mix")),
                song_asset=raw.get("song_asset"),voice_asset=raw.get("voice_asset"),
                music_mode=raw.get("music_mode","ducking"),music_volume=raw.get("music_volume",25),
                inserts=[dict(asset=o.get("asset"),first=round((o.get("start") or 0)*30),
                              stop=round((o.get("end") or 0)*30)) for o in raw.get("overlays",[])])
    return {"info": info, "draft": clip["draft"], "version": clip["version"],
            "source": timeline.describe(clip),
            "active": clip["active"], "versions": store.history(clip["id"]),
            "editable": (store.clip_dir(clip["id"]) / "master.mp4").is_file()}


@clips.get("/media/{asset_id}")
def media(asset_id: str, download: bool = False, clip=Depends(scope)):
    if asset_id not in ("original", "master") and store.task(clip["id"], asset_id)["status"] != "succeeded":
        raise HTTPException(404)
    path = store.clip_dir(clip["id"]) / (asset_id + ".mp4")
    if not path.is_file() or path.is_symlink() or path.resolve().parent != store.clip_dir(clip["id"]):
        raise HTTPException(404, "Media tidak tersedia.")
    return FileResponse(path, media_type="video/mp4", headers={"Cache-Control": "private, no-cache"},
                        filename=f"clip-{clip['rank']}-{asset_id[:10]}.mp4" if download else None)


@clips.post("/preview-ass")
def preview_ass(draft: Draft, clip=Depends(scope)):
    with validate():
        return Response(compile_ass(draft,timeline.program_info(clip,draft.cuts,draft.framing,draft.composition)), media_type="text/plain")


@clips.post("/preview-frame")
def preview_frame(draft: Draft, ms: int, clip=Depends(scope)):
    with validate():
        info = timeline.program_info(clip,draft.cuts,draft.framing,draft.composition)
    if not 0 <= ms < info["duration"]:
        raise HTTPException(422)
    if not _preview_slots.acquire(blocking=False):
        raise HTTPException(429, "Pratinjau masih diproses.")
    try:
        with validate():
            ass = compile_ass(draft,info)
            if draft.framing and not draft.composition:
                image = program.still(clip,draft.cuts,info,ass,ms)
            else:
                path = (program.program_path(clip,draft.cuts,draft.framing,draft.composition)
                        if draft.cuts or draft.composition else master(clip))
                if not path.is_file():
                    raise HTTPException(409, "Pratinjau belum diperbarui.")
                image = render.preview(path,ass,ms)
            if not image:
                raise HTTPException(422, "Frame tidak tersedia.")
            return Response(image, media_type="image/png")
    finally:
        _preview_slots.release()


@clips.put("/draft")
def save(request: Save, clip=Depends(scope)):
    with validate():
        return store.save(clip, request.version, request.draft)


@clips.post("/exports", status_code=202)
async def export(request: Export, clip=Depends(scope)):
    if worker.is_job_active(clip["job"]):
        raise HTTPException(409, "Tunggu sampai generasi selesai.")
    with validate():
        path = master(clip)
        if not request.retry:
            draft = Draft.model_validate(clip["draft"])
            timeline.program_info(clip,draft.cuts,draft.framing,draft.composition)
        render.require_space(path.parent, path.stat().st_size * 2)
        eid, fresh = store.queue(clip["id"], request.version, request.key, request.retry)
        if fresh:
            tasks.start_export(clip, eid)
        return {"id": eid}


@clips.get("/tasks/{eid}")
def progress(eid: str, clip=Depends(scope)):
    item = store.task(clip["id"], eid)
    return {k: item[k] for k in ("id", "status", "error", "progress", "version")}


@clips.post("/tasks/{eid}/cancel")
async def cancel(eid: str, clip=Depends(scope)):
    if store.task(clip["id"], eid)["status"] in store.ACTIVE:
        tasks.cancel(eid)
    return progress(eid, clip)


@clips.get("/versions")
def versions(clip=Depends(scope)):
    return store.history(clip["id"])


@clips.get("/versions/{eid}/thumbnail")
def thumbnail(eid: str, clip=Depends(scope)):
    if not re.fullmatch("[a-f0-9]{32}",eid) or store.task(clip["id"],eid)["status"] != "succeeded":
        raise HTTPException(404)
    path = store.clip_dir(clip["id"])/"versions"/eid/"thumbnail.jpg"
    if not path.is_file() or path.is_symlink():
        raise HTTPException(404)
    return FileResponse(path, media_type="image/jpeg")


@clips.post("/versions/{eid}/restore")
def restore(eid: str, request: Version, clip=Depends(scope)):
    with validate():
        return store.restore(clip, eid, request.version)


@clips.get("/source")
def source(proxy: bool = False, clip=Depends(scope)):
    with validate():
        path, meta = program.require_source(clip)
        if proxy:
            path = program.proxy_path(clip)
            if not path.is_file():
                raise HTTPException(404)
        return FileResponse(path, media_type="video/mp4" if proxy or "mov" in meta["container"] else "video/webm")


@clips.post("/source-proxy")
async def source_proxy(request: Request, clip=Depends(scope)):
    with validate():
        return await tasks.interactive(request,clip,program.source_proxy)


@clips.post("/relink")
async def relink(data: Upload, request: Request, clip=Depends(scope)):
    with validate():
        upload = Path(resolve_upload_path(store.upload_name(data.upload_id)))
        return await tasks.interactive(request,clip,program.relink,upload)


@clips.get("/peaks")
async def peaks(request: Request, start: int = Query(ge=0), stop: int = Query(le=86400000),
                pixels: int = Query(800,ge=40,le=4096), clip=Depends(scope)):
    if start >= stop:
        raise HTTPException(422)
    with validate():
        return await tasks.interactive(request,clip,program.peak_window,start,stop,pixels)


@clips.get("/transcript")
def transcript(q: str = Query("",max_length=160), offset: int = Query(0,ge=0),
               at: int | None = Query(None,ge=0), limit: int = Query(100,ge=1,le=250),
               clip=Depends(scope)):
    with closing(timeline.index(clip)) as db:
        count = db.execute("SELECT count(*) FROM words WHERE instr(normalized,?)>0",(q.casefold(),)).fetchone()[0]
        if at is not None:
            row = db.execute("SELECT count(*) FROM words WHERE start<=? AND instr(normalized,?)>0",
                             (at,q.casefold())).fetchone()[0]
            offset = max(0,row-limit//3)
        return dict(total=count,offset=offset,words=timeline.words(db,0,86400000,q,offset,limit))


@clips.post("/recut")
def recut(data: Recut, clip=Depends(scope)):
    with validate():
        return timeline.retime(clip,data.draft,data.cuts,data.copies)


@clips.post("/detect")
async def detect(data: Detect, request: Request, clip=Depends(scope)):
    with validate():
        return await tasks.interactive(request,clip,detection.detect,data.cut,data.gaming)


@clips.get("/assets")
def assets(clip=Depends(scope)):
    return library.catalog(clip["id"])


@clips.post("/assets")
def upload_asset(file: UploadFile, kind: Literal["video","audio"], clip=Depends(scope)):
    with validate():
        return library.save(clip["id"],file.file,file.filename,kind)


@clips.post("/music")
def music(data: Music,clip=Depends(scope)):
    with validate():
        return library.select(clip["id"],data.mood,data.track)


@clips.post("/composition")
def revise(data: Revise,clip=Depends(scope)):
    with validate():
        return arrange.revise(clip,data.draft,data.composition,data.link)


@clips.post("/program")
async def prepare_program(data: Program, request: Request, clip=Depends(scope)):
    with validate():
        master(clip)
        if not data.cuts and not data.framing and not data.composition:
            raise ValueError("Pilih bagian atau bingkai.")
        return await tasks.interactive(request,clip,program.proxy,data.cuts,data.framing,data.composition)


@clips.get("/program/{key}")
def view_program(key: str, clip=Depends(scope)):
    path = store.clip_dir(clip["id"]) / "program" / (key+".mp4")
    if not re.fullmatch("[a-f0-9]{64}",key) or not path.is_file() or path.is_symlink():
        raise HTTPException(404)
    return FileResponse(path,media_type="video/mp4",headers={"Cache-Control":"private, max-age=86400"})


router.include_router(clips)
