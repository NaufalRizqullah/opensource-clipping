"""Background imports and exports share the web renderer's single execution slot."""
import asyncio
import json
import logging
import os
import shutil
import threading
from contextlib import contextmanager
from pathlib import Path

from .. import store as jobs, worker
from ..config_adapter import resolve_upload_path
from ..models import ClipDetail, JobStatus
from ..routes.files import _output_path
from . import media, render, store, timeline
from .captions import Draft, Style, compile_ass, fonts, parse_srt

log = logging.getLogger(__name__)
_exports = {}


@contextmanager
def workspace():
    folder = store.root() / "work" / store.uid()
    folder.mkdir()
    try:
        yield folder
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def detail(job_id, clip_id, title, info, filename):
    return ClipDetail(rank=1, filename=filename, title=title, duration=info["duration"]/1000,
                      download_url=f"/api/outputs/{job_id}/{filename}",
                      metadata={"editor_id": clip_id, "manual": True})


def _import(job_id, name, request, final_mix=False):
    def progress(value):
        if jobs.is_cancel_requested(job_id):
            raise render.Cancelled
        if value // 5 != progress.last:
            progress.last = value // 5
            jobs.update_progress(job_id, "render", 6, 7, "Menyiapkan video lokal", value)

    progress.last = -1
    try:
        jobs.set_status(job_id, JobStatus.RENDERING)
        progress(1)
        source = Path(resolve_upload_path(name))
        media = render.probe(source)
        start, stop = request.start, request.end or media["duration"]
        if not 0 <= start < stop <= media["duration"] + 40:
            raise ValueError("Rentang di luar durasi video.")
        stop = min(stop, media["duration"])
        if stop <= start:
            raise ValueError("Rentang kosong.")
        available = fonts()
        preset = "HORMOZI" if "HORMOZI" in available else next(iter(available))
        transcript = parse_srt(request.srt, 0, media["duration"])
        words = [w.model_copy(update=dict(start=max(w.start-start,0), end=min(w.end,stop)-start))
                 for w in transcript if w.end > start and w.start < stop]
        draft = Draft(style=Style(preset=preset), words=words)
        draft.validate_time(stop-start)
        with workspace() as work:
            render.require_space(work, source.stat().st_size*2)
            clip_id = store.uid()
            folder = store.clip_dir(clip_id)
            master = work / "master.mp4"
            info = render.make_master(source, master, start, stop, lambda p: progress(int(p*.65)))
            info.update(source_hash=render.fingerprint(source), source_media=media, final_mix=final_mix, parts=[
                dict(id="main", kind="main", start=start, end=stop, offset=0)])
            for word in draft.words:
                word.end = min(word.end, info["duration"])
            draft.words = [w for w in draft.words if w.start < w.end]
            ass = compile_ass(draft, info)
            original = work / "original.mp4"
            (work / "captions.ass").write_text(ass, encoding="utf-8")
            render.render(master, original, ass, info, lambda p: progress(65 + p//3))
            progress(99)
            folder.mkdir()
            os.replace(master, folder / master.name)
            os.replace(original, folder / original.name)
            os.replace(work / "captions.ass", folder / "captions.ass")
            out = _output_path(job_id)
            out.mkdir(exist_ok=True, parents=True)
            target = _output_path(job_id, "clip.mp4")
            staged = target.with_suffix(".part")
            shutil.copyfile(folder / original.name, staged)
            os.replace(staged, target)
            generation = store.uid()
            source_dir = store.root() / "sources" / generation
            source_dir.mkdir()
            (source_dir / "words.json").write_text(json.dumps(dict(
                origin="srt" if transcript else "manual", words=[w.model_dump() for w in transcript]
            ), ensure_ascii=False), encoding="utf-8")
            store.publish(clip_id, job_id, generation, 1, info, draft)
            clip = detail(job_id, clip_id, name[13:], info, target.name)
            jobs.finish_job(job_id, clips=[clip])
    except render.Cancelled:
        jobs.finish_job(job_id, clips=[])
    except Exception as exc:
        jobs.finish_job(job_id, error=message(exc))


def message(exc):
    if isinstance(exc, OSError) and exc.errno == 28:
        return "Ruang penyimpanan tidak cukup."
    if type(exc) is ValueError:
        return str(exc)
    log.warning("Editor operation failed (%s)", type(exc).__name__)
    return "Tidak dapat memproses media. Periksa format, waktu dan ketersediaan berkas."


def start_import(name, request, final_mix=False):
    job_id = jobs.create_job(upload_filename=name, source="local", config={"manual": True})
    worker.schedule(job_id, _import, job_id, name, request, final_mix)
    return job_id


def _export(clip, eid, cancelled):
    folder = store.clip_dir(clip["id"])
    last = -1

    def progress(value):
        nonlocal last
        if cancelled.is_set():
            raise render.Cancelled
        if value != last:
            last = value
            store.update_task(eid, "running" if value < 98 else "verifying", value)

    try:
        progress(0)
        item = store.task(clip["id"], eid)
        draft = Draft.model_validate_json(item["snapshot"])
        info = timeline.program_info(clip,draft.cuts,draft.framing,draft.composition)
        ass = compile_ass(draft,info)
        with workspace() as work:
            result = work / "result.mp4"
            master = folder / "master.mp4"
            if draft.cuts or draft.framing or draft.composition:
                key = media.program_key(draft.cuts,draft.framing,draft.composition)
                master = folder / ("clean-" + key + ".mp4")
                if not master.exists():
                    media.compose(clip,draft.cuts,work/"clean.mp4",False,lambda p:progress(p*6//10),
                                  draft.framing,draft.composition)
                    progress(60)
                    os.replace(work/"clean.mp4", master)
                    for old in folder.glob("clean-*.mp4"):
                        if old != master:
                            old.unlink(missing_ok=True)
            render.render(master,result,ass,info,lambda p:progress(60+p*4//10 if draft.cuts or draft.framing or draft.composition else p))
            render.execute(["-i",str(result),"-frames:v","1","-vf",
                            "scale=240:240:force_original_aspect_ratio=decrease:force_divisible_by=2",
                            "-threads","1",str(work/"thumbnail.jpg")],work,1000,lambda _:progress(99))
            progress(99)
            versions = folder / "versions" / eid
            versions.mkdir(parents=True)
            os.replace(work/"thumbnail.jpg", versions/"thumbnail.jpg")
            (versions / "captions.ass").write_text(ass, encoding="utf-8")
            (versions / "recipe.json").write_text(item["snapshot"], encoding="utf-8")
            os.replace(result, folder / (eid + ".mp4"))
            store.update_task(eid, "succeeded", 100)
    except render.Cancelled:
        store.update_task(eid, "cancelled")
    except Exception as exc:
        store.update_task(eid, "failed", error=message(exc))


async def interactive(request, clip, operation, *args):
    """Serialize expensive analysis/proxies with exports, and stop stale browser requests."""
    cancelled = threading.Event()

    def report(_):
        if cancelled.is_set():
            raise render.Cancelled

    def run():
        with workspace() as work:
            return operation(clip, work, report, *args)

    async with worker._semaphore:
        if await request.is_disconnected():
            return {}
        future = asyncio.get_running_loop().run_in_executor(worker._executor,run)
        try:
            while not future.done():
                await asyncio.wait([future], timeout=.15)
                if await request.is_disconnected():
                    cancelled.set()
            return future.result()
        except render.Cancelled:
            return {}
        finally:
            cancelled.set()


def start_export(clip, eid):
    cancelled = threading.Event()
    running = threading.Event()

    async def run():
        try:
            async with worker._semaphore:
                running.set()
                await asyncio.get_running_loop().run_in_executor(worker._executor, _export, clip, eid, cancelled)
        except Exception as exc:
            store.update_task(eid, "failed", error=message(exc))
        finally:
            _exports.pop(eid, None)

    _exports[eid] = (cancelled, running, asyncio.create_task(run()))


def cancel(eid):
    if eid in _exports:
        event, running, task = _exports[eid]
        event.set()
        if not running.is_set():
            task.cancel()
            _exports.pop(eid, None)
            store.update_task(eid, "cancelled")


async def stop():
    for eid in list(_exports):
        cancel(eid)
    await asyncio.gather(*(task for _, _, task in list(_exports.values())), return_exceptions=True)
