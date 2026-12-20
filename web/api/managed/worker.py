"""One polling worker. No Python queue, publisher or account state in the core."""

from __future__ import annotations

from contextlib import contextmanager
import json
import logging
import threading
import time

from clipping import ClipError, ClipRequest, ClippingEngine, ExecutionContext, __version__

from . import media, usage
from .store import JobError
from .telemetry import CORE_ERRORS, Measurement


logger = logging.getLogger(__name__)


class Worker:
    def __init__(self, store, sources, *, provider="gemini", engine=None, transport=None):
        self.store = store
        self.sources = sources
        self.provider = provider
        self.engine = engine or ClippingEngine()
        self.transport = transport
        self.stop = threading.Event()

    @contextmanager
    def start(self):
        with self.store.worker_lock():
            self.store.check_version()
            self.store.clean(startup=True)
            self.stop.clear()
            thread = threading.Thread(target=self._loop, name="managed-clipping")
            thread.start()
            try:
                yield
            finally:
                self.stop.set()
                thread.join()

    def _loop(self):
        sweep = time.monotonic() + 30
        while not self.stop.is_set():
            try:
                if time.monotonic() >= sweep:
                    self.store.clean()
                    sweep = time.monotonic() + 30
                if self.step():
                    continue
            except Exception:
                # Database or filesystem interruption. Reconcile the running
                # row before claiming another job. Do not log provider payloads.
                logger.error("Managed worker interrupted, retrying reconciliation")
                self.stop.wait(2)
            self.stop.wait(0.5)

    def step(self):
        job = self.store.running()
        recovering = job is not None
        job = job or self.store.claim()
        if not job:
            return False
        job_id = job["id"]
        work = self.store.jobs / job_id / f"attempt-{job['attempt']}"
        outputs = work / job_id / "outputs"
        payload = json.loads(job["request"])
        limit = payload["max_clips"]
        measurement = None if recovering else Measurement()
        metrics = {}
        try:
            if recovering:
                receipt = self._recover(job, work, outputs, limit)
            else:
                with measurement:
                    if job["core_version"] != __version__:
                        receipt = dict(status="failed", clips=[], error="CORE_VERSION_MISMATCH")
                    else:
                        work.mkdir(parents=True)
                        receipt = self._run(job, payload, work, outputs, metrics, measurement)
        except OSError:
            # Do not leave an unwritable destination blocking the entire queue.
            receipt = dict(status="failed", clips=[], error="STORAGE_FAILED")
        if self.store.billing:
            # Restart downtime is not measured compute time.
            elapsed = None if recovering else measurement.elapsed
            receipt["usage"] = usage.attempt(outputs, elapsed, metrics.get("gpu_seconds"))
            files = work.parent / "files"
            receipt["output_bytes"] = sum(p.stat().st_size for p in files.glob("*") if p.is_file())
        self.store.finish(job_id, measurement=measurement, **receipt)
        self.store.discard_work(job_id)
        return True

    def _recover(self, job, work, outputs, limit):
        # Crash after promotion but before the final transaction.
        index = work.parent / "files" / "index.json"
        if index.is_file():
            return media.read_receipt(index, limit)

        # Crash before promotion. The shared runner atomically saves its
        # manifest after each render. Never re-enter paid analysis here.
        manifest = outputs / "render_manifest.json"
        if manifest.is_file():
            try:
                rows = json.loads(manifest.read_text(encoding="utf-8"))
                if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
                    raise ValueError
            except ValueError:
                return dict(status="failed", clips=[], error="INVALID_MANIFEST")
            candidates = [
                (row.get("rank"), {kind: row.get(kind + "_path") for kind in media.SUFFIXES})
                for row in rows if row.get("status") == "success" and row.get("video_exists") is True
            ]
            complete = job["stage"] == "finalize" and len(rows) == len(candidates)
            return media.publish(work, outputs, candidates, limit=limit,
                                 status="completed" if complete else "partial",
                                 error=None if complete else "WORKER_INTERRUPTED")
        return dict(status="failed", clips=[], error="WORKER_INTERRUPTED", transient=True)

    def _run(self, job, payload, work, outputs, metrics, measurement):
        job_id = job["id"]
        options = dict(payload)
        upload = options.pop("upload_id", None)
        reference = options.pop("url_id", None)

        def cancelled():
            return self.store.cancelled(job_id)

        def progress(event):
            # Do not store arbitrary provider messages or local paths.
            measurement.advance(event.stage)
            self.store.progress(job_id, measurement.stage, event.percent)

        error = None
        try:
            if upload:
                source = self.store.uploads / f"{upload}.mp4"
            else:
                url = self.sources.get((job["owner"], reference))
                if not url:
                    raise JobError(403, "SOURCE_REVOKED")
                source = work / "input.mp4"
                media.fetch(url, source, self.store.limits, cancelled, self.transport)
            duration_ms = media.check_source(source, self.store.limits)
            measurement.source_ms = duration_ms
            if self.store.billing:
                with self.store.connect(write=True) as db:
                    self.store.billing.source(db, job_id, duration_ms, source.stat().st_size)
            request = ClipRequest(source=str(source), source_platform="local", **options)
            context = ExecutionContext(job_id=job_id, work_dir=work, ai_provider=self.provider)
            result = self.engine.run(request, context=context, on_progress=progress,
                                     is_cancelled=cancelled)
        except JobError as exc:
            return dict(status="failed", clips=[], error=exc.code, transient=exc.code == "SOURCE_BUSY")
        except ClipError as exc:
            error = exc.code if exc.code in CORE_ERRORS else "PROCESSING_FAILED"
            if not exc.partial_result or not exc.partial_result.clips:
                return dict(status="failed", clips=[], error=error, transient=exc.retryable)
            result = exc.partial_result
        except OSError:
            raise
        except Exception:
            return dict(status="failed", clips=[], error="PROCESSING_FAILED")

        if self.store.billing:
            metrics["gpu_seconds"] = result.metrics.get("gpu_seconds")
        measurement.advance("publish")
        candidates = [(clip.rank, clip.artifacts) for clip in result.clips]
        return media.publish(work, outputs, candidates, limit=payload["max_clips"],
                             status=result.status, error=error)
