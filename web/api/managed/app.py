"""Run with uvicorn web.api.managed.app:create_app --factory --workers 1."""

from __future__ import annotations

from contextlib import asynccontextmanager, nullcontext
import json
import os
from pathlib import Path
import re
from threading import BoundedSemaphore
from typing import Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, model_validator
from starlette.concurrency import run_in_threadpool

from clipping.contracts import DEFAULT_TOP_RATIO, validate_layout

from . import media, usage
from .billing import Sandbox
from .sessions import install_sessions
from .store import JobError, Limits, Store, require_private
from .worker import Worker


class JobInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    upload_id: str | None = Field(None, pattern="^[0-9a-f]{32}$")
    url: str | None = Field(None, min_length=1, max_length=4096)
    max_clips: int = Field(1, ge=1)
    aspect_ratio: Literal["9:16", "16:9", "1:1", "3:4", "4:5"] = "9:16"
    layout: str = "standard"
    facecam_roi: str = "auto"
    top_ratio: float = DEFAULT_TOP_RATIO
    auto_facecam_height: bool = False
    game_crop: str = "1:1"
    subtitles: bool = True
    use_hook_glitch: bool = False
    use_auto_bgm: bool = False
    use_broll: bool = False
    use_karaoke_effect: bool = True

    @model_validator(mode="after")
    def one_source(self):
        if (self.upload_id is None) == (self.url is None):
            raise ValueError("Choose exactly one source")
        validate_layout(self.layout, self.aspect_ratio, self.facecam_roi, self.top_ratio, self.game_crop,
                        auto_facecam_height=self.auto_facecam_height)
        return self


def _view(job):
    options = json.loads(job["request"])
    clips = json.loads(job["clips"])
    for clip in clips:
        path = f"/api/v1/jobs/{job['id']}/clips/{clip['rank']}"
        clip["artifacts"] = {kind: f"{path}/{kind}" for kind in clip["artifacts"]}
    return {
        "id": job["id"], "status": job["status"], "core_version": job["core_version"],
        "progress": {"stage": job["stage"], "percent": job["percent"]},
        "attempt": job["attempt"], "cancel_requested": bool(job["cancel"]),
        "created_at": job["created_at"], "started_at": job["started_at"], "finished_at": job["finished_at"],
        "source_type": "upload" if job["upload"] else "url",
        "aspect_ratio": options["aspect_ratio"], "max_clips": options["max_clips"],
        "clips": clips, "error": job["error"], "expires_at": job["expires"],
    }


def create_app(*, root=None, tokens=None, urls=None, limits=None, start_worker=True, sandbox=None):
    """Operator-supplied identities and sources, independent of Studio settings."""
    if tokens is None:
        tokens = json.loads(os.environ.get("OSC_MANAGED_TOKENS", "{}"))
    if (not isinstance(tokens, dict) or not tokens
            or any(not isinstance(account, str) or not account or not isinstance(token, str)
                   or not re.fullmatch(r"[!-~]{32,256}", token) for account, token in tokens.items())
            or len(set(tokens.values())) != len(tokens)):
        raise ValueError("Configure unique OSC_MANAGED_TOKENS for named owners")
    tokens = dict(tokens)
    if urls is None:
        urls = json.loads(os.environ.get("OSC_MANAGED_URLS", "{}"))
    sources = media.approved_urls(urls)
    if limits is None:
        limits = Limits(**json.loads(os.environ.get("OSC_MANAGED_LIMITS", "{}")))
    if root is None:
        root = os.environ.get("OSC_MANAGED_ROOT")
    if not root or not Path(root).is_absolute():
        raise ValueError("OSC_MANAGED_ROOT must be an absolute private directory")
    storage = Path(root).resolve() / "managed-v1"
    project = Path(__file__).resolve().parents[3]
    require_private(storage)
    if sandbox is None and "OSC_MANAGED_SANDBOX" in os.environ:
        sandbox = json.loads(os.environ["OSC_MANAGED_SANDBOX"])
    billing = Sandbox(sandbox, tokens, limits) if sandbox is not None else None
    store = Store(storage, limits, billing=billing)
    worker = Worker(store, sources, provider=os.environ.get("OSC_MANAGED_PROVIDER", "gemini"))

    @asynccontextmanager
    async def lifespan(app):
        with worker.start() if start_worker else nullcontext():
            yield

    app = FastAPI(title="Managed clipping", version="1", lifespan=lifespan)
    app.state.store = store
    app.state.worker = worker
    upload_slots = BoundedSemaphore(limits.parallel_uploads)

    @app.exception_handler(JobError)
    async def job_error(request, exc):
        headers = {"WWW-Authenticate": "Bearer"} if exc.status == 401 else {}
        return JSONResponse({"detail": exc.code}, status_code=exc.status, headers=headers)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        return JSONResponse({"detail": "INVALID_REQUEST"}, status_code=422)

    @app.middleware("http")
    async def private_responses(request, call_next):
        response = await call_next(request)
        response.headers["Cache-Control"] = "private, no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        if request.url.path.startswith("/studio/"):
            response.headers["Content-Security-Policy"] = (
                "default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'; form-action 'self'"
            )
        return response

    owner = install_sessions(app, tokens, store)

    @app.get("/", include_in_schema=False)
    def home():
        return RedirectResponse("/studio/")

    @app.get("/studio/studio.css", include_in_schema=False)
    def studio_css():
        return FileResponse(project / "docs/studio/studio.css")

    @app.get("/studio/job-ui.js", include_in_schema=False)
    def studio_ui():
        return FileResponse(project / "docs/studio/job-ui.js", media_type="text/javascript")

    app.mount("/studio", StaticFiles(directory=project / "web/studio", html=True), name="studio")

    @app.post("/api/v1/uploads", status_code=201)
    async def upload(request: Request, account=Depends(owner)):
        if request.headers.get("content-type", "").split(";")[0].lower() != "video/mp4":
            raise JobError(415, "MP4_REQUIRED")
        upload_id = uuid4().hex
        temporary = store.uploads / (upload_id + ".part")
        if not upload_slots.acquire(blocking=False):
            raise JobError(429, "UPLOAD_BUSY")
        try:
            with temporary.open("xb") as out:
                async for chunk in request.stream():
                    if out.tell() + len(chunk) > limits.max_bytes:
                        raise JobError(413, "SIZE_LIMIT")
                    await run_in_threadpool(out.write, chunk)
            duration_ms = await run_in_threadpool(media.check_source, temporary, limits)
            if billing:
                if type(duration_ms) is not int or duration_ms <= 0:
                    raise JobError(422, "INVALID_VIDEO")
                if duration_ms > billing.accounts[account]["max_seconds"] * 1000:
                    raise JobError(413, "DURATION_LIMIT")
            await run_in_threadpool(store.register, account, upload_id, temporary, duration_ms)
        finally:
            upload_slots.release()
            temporary.unlink(missing_ok=True)
        return {"upload_id": upload_id}

    @app.post("/api/v1/jobs", status_code=202)
    def submit(data: JobInput, account=Depends(owner),
               idempotency_key: str = Header(pattern=r"^[A-Za-z0-9_.-]{1,128}$")):
        if data.max_clips > limits.max_clips:
            raise JobError(422, "CLIP_LIMIT")
        payload = data.model_dump(exclude_none=True)
        if data.url:
            if not data.url.isascii():
                raise JobError(403, "SOURCE_NOT_ALLOWED")
            reference = media.url_id(payload.pop("url"))
            if (account, reference) not in sources:
                raise JobError(403, "SOURCE_NOT_ALLOWED")
            payload["url_id"] = reference
        job_id = store.submit(account, idempotency_key, payload)
        return {"id": job_id, "status_url": f"/api/v1/jobs/{job_id}"}

    @app.get("/api/v1/jobs")
    def history(account=Depends(owner), limit: int = Query(20, ge=1, le=100),
                offset: int = Query(0, ge=0, le=2147483647)):
        jobs = store.history(account, limit + 1, offset)
        return {"jobs": [_view(job) for job in jobs[:limit]], "has_more": len(jobs) > limit,
                "quota": store.quota(account)}

    @app.get("/api/v1/jobs/{job_id}")
    def status(job_id: str, account=Depends(owner)):
        return _view(store.owned(account, job_id))

    @app.get("/api/v1/jobs/{job_id}/usage")
    def job_usage(job_id: str, account=Depends(owner)):
        store.owned(account, job_id)
        if billing:
            with store.connect() as db:
                result = usage.report(db, job_id, store.clock())
                if result is not None:
                    return result
        raise JobError(404, "USAGE_NOT_FOUND")

    @app.post("/api/v1/jobs/{job_id}/cancel")
    def cancel(job_id: str, account=Depends(owner)):
        return _view(store.owned(account, job_id, action="cancel"))

    @app.delete("/api/v1/jobs/{job_id}", status_code=204)
    def delete(job_id: str, account=Depends(owner)):
        store.owned(account, job_id, action="delete")
        store.clean()

    @app.get("/api/v1/jobs/{job_id}/clips/{rank}/{kind}")
    def download(job_id: str, rank: int, kind: str, preview: bool = False, account=Depends(owner)):
        job = store.owned(account, job_id)
        for clip in json.loads(job["clips"]):
            if clip["rank"] != rank:
                continue
            directory = store.jobs / job["id"] / "files"
            path = media.valid_file(directory, clip["artifacts"].get(kind), kind)
            if not path:
                break
            response = usage.MeteredFile if billing else FileResponse
            return response(
                path, filename=path.name,
                content_disposition_type="inline" if preview and kind == "video" else "attachment",
                media_type="video/mp4" if kind == "video" else "application/octet-stream",
                **({"store": store, "job_id": job_id} if billing else {}),
            )
        raise JobError(404, "ARTIFACT_NOT_FOUND")

    return app
