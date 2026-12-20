"""Browser sessions for a single managed worker. Bearer access remains independent."""

from __future__ import annotations

from dataclasses import dataclass
import hmac
import secrets
from threading import Lock
import time

from fastapi import Depends, Request, Response
from fastapi.security import HTTPBearer

from .store import JobError


COOKIE = "osc_studio"
LIFETIME = 8 * 3600


@dataclass(frozen=True)
class Session:
    owner: str
    nonce: str
    expires: float


def install_sessions(app, tokens, store):
    sessions: dict[str, Session] = {}
    lock = Lock()
    bearer = HTTPBearer(auto_error=False)

    def identify(credentials):
        if credentials and credentials.credentials.isascii():
            for account, token in tokens.items():
                if hmac.compare_digest(credentials.credentials, token):
                    return account
        raise JobError(401, "UNAUTHORIZED")

    def current(request):
        key = request.cookies.get(COOKIE)
        with lock:
            session = sessions.get(key)
            if not session or session.expires <= time.monotonic():
                sessions.pop(key, None)
                raise JobError(401, "SESSION_EXPIRED")
        # A different tab may have signed in with a different identity. Require
        # the session nonce on writes, including logout. Media GETs use cookies.
        nonce = request.headers.get("X-Studio-Session")
        if (request.method != "GET" or nonce is not None) and nonce != session.nonce:
            raise JobError(403, "SESSION_CHANGED")
        return session

    def owner(request: Request, credentials=Depends(bearer)):
        if "authorization" in request.headers:
            return identify(credentials)
        return current(request).owner

    def details(session):
        return {"owner": session.owner, "nonce": session.nonce,
                "quota": store.quota(session.owner), "max_clips": store.limits.max_clips,
                "max_bytes": store.limits.max_bytes, "max_seconds": store.limits.max_seconds}

    @app.post("/api/v1/session")
    def login(request: Request, response: Response, credentials=Depends(bearer)):
        account = identify(credentials)
        if store.billing and store.billing.accounts[account]["channel"] != "saas":
            raise JobError(403, "STUDIO_NOT_INCLUDED")
        now = time.monotonic()
        session = Session(account, secrets.token_urlsafe(24), now + LIFETIME)
        key = secrets.token_urlsafe(32)
        with lock:
            sessions.pop(request.cookies.get(COOKIE), None)
            for old in [k for k, v in sessions.items() if v.expires <= now]:
                del sessions[old]
            existing = [k for k, v in sessions.items() if v.owner == account]
            if len(existing) >= 5:
                del sessions[existing[0]]
            sessions[key] = session
        response.set_cookie(COOKIE, key, max_age=LIFETIME, httponly=True, samesite="strict",
                            secure=request.url.scheme == "https", path="/api/v1")
        return details(session)

    @app.get("/api/v1/session")
    def session_info(request: Request):
        return details(current(request))

    @app.delete("/api/v1/session", status_code=204)
    def logout(request: Request, response: Response):
        current(request)
        with lock:
            sessions.pop(request.cookies.get(COOKIE), None)
        response.delete_cookie(COOKIE, path="/api/v1", httponly=True, samesite="strict",
                               secure=request.url.scheme == "https")

    return owner
