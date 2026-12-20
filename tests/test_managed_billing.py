"""Sandbox ledger and cost scenarios. No real providers, wallets, or webhooks."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import sqlite3
from threading import Barrier
from unittest.mock import Mock

from fastapi.testclient import TestClient
import httpx
import pytest

import clipping
from clipping import ClipError
from web.api.managed import media
from web.api.managed.app import create_app
from web.api.managed.store import Limits


TOKENS = {"alice": "a" * 40, "market": "m" * 40}
JOBS = "/api/v1/jobs"
URL = "https://media.example.test/test.mp4"
RATES = {"worker_second": 2, "gpu_second": 4, "input_1k": 20, "output_1k": 100,
         "storage_gib_day": 1000, "transfer_gib": 10000}


def config(amount=4):
    return {
        "accounts": {"alice": {"channel": "saas", "max_seconds": 180},
                     "market": {"channel": "marketplace", "max_seconds": 30}},
        "grants": [{"owner": "alice", "event_id": "initial", "credits": amount}],
        "rates": dict(RATES),
    }


def make(tmp_path, sandbox):
    return create_app(root=tmp_path, tokens=TOKENS, sandbox=sandbox, urls={"alice": [URL], "market": [URL]},
                      limits=Limits(per_owner=8), start_worker=False)


def headers(owner="alice", key="request"):
    return {"Authorization": "Bearer " + TOKENS[owner], "Idempotency-Key": key}


def submit(client, data, owner="alice", key="request"):
    return client.post(JOBS, json=data, headers=headers(owner, key))


def upload(client, owner="alice"):
    response = client.post("/api/v1/uploads", headers={**headers(owner), "Content-Type": "video/mp4"},
                           content=b"source")
    assert response.status_code == 201
    return response.json()


def quota(client, owner="alice"):
    return client.get(JOBS, headers=headers(owner)).json()["quota"]


def balance(client):
    credits = quota(client)["credits"]
    return credits["available"], credits["reserved"], credits["spent"]


def report(client, job, owner="alice"):
    response = client.get(job + "/usage", headers=headers(owner))
    assert response.status_code == 200, response.text
    return response.json()


@pytest.fixture
def measured(pipeline, monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "dummy")
    monkeypatch.setattr(media, "probe", lambda path, max_seconds=None: 60001)
    return pipeline


def test_competing_requests_cannot_spend_last_credits_twice(tmp_path, measured):
    app = make(tmp_path, config(2))
    with TestClient(app) as client:
        payload = upload(client)
        start = Barrier(2)

        def race(key):
            start.wait(timeout=10)
            return submit(client, payload, key=key)

        with ThreadPoolExecutor(max_workers=2) as pool:
            responses = list(pool.map(race, ("one", "two")))
        assert sorted(r.status_code for r in responses) == [202, 402]
        accepted, = [r for r in responses if r.status_code == 202]
        declined, = [r for r in responses if r.status_code == 402]
        assert declined.json()["detail"] == "INSUFFICIENT_CREDITS"
        job = accepted.json()["status_url"]
        assert submit(client, payload, key=accepted.request.headers["Idempotency-Key"]).json() == accepted.json()
        assert balance(client) == (0, 2, 0) and quota(client)["used"] == 1
        assert len(client.get(JOBS, headers=headers()).json()["jobs"]) == 1
        app.state.worker.step()
        assert balance(client) == (0, 0, 2)
        assert [e["kind"] for e in report(client, job)["events"]] == ["reserve", "settle"]
        assert measured.calls.render == [1]


def test_replayed_grants_conflicts_and_reconciliation(tmp_path, measured):
    settings = config()
    settings["grants"] *= 2
    for _ in range(2):
        with TestClient(make(tmp_path, settings)) as client:
            assert balance(client) == (4, 0, 0)
    extra = {"event_id": "later", "owner": "alice", "credits": 2}
    with pytest.raises(ValueError, match="Conflicting"):
        make(tmp_path, {**settings, "grants": [extra, dict(extra, event_id="initial")]})
    with TestClient(make(tmp_path, settings)) as client:
        assert balance(client) == (4, 0, 0)  # conflicting batch rolls back
    settings["grants"].append(extra)
    app = make(tmp_path, settings)
    with TestClient(app) as client:
        assert balance(client) == (6, 0, 0)
        with app.state.store.connect() as db:
            assert db.execute("SELECT count(*) FROM credit_events").fetchone()[0] == 2
            for sql in ("DELETE FROM credit_events", "UPDATE credit_events SET credits=10"):
                with pytest.raises(sqlite3.IntegrityError, match="append-only"):
                    db.execute(sql)
    with pytest.raises(ValueError):
        make(tmp_path, None)  # cannot silently disable accounting
    changed = deepcopy(settings)
    changed["accounts"]["market"]["channel"] = "saas"
    with pytest.raises(ValueError, match="distinct identity"):
        make(tmp_path, changed)


@pytest.mark.parametrize("bad", [
    {"grants": [{"event_id": "x", "owner": "market", "credits": 1}]},
    {"grants": [{"event_id": "x", "owner": "alice", "credits": -1}]},
    {"grants": [{"event_id": "x", "owner": "alice", "credits": True}]},
    {"rates": {"worker_second": -1}}, {"rates": {"unknown": 2}},
    {"accounts": {}}, {"price": 100},
])
def test_invalid_operator_policy_is_rejected(tmp_path, bad):
    with pytest.raises(ValueError):
        make(tmp_path, {**config(), **bad})


def test_included_marketplace_is_independent_and_cannot_login_to_studio(tmp_path, measured, monkeypatch):
    app = make(tmp_path, config(1))
    with TestClient(app) as client:
        assert client.post("/api/v1/session", headers=headers("market")).status_code == 403
        assert client.post("/api/v1/session", headers=headers()).json()["quota"]["credits"]["available"] == 1
        assert submit(client, {"url": URL, "channel": "marketplace"}).status_code == 422
        assert submit(client, {"url": URL, "credits": 100}).status_code == 422
        assert client.post("/api/v1/credits", headers=headers()).status_code == 404
        assert submit(client, {"url": URL}).status_code == 402
        app.state.worker.transport = httpx.MockTransport(lambda req: httpx.Response(200, content=b"mock"))
        failed = submit(client, {"url": URL}, "market").json()["status_url"]
        app.state.worker.step()
        assert client.get(failed, headers=headers("market")).json()["error"] == "DURATION_LIMIT"
        assert not measured.calls.analyze
        monkeypatch.setattr(media, "probe", lambda *a: 20000)
        job = submit(client, upload(client, "market"), "market", "other").json()["status_url"]
        app.state.worker.step()
        assert client.get(job + "/usage", headers=headers()).status_code == 404
        data = report(client, job, "market")
        assert data["channel"] == "marketplace" and not data["events"]
        assert quota(client, "market")["credits"]["mode"] == "included"
        assert balance(client) == (1, 0, 0)


@pytest.mark.parametrize("outcome", ["cancel-queued", "cancel-running", "failed", "partial", "completed"])
def test_policy_and_repeated_settlement(tmp_path, measured, outcome, monkeypatch):
    app = make(tmp_path, config())
    with TestClient(app) as client:
        worker = app.state.worker
        worker.transport = httpx.MockTransport(lambda req: httpx.Response(200, content=b"source"))
        job = submit(client, {"url": URL, "max_clips": 2}).json()["status_url"]
        assert balance(client) == (1, 3, 0)
        if outcome == "cancel-queued":
            client.post(job + "/cancel", headers=headers())
            assert not worker.step()
        else:
            if outcome == "cancel-running":
                measured.state.on_render = lambda: client.post(job + "/cancel", headers=headers())
            if outcome == "failed":
                monkeypatch.setattr(worker.engine, "run", Mock(side_effect=ClipError(
                    "PROVIDER_FAILED", "analyze", "sensitive")))
            if outcome == "partial":
                measured.state.clips = [{"rank": 1}, {"rank": 2}]
                render = clipping.studio.proses_klip
                monkeypatch.setattr(clipping.studio, "proses_klip",
                                    lambda rank, *a, **k: render(rank, *a, **k) if rank == 1 else None)
            assert worker.step()
        status = client.get(job, headers=headers()).json()["status"]
        assert status == ("cancelled" if outcome.startswith("cancel") else outcome)
        charged = outcome in ("completed", "partial")
        expected = (2, 0, 2) if charged else (4, 0, 0)
        client.post(job + "/cancel", headers=headers())
        job_id = job.split("/")[-1]
        app.state.store.finish(job_id, "completed", [])
        assert balance(client) == expected
        events = report(client, job)["events"]
        assert [(e["kind"], e["credits"]) for e in events] == (
            [("reserve", 3), ("settle", 2), ("release", 1)] if charged else
            [("reserve", 3), ("release", 3)])
        assert client.delete(job, headers=headers()).status_code == 204
        assert client.get(job + "/usage", headers=headers()).status_code == 404
        assert submit(client, {"url": URL, "max_clips": 2}).status_code == 410
        assert balance(client) == expected and quota(client)["used"] == 1


def test_retry_and_crash_preserve_one_reservation(tmp_path, measured, monkeypatch):
    app = make(tmp_path, config())
    now = [1000]
    app.state.store.clock = lambda: now[0]
    with TestClient(app) as client:
        job = submit(client, {"url": URL}).json()["status_url"]
        app.state.worker.transport = httpx.MockTransport(Mock(side_effect=[
            httpx.Response(503), httpx.Response(200, content=b"mock")]))
        app.state.worker.step()
        assert balance(client) == (1, 3, 0)
        now[0] += 2
        with monkeypatch.context() as patch:
            patch.setattr(app.state.store, "finish", Mock(side_effect=SystemExit))
            with pytest.raises(SystemExit):
                app.state.worker.step()
    restarted = make(tmp_path, config())
    with TestClient(restarted) as client:
        assert restarted.state.worker.step() and not restarted.state.worker.step()
        assert submit(client, {"url": URL}).json()["status_url"] == job
        data = report(client, job)
        assert data["usage"]["worker_ms"] is None
        assert "gpu_ms" not in data["usage"]
        assert data["sandbox_cost"]["per_job"] is None
        assert balance(client) == (2, 0, 2)
        assert len(measured.calls.analyze) == len(measured.calls.render) == 1


def test_usage_counts_only_numeric_metadata_and_served_bytes(tmp_path, measured, monkeypatch):
    app = make(tmp_path, config())
    now = [12345]
    app.state.store.clock = lambda: now[0]
    run = app.state.worker.engine.run

    def simulate(*args, **kwargs):
        result = run(*args, **kwargs)
        path = kwargs["context"].outputs_dir / "ai_run_meta.json"
        path.write_text(json.dumps({"private": "unrelated", "usage": [
            {"prompt_tokens": 100, "completion_tokens": 25},
            {"prompt_tokens": 75, "completion_tokens": 5}]}))
        result.metrics["gpu_seconds"] = 1.25
        return result

    monkeypatch.setattr(app.state.worker.engine, "run", simulate)
    with TestClient(app) as client:
        job = submit(client, upload(client)).json()["status_url"]
        app.state.worker.step()
        path = client.get(job, headers=headers()).json()["clips"][0]["artifacts"]["video"]
        assert client.get(path, headers=headers("market")).status_code == 404
        assert client.get(path + "?preview=true", headers={**headers(), "Range": "bytes=0-1"}).content == b"cl"
        assert client.get(path, headers=headers()).content == b"clip"
        now[0] += 3600
        info = report(client, job)
        metrics = info["usage"]
        assert metrics["source_ms"] == 60001 and metrics["source_bytes"] == 6
        assert metrics["transfer_bytes"] == 6
        assert metrics["gpu_ms"] == 1250
        assert metrics["input_tokens"] == 175 and metrics["output_tokens"] == 30
        assert metrics["storage_byte_seconds"] == metrics["output_bytes"] * 3600
        cost = info["sandbox_cost"]
        assert cost["components"]["gpu"] == 5
        assert cost["components"]["input"] == 3.5 and cost["components"]["output"] == 3
        assert cost["per_job"] == pytest.approx(sum(cost["components"].values()))
        assert cost["per_source_minute"] == pytest.approx(cost["per_job"] * 60000 / 60001)
        assert "unrelated" not in json.dumps(info)
        assert balance(client) == (2, 0, 2)


def test_default_mode_does_not_enable_any_billing(tmp_path, measured):
    app = make(tmp_path, None)
    with TestClient(app) as client:
        job = submit(client, upload(client)).json()["status_url"]
        assert "credits" not in quota(client)
        assert client.get(job + "/usage", headers=headers()).status_code == 404
        assert app.state.worker.step()
        assert client.get(job, headers=headers()).json()["status"] == "completed"


def test_exact_minute_snapshot_and_retry_after_temporary_failure(tmp_path, measured, monkeypatch):
    monkeypatch.setattr(media, "probe", lambda *args: 60000)
    initial = make(tmp_path, config())
    with TestClient(initial) as client:
        job = submit(client, upload(client)).json()["status_url"]
        assert balance(client) == (3, 1, 0)
        monkeypatch.setattr(initial.state.worker.engine, "run", Mock(
            side_effect=ClipError("ENGINE_BUSY", "configure", "busy", retryable=True)))
        initial.state.worker.step()
        assert balance(client) == (3, 1, 0)
        assert client.get(job, headers=headers()).json()["status"] == "queued"
    changed = config()
    changed["rates"]["worker_second"] = 100
    changed["accounts"]["alice"]["max_seconds"] = 30
    app = make(tmp_path, changed)
    with TestClient(app) as client:
        clock = app.state.store.clock
        app.state.store.clock = lambda: clock() + 5
        assert app.state.worker.step()
        assert balance(client) == (3, 0, 1)
        data = report(client, job)
        assert data["sandbox_cost"]["rates"] == RATES
        assert data["usage"]["worker_ms"] is not None
        assert len(data["events"]) == 2
        rejected = client.post("/api/v1/uploads", headers={**headers(), "Content-Type": "video/mp4"},
                               content=b"source")
        assert rejected.status_code == 413
        assert len(measured.calls.analyze) == 1


def test_usage_with_unknown_rates_or_missing_provider_metadata(tmp_path, measured):
    sandbox = config()
    sandbox.pop("rates")
    app = make(tmp_path, sandbox)
    with TestClient(app) as client:
        job = submit(client, upload(client)).json()["status_url"]
        assert app.state.worker.step()
        details = report(client, job)
        assert details["sandbox_cost"]["per_job"] is None
        assert details["sandbox_cost"]["per_source_minute"] is None
        assert "gpu_ms" not in details["usage"]
        assert details["usage"]["input_tokens"] is None
        assert details["usage"]["output_tokens"] is None
