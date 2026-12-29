"""Opt-in, execution-scoped usage log for the CLI and notebook entry point."""

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sys
from time import monotonic
from uuid import uuid4

from .providers.pricing import field, identifier, load_pricing, response_usage
from .providers.quota import classify_error, inspect_error
from .usage_summary import global_usage, update_execution


_current = ContextVar("usage_report", default=None)
_active_call = ContextVar("usage_call", default=None)


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _seconds(value):
    try:
        n = float(value)
        return n if math.isfinite(n) and n >= 0 else None
    except (TypeError, ValueError, OverflowError):
        return None


def source_info(info):
    report = _current.get()
    if report and report.active:
        title = info.get("title")
        if isinstance(title, str) and not re.search(
            r"https?://|bearer\s|sk-|AIza|(?:key|token|secret|password)\s*[:=]", title, re.I
        ):
            report.active["title"] = " ".join(title.split())[:256]
        report.active["source_duration_seconds"] = _seconds(info.get("duration"))


def record_candidates(clips, *, cache_hit=False):
    report = _current.get()
    if report and report.active:
        report.active["analysis_cached"] |= cache_hit
        report.active["clips"] = [
            dict(rank=c.get("rank"), start_time=_seconds(c.get("start_time")),
                 end_time=_seconds(c.get("end_time")), exported=False, review_status="pending")
            for c in clips
        ]


def pipeline_stage(name):
    report = _current.get()
    if report and report.active:
        report.stage(name)


def record_result(result):
    report = _current.get()
    if not report or not report.active or result is None:
        return
    video = report.active
    video["status"] = "partially_completed" if result.status == "partial" else result.status
    exported = {c.rank for c in result.clips}
    for clip in video["clips"]:
        clip["exported"] = clip["rank"] in exported


class UsageReport:
    """One CLI invocation. History belongs only to the selected output directory."""

    def __init__(self, cfg, count):
        self.path = Path(cfg.outputs_dir) / "llm_usage.json"
        self.pricing = load_pricing()
        self.active = None
        self._stage = None
        self._warned = False
        execution_id = str(uuid4())
        provider = getattr(cfg, "ai_provider", "gemini")
        model = identifier(getattr(cfg, f"{provider}_model", None))
        self.execution = dict(
            execution_id=execution_id, batch_mode=count > 1, status="running",
            started_at=_now(), finished_at=None, duration_seconds=0,
            provider=provider, requested_model=model, summary={}, stages={}, shared_requests=[],
            videos=[
                dict(video_id=str(uuid4()), execution_id=execution_id, index=i + 1,
                     source=getattr(cfg, "source_platform", "youtube"), title=None,
                     source_duration_seconds=None, provider=provider, requested_model=model,
                     status="queued", started_at=None, finished_at=None, duration_seconds=0,
                     analysis_cached=bool(getattr(cfg, "load_gemini_json", False)),
                     transcription_cost_usd="0", summary={}, stages={}, pipeline_stages={},
                     clips=[], requests=[])
                for i in range(count)
            ],
        )
        self.history = []

    def __enter__(self):
        self._start = monotonic()
        self._token = _current.set(self)
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if data["schema_version"] != 1 or not isinstance(data["executions"], list):
                raise ValueError
            for execution in data["executions"]:
                update_execution(execution)
            global_usage(data["executions"])
            self.history = data["executions"]
        except FileNotFoundError:
            pass
        except Exception:
            # Preserve an unreadable file for recovery instead of overwriting history.
            self.path = self.path.with_name(f"llm_usage_{self.execution['execution_id']}.json")
            print("[Usage] Riwayat tidak terbaca. Laporan baru disimpan terpisah.", file=sys.stderr)
        self.history.append(self.execution)
        self.save()
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            statuses = {v["status"] for v in self.execution["videos"]}
            if isinstance(exc, KeyboardInterrupt) or "cancelled" in statuses:
                status = "cancelled"
            elif statuses == {"completed"} and exc is None:
                status = "completed"
            elif statuses & {"completed", "partially_completed"}:
                status = "partially_completed"
            else:
                status = "failed"
            self.execution.update(status=status, finished_at=_now())
            if self.save():
                print(f"[Usage] {self.path}")
        finally:
            _current.reset(self._token)

    @contextmanager
    def video(self, index):
        self.active = self.execution["videos"][index]
        self._video_start = monotonic()
        self.active.update(started_at=_now(), status="running")
        self.save()
        try:
            yield
        except KeyboardInterrupt:
            self.active["status"] = "cancelled"
            raise
        except Exception as exc:
            record_result(getattr(exc, "partial_result", None))
            if self.active["status"] != "partially_completed":
                self.active["status"] = "failed"
            raise
        finally:
            if self.active["status"] == "running":
                self.active["status"] = "failed"
            self.stage(None)
            self.active.update(finished_at=_now(), duration_seconds=round(monotonic() - self._video_start, 3))
            self.active = None
            self.save()

    def stage(self, name):
        if name == self._stage:
            return
        stages = self.active["pipeline_stages"]
        if self._stage:
            status = self.active["status"]
            stages[self._stage].update(
                status="completed" if name or status == "completed" else status,
                duration_seconds=round(monotonic() - self._stage_start, 3),
            )
        self._stage = name
        if name:
            self._stage_start = monotonic()
            stages[name] = dict(status="running", duration_seconds=0)
            self.save()

    def save(self):
        """Analytics must not mask an inference error or fail a successful render."""
        try:
            now = monotonic()
            self.execution["duration_seconds"] = round(now - self._start, 3)
            if self.active:
                self.active["duration_seconds"] = round(now - self._video_start, 3)
            update_execution(self.execution)
            data = dict(schema_version=1, currency="USD", latest_execution_id=self.execution["execution_id"],
                        global_usage=global_usage(self.history), executions=self.history)
            tmp = self.path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                           encoding="utf-8")
            tmp.replace(self.path)
            return True
        except Exception:
            if not self._warned:
                self._warned = True
                print("[Usage] Laporan biaya tidak dapat diperbarui.", file=sys.stderr)
            return False


def observe_response(response):
    """Extract allowlisted fields before adapters validate or discard the response."""
    call = _active_call.get()
    if call is not None and call.received is None:
        call.received = monotonic()
        try:
            status = field(response, "status_code") or field(field(response, "sdk_http_response"), "status_code")
            if type(status) is int and 100 <= status <= 599:
                call.http_status = status
            call.metrics = response_usage(response, call.provider, call.model, _current.get().pricing)
        except Exception:
            # Even a malformed SDK usage object must not change the inference result.
            call.metrics = response_usage(None, call.provider, call.model, {})


class RequestSeries:
    """Each logical operation owns its own retry chain, even within one stage."""

    def __init__(self, stage, provider, model):
        self.stage = stage
        self.provider = provider
        self.model = identifier(model)
        self.parent = None
        self.retry = 0

    @contextmanager
    def attempt(self, model=None):
        report = _current.get()
        if report is None:
            yield
            return
        if model is not None:
            self.model = identifier(model)
        start, timestamp = monotonic(), _now()
        self.received = self.metrics = self.http_status = None
        token = _active_call.set(self)
        error = None
        try:
            yield
        except BaseException as exc:
            error = exc
            raise
        finally:
            _active_call.reset(token)
            try:
                self._record(report, start, timestamp, error)
            except Exception:
                print("[Usage] Metadata permintaan tidak dapat dicatat.", file=sys.stderr)

    def _record(self, report, start, timestamp, error):
        elapsed = round(((self.received or monotonic()) - start) * 1000, 3)
        status = inspect_error(error)["status"] if error is not None else None
        kind = classify_error(error) if error is not None else None
        row = dict(
            request_id=str(uuid4()), execution_id=report.execution["execution_id"],
            video_id=report.active["video_id"] if report.active else None,
            stage=self.stage, timestamp=timestamp, provider=self.provider, requested_model=self.model,
            status="failed" if error is not None else "success", response_ms=elapsed,
            retry_attempt=self.retry, parent_request_id=self.parent, http_status=status or self.http_status,
            error_code=kind, error_message=f"Request failed ({kind})." if kind else None,
        )
        row.update(self.metrics or response_usage(error, self.provider, self.model, report.pricing))
        rows = report.active["requests"] if report.active else report.execution["shared_requests"]
        rows.append(row)
        self.parent = row["request_id"]
        self.retry += 1
        report.save()
