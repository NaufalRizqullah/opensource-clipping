"""Bounded, per-attempt measurements for the single managed worker."""

from __future__ import annotations

import json
import os
import sys
import threading
import time


if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    # PROCESS_MEMORY_COUNTERS contains two DWORDs and eight SIZE_T fields.
    class Counters(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD),
                    ("values", ctypes.c_size_t * 8)]


STAGES = frozenset(("queue", "source", "configure", "download", "transcribe", "analyze",
                    "metadata", "prepare", "render", "finalize", "publish"))
CORE_ERRORS = frozenset("""
    INVALID_CONTEXT INVALID_SOURCE INVALID_REQUEST CACHE_MISSING ENGINE_BUSY NO_HIGHLIGHTS
    CALLBACK_FAILED PROVIDER_CONFIG PROVIDER_FAILED INVALID_CACHE MISSING_DEPENDENCY
    CONFIG_FAILED SOURCE_FAILED TRANSCRIPTION_FAILED INVALID_METADATA PREPARATION_FAILED
    RENDER_FAILED FINALIZE_FAILED
""".split())


def stage_name(value):
    return value if value in STAGES else "unknown"


def resident_bytes():
    """Current process RSS, not the lifetime high-water mark of earlier jobs."""
    try:
        if sys.platform == "win32":
            data = Counters()
            data.size = ctypes.sizeof(data)
            kernel = ctypes.windll.kernel32
            if kernel.K32GetProcessMemoryInfo(wintypes.HANDLE(-1), ctypes.byref(data), data.size):
                return data.values[1]
        elif sys.platform.startswith("linux"):
            with open("/proc/self/statm", encoding="ascii") as stat:
                return int(stat.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, AttributeError, IndexError, ValueError):
        pass
    return None


class Measurement:
    """Never collect paths, progress messages, prompts or provider exceptions."""

    def __init__(self):
        self.stage = "source"
        self.times = {}
        self.peak = None
        self.source_ms = None
        self._done = threading.Event()

    def _sample(self):
        current = resident_bytes()
        if current is not None:
            self.peak = max(current, self.peak or 0)

    def _monitor(self):
        while not self._done.wait(0.05):
            self._sample()

    def __enter__(self):
        self._sample()
        self._thread = threading.Thread(target=self._monitor, name="managed-rss", daemon=True)
        self._thread.start()
        self.started = self._since = time.perf_counter()
        return self

    def advance(self, stage):
        now = time.perf_counter()
        self.times[self.stage] = self.times.get(self.stage, 0) + now - self._since
        self.stage = stage_name(stage)
        self._since = now

    def __exit__(self, *_):
        self.advance(self.stage)
        self.elapsed = self._since - self.started
        self._done.set()
        self._thread.join()
        self._sample()

    def durations(self):
        return json.dumps({stage: round(seconds * 1000, 3) for stage, seconds in self.times.items()})


def report(db, job_id, now):
    """Local operator view. Only explicit columns are eligible for output."""
    job = db.execute("""SELECT id,core_version,status,stage FROM jobs
                        WHERE id=? AND (expires IS NULL OR expires>?)""", (job_id, now)).fetchone()
    if job is None:
        raise ValueError("Job unavailable")
    attempts = []
    for row in db.execute("""SELECT attempt,queue_ms,source_ms,stage_ms,peak_rss_bytes,
                             last_stage,recovered,outcome FROM job_attempts
                             WHERE job_id=? ORDER BY attempt""", (job_id,)):
        times = json.loads(row["stage_ms"]) if row["stage_ms"] else None
        attempts.append({**row, "stage_ms": times, "recovered": bool(row["recovered"])})
    result = {**job, "attempts": attempts}
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='job_usage'").fetchone():
        from .usage import report as usage_report

        billing = usage_report(db, job_id, now)
        if billing:
            result["sandbox_cost"] = billing["sandbox_cost"]["per_job"]
    return result
