"""Admission and delivery limits for larger Starwish highlight jobs."""

from contextlib import contextmanager
from contextvars import ContextVar
import errno
import os
import shutil
import subprocess
import time


DIRECT_CLIPS = 3
ARCHIVE_NAME = "clips_extra.zip"
MEDIA_FIELDS = ("video", "thumbnail", "subtitle")
MIB = 1024 ** 2
MAX_FILE_BYTES = 10 * 1024 ** 3
DISK_RESERVE = 128 * MIB
BATCH_SECONDS = 600  # Conservative GPU dev/test ceiling, including source acquisition.
MAX_REMOTE_CALLS = 96
CALL_LIMIT_EXIT = 75
DELIVERY_SECONDS = 35
TIME_LIMIT = "Time budget reached. Reserved time to deliver the completed clips."
DISK_LIMIT = "Insufficient free disk for another clip and delivery of the completed files."
FILE_LIMIT = "The next clip would exceed the Starwish file size limit."
CALL_LIMIT = "Remote inference budget reached."
_media_deadline = ContextVar("media_deadline", default=None)


class BatchLimit(Exception):
    """A planned stop. Other failures must still fail the whole render."""


def media_timeout():
    deadline = _media_deadline.get()
    if deadline is not None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise BatchLimit(TIME_LIMIT)
        return remaining
    return None


@contextmanager
def job_budget():
    """Bound subprocesses on short jobs too. Standalone local renders have no GPU deadline."""
    if "OSC_BATCH_SECONDS" not in os.environ:
        yield
        return
    seconds = min(BATCH_SECONDS, int(os.environ["OSC_BATCH_SECONDS"]))
    token = _media_deadline.set(time.monotonic() + seconds - DELIVERY_SECONDS)
    try:
        media_timeout()
        yield
    finally:
        _media_deadline.reset(token)


def media_names(record):
    return [record[field] for field in MEDIA_FIELDS if record.get(field)]


def run_worker(*args, **kwargs):
    """Keep optional per-clip AI work inside the same deadline as the encode."""
    timeout = media_timeout()
    if timeout is None:
        return subprocess.run(*args, **kwargs)
    check = kwargs.pop("check", False)
    try:
        result = subprocess.run(*args, timeout=timeout, **kwargs)
    except subprocess.TimeoutExpired:
        raise BatchLimit(TIME_LIMIT) from None
    if result.returncode == CALL_LIMIT_EXIT:
        raise BatchLimit(CALL_LIMIT)
    if check:
        result.check_returncode()
    return result


class ClipBatch:
    def __init__(self, started, stage, output):
        self.stage = stage
        self.output = output if output.is_dir() else output.parent
        seconds = min(BATCH_SECONDS, int(os.environ.get("OSC_BATCH_SECONDS", BATCH_SECONDS)))
        self.deadline = started + seconds - DELIVERY_SECONDS
        self.archive_bytes = self.total_bytes = 0
        self.seconds_per_clip = 0
        self.bytes_per_clip = 0
        self.reason = None

    def remaining(self):
        # Allow extra time to write the archive or copy between filesystems.
        return self.deadline - time.monotonic() - self.total_bytes / (50 * MIB)

    def check(self, index, duration):
        if self.remaining() < max(5, self.seconds_per_clip * 1.25):
            return TIME_LIMIT
        # The first pass estimates one MiB per second. Subsequent passes use
        # actual output sizes, including the effects of the selected encoder.
        estimate = max(1, self.bytes_per_clip * 1.25 or duration * MIB)
        if index > DIRECT_CLIPS and self.archive_bytes + estimate + MIB > MAX_FILE_BYTES:
            return FILE_LIMIT
        free = min(shutil.disk_usage(self.stage).free, shutil.disk_usage(self.output).free)
        if free < DISK_RESERVE + self.total_bytes + 2 * estimate:
            return DISK_LIMIT
        return None

    @contextmanager
    def rendering(self, index):
        token = _media_deadline.set(self.deadline - self.total_bytes / (50 * MIB))
        try:
            yield
        except BatchLimit as exc:
            self.reason = str(exc)
        except OSError as exc:
            if exc.errno != errno.ENOSPC:
                raise
            self.reason = DISK_LIMIT
        finally:
            _media_deadline.reset(token)
        if self.reason:
            # Release an interrupted encode before writing the previous ranks' archive.
            suffix = "" if index == 1 else f"_{index}"
            for name in (f"clip{suffix}.mp4", f"clip{suffix}.mix.mp4", f"thumbnail{suffix}.jpg"):
                (self.stage / name).unlink(missing_ok=True)

    def accept(self, index, record, started):
        sizes = [(self.stage / name).stat().st_size for name in media_names(record)]
        size = sum(sizes)
        if any(n > MAX_FILE_BYTES for n in sizes) or (
                index > DIRECT_CLIPS and self.archive_bytes + size + MIB > MAX_FILE_BYTES):
            self.reason = FILE_LIMIT
        elif shutil.disk_usage(self.output).free < self.total_bytes + size + DISK_RESERVE:
            self.reason = DISK_LIMIT
        if self.reason:
            # Never strand a previous clip because the latest encode was much larger than predicted.
            for name in media_names(record):
                (self.stage / name).unlink()
            return False
        self.seconds_per_clip = max(self.seconds_per_clip, time.monotonic() - started)
        self.bytes_per_clip = max(self.bytes_per_clip, size)
        self.total_bytes += size
        if index > DIRECT_CLIPS:
            self.archive_bytes += size
        return True
