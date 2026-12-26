"""Versioned, atomic checkpoints for resumable AI jobs.

Checkpoints are provider-neutral and separate from the legacy
``gemini_response.json`` cache. A cache key binds a checkpoint to the transcript,
provider/model, prompt/schema version, strategy, generation settings and window
boundaries so incompatible work is never resumed.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import threading
import time


CHECKPOINT_VERSION = 1
CHECKPOINT_FILENAME = "ai_checkpoint.json"
_LOCK_TIMEOUT = 10.0
_STALE_LOCK_SECONDS = 120.0
_thread_lock = threading.Lock()


def canonical_json(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def cache_key(*, transcript_hash, provider, model, prompt_version="1", schema_version="1",
              strategy="auto", generation=None, windows=None) -> str:
    """Hash every input that changes the meaning of cached AI output."""
    payload = {
        "transcript": transcript_hash,
        "provider": provider,
        "model": model,
        "prompt_version": prompt_version,
        "schema_version": schema_version,
        "strategy": strategy,
        "generation": generation or {},
        "windows": windows or [],
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


@contextmanager
def file_lock(path: Path, *, timeout: float = _LOCK_TIMEOUT):
    """Cross-process exclusive lock using an O_EXCL lock file."""
    lock_path = Path(path).with_suffix(Path(path).suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout
    handle = None
    while handle is None:
        try:
            handle = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(handle, str(os.getpid()).encode("ascii"))
        except FileExistsError:
            try:
                stale = time.time() - lock_path.stat().st_mtime > _STALE_LOCK_SECONDS
            except OSError:
                stale = False
            if stale:
                try:
                    lock_path.unlink()
                except OSError:
                    pass
                continue
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Checkpoint lock masih dipegang proses lain: {lock_path.name}")
            time.sleep(0.05)
    try:
        yield
    finally:
        try:
            os.close(handle)
        finally:
            try:
                lock_path.unlink()
            except OSError:
                pass


class CheckpointStore:
    """A small JSON document with atomic replace and per-section updates."""
    def __init__(self, path, *, enabled: bool = True, clock=time.time):
        if enabled and path is None:
            raise ValueError("An enabled checkpoint store needs a path.")
        self.path = Path(path) if path is not None else None
        self.enabled = enabled
        self._clock = clock
        self._data: dict | None = None
        self._dirty = False
        self.load_error: str | None = None

    def load(self, *, expected_key: str | None = None) -> dict | None:
        if not self.enabled:
            return None
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as exc:
            # Corrupt or unreadable checkpoints are ignored, not silently trusted.
            self.load_error = type(exc).__name__
            return None
        if not isinstance(data, dict) or data.get("version") != CHECKPOINT_VERSION:
            return None
        if expected_key is not None and data.get("cache_key") != expected_key:
            return None
        self._data = data
        return data

    def init(self, *, key: str, meta: dict | None = None, resume: bool = True) -> dict:
        """Resume a compatible document or start a fresh one."""
        existing = self.load(expected_key=key) if resume else None
        if existing is not None and isinstance(existing.get("sections"), dict):
            self.set_status("in_progress")
            return existing
        self._data = {
            "version": CHECKPOINT_VERSION,
            "cache_key": key,
            "created_at": self._clock(),
            "updated_at": self._clock(),
            "status": "in_progress",
            "meta": dict(meta or {}),
            "sections": {},
        }
        self._dirty = True
        self.save()
        return self._data

    @property
    def data(self) -> dict:
        return self._data if self._data is not None else {}

    def get(self, section: str, key: str, default=None):
        values = self.data.get("sections", {}).get(section)
        return values.get(key, default) if isinstance(values, dict) else default

    def put(self, section: str, key: str, value) -> None:
        if not self.enabled:
            return
        if self._data is None:
            raise RuntimeError("CheckpointStore.init() must run before put().")
        sections = self._data.setdefault("sections", {})
        if not isinstance(sections.get(section), dict):
            sections[section] = {}
        sections[section][key] = value
        self._dirty = True

    def update_meta(self, **values) -> None:
        if not self.enabled or self._data is None:
            return
        self._data.setdefault("meta", {}).update(values)
        self._dirty = True

    def set_status(self, status: str) -> None:
        if not self.enabled or self._data is None:
            return
        self._data["status"] = status
        self._dirty = True

    def save(self, *, force: bool = False) -> None:
        if not self.enabled or self._data is None or (not self._dirty and not force):
            return
        self._data["updated_at"] = self._clock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self._data, ensure_ascii=False, indent=2) + "\n"
        with _thread_lock, file_lock(self.path):
            temporary = self.path.with_suffix(self.path.suffix + ".tmp")
            with temporary.open("w", encoding="utf-8", newline="\n") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.path)
        self._dirty = False

    def merge_file(self, mutate) -> None:
        """Read-modify-write under the file lock to avoid lost concurrent updates."""
        if not self.enabled:
            return
        with _thread_lock, file_lock(self.path):
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                data = {}
            if not isinstance(data, dict):
                data = {}
            mutate(data)
            data["updated_at"] = self._clock()
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_suffix(self.path.suffix + ".tmp")
            temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            os.replace(temporary, self.path)
            self._data = data


def checkpoint_for(cfg, *, filename=CHECKPOINT_FILENAME):
    """Create a checkpoint store beside the legacy response cache when possible."""
    outputs = getattr(cfg, "outputs_dir", None)
    if not outputs:
        return CheckpointStore(None, enabled=False)
    return CheckpointStore(Path(outputs) / filename)
