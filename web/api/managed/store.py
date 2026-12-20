"""A durable single-host queue. Inserting the job is the enqueue operation."""

from __future__ import annotations

from contextlib import closing, contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
import re
import shutil
import sqlite3
import time
from uuid import uuid4

from clipping import __version__

from .telemetry import stage_name


@dataclass(frozen=True)
class Limits:
    max_bytes: int = 512 * 1024 * 1024
    max_seconds: int = 3600
    max_clips: int = 7
    parallel_uploads: int = 1
    per_owner: int = 2
    capacity: int = 16
    retention: int = 86400
    attempts: int = 2
    daily_jobs: int = 10

    def __post_init__(self):
        if any(type(n) is not int or n < 1 for n in vars(self).values()):
            raise ValueError("Limits must be positive integers")


class JobError(Exception):
    def __init__(self, status: int, code: str):
        super().__init__(code)
        self.status = status
        self.code = code


def require_private(path):
    project = Path(__file__).resolve().parents[3]
    if path.resolve() != path or any(
        path.is_relative_to((project / public).resolve())
        for public in ("web", "docs", "outputs", "uploads")
    ):
        raise ValueError("Managed storage must be outside public directories")


@contextmanager
def exclusive_worker(root):
    # An independent SQLite lock dies with the process. A second worker
    # must never recover a job while the first worker is still rendering.
    with closing(sqlite3.connect(root / "worker.lock", timeout=0)) as lock:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError:
            raise RuntimeError("Managed worker already active or storage unavailable") from None
        yield


class Store:
    def __init__(self, root: Path, limits: Limits, clock=time.time, *, billing=None):
        self.root = root.resolve()
        self.limits = limits
        self.clock = clock
        self.billing = billing
        self.jobs = self.root / "jobs"
        self.uploads = self.root / "uploads"
        for directory in (self.root, self.jobs, self.uploads):
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            if directory.resolve() != directory:
                raise ValueError("Private storage directories cannot be aliases")
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS uploads (
                    id TEXT PRIMARY KEY, owner TEXT NOT NULL, expires REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, owner TEXT NOT NULL, idem TEXT NOT NULL,
                    request TEXT NOT NULL, upload TEXT, core_version TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'queued', stage TEXT NOT NULL DEFAULT 'queue',
                    percent REAL DEFAULT 0, attempt INTEGER NOT NULL DEFAULT 0,
                    cancel INTEGER NOT NULL DEFAULT 0, due REAL NOT NULL,
                    clips TEXT NOT NULL DEFAULT '[]', error TEXT, expires REAL,
                    UNIQUE(owner, idem)
                );
                CREATE INDEX IF NOT EXISTS ready ON jobs(status, due);
                CREATE UNIQUE INDEX IF NOT EXISTS active ON jobs(status) WHERE status='running';
                CREATE TABLE IF NOT EXISTS job_attempts (
                    job_id TEXT NOT NULL, attempt INTEGER NOT NULL, queue_ms INTEGER,
                    source_ms INTEGER, stage_ms TEXT, peak_rss_bytes INTEGER,
                    last_stage TEXT, recovered INTEGER NOT NULL DEFAULT 0,
                    outcome TEXT, ended REAL, PRIMARY KEY(job_id, attempt)
                );
                CREATE TABLE IF NOT EXISTS daily_jobs (
                    owner TEXT PRIMARY KEY, day INTEGER NOT NULL, used INTEGER NOT NULL
                );
            """)
            if billing:
                db.executescript(billing.schema)
            elif db.execute("SELECT 1 FROM sqlite_master WHERE name='sandbox_accounts'").fetchone():
                if db.execute("SELECT 1 FROM sandbox_accounts LIMIT 1").fetchone():
                    raise ValueError("This data directory requires its sandbox configuration")
            # Keep existing queues readable. Old rows have no reliable start or end time.
            db.execute("BEGIN IMMEDIATE")
            if "duration_ms" not in {row["name"] for row in db.execute("PRAGMA table_info(uploads)")}:
                db.execute("ALTER TABLE uploads ADD COLUMN duration_ms INTEGER")
            if billing:
                billing.initialize(db, self.clock())
            columns = {row["name"] for row in db.execute("PRAGMA table_info(jobs)")}
            for name in ("created_at", "started_at", "finished_at"):
                if name not in columns:
                    db.execute(f"ALTER TABLE jobs ADD COLUMN {name} REAL")
            db.execute("UPDATE jobs SET created_at=due WHERE created_at IS NULL")
            db.execute("CREATE INDEX IF NOT EXISTS history ON jobs(owner, created_at DESC)")

    @contextmanager
    def connect(self, *, write=False):
        with closing(sqlite3.connect(self.root / "jobs.sqlite3", timeout=10)) as db, db:
            db.row_factory = sqlite3.Row
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db

    def worker_lock(self):
        return exclusive_worker(self.root)

    def check_version(self):
        # Refuse a mismatched deployment before claiming or settling anything.
        with self.connect() as db:
            if db.execute("""SELECT 1 FROM jobs WHERE expires IS NULL AND core_version<>?
                             LIMIT 1""", (__version__,)).fetchone():
                raise RuntimeError("Active jobs require a different core version")

    def register(self, owner, upload_id, temporary, duration_ms=None):
        with self.connect(write=True) as db:
            db.execute("INSERT INTO uploads(id,owner,expires,duration_ms) VALUES (?, ?, ?, ?)",
                       (upload_id, owner, self.clock() + self.limits.retention, duration_ms))
            temporary.replace(self.uploads / f"{upload_id}.mp4")

    def quota(self, owner):
        day = int(self.clock() // 86400)
        with self.connect() as db:
            row = db.execute("SELECT used FROM daily_jobs WHERE owner=? AND day=?",
                             (owner, day)).fetchone()
            quota = {"used": row["used"] if row else 0, "limit": self.limits.daily_jobs,
                     "resets_at": (day + 1) * 86400}
            if self.billing:
                quota["credits"] = self.billing.balance(db, owner)
            return quota

    def history(self, owner, limit, offset):
        with self.connect() as db:
            return db.execute("""SELECT * FROM jobs WHERE owner=? AND (expires IS NULL OR expires>?)
                                 ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?""",
                              (owner, self.clock(), limit, offset)).fetchall()

    def submit(self, owner, key, payload):
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        with self.connect(write=True) as db:
            now = self.clock()
            old = db.execute("SELECT * FROM jobs WHERE owner=? AND idem=?", (owner, key)).fetchone()
            if old:
                if old["request"] != encoded:
                    raise JobError(409, "IDEMPOTENCY_CONFLICT")
                if old["expires"] is None or old["expires"] > now:
                    return old["id"]
                raise JobError(410, "JOB_EXPIRED")
            upload = payload.get("upload_id")
            duration_ms = None
            if upload:
                source = db.execute("SELECT duration_ms FROM uploads WHERE id=? AND owner=? AND expires>?",
                                    (upload, owner, now)).fetchone()
                if not source:
                    raise JobError(404, "SOURCE_NOT_FOUND")
                duration_ms = source["duration_ms"]
            total, own = db.execute(
                "SELECT count(*),count(CASE WHEN owner=? THEN 1 END) FROM jobs WHERE expires IS NULL",
                (owner,),
            ).fetchone()
            if total >= self.limits.capacity or own >= self.limits.per_owner:
                raise JobError(429, "QUEUE_FULL")
            # One accepted job per slot, even across retries, deletes and restarts.
            # BEGIN IMMEDIATE serializes this check with the job insert.
            day = int(now // 86400)
            counted = db.execute("""INSERT INTO daily_jobs(owner, day, used) VALUES(?, ?, 1)
                ON CONFLICT(owner) DO UPDATE SET day=excluded.day,
                used=CASE WHEN day=excluded.day THEN used+1 ELSE 1 END
                WHERE day!=excluded.day OR used<?""", (owner, day, self.limits.daily_jobs))
            if not counted.rowcount:
                raise JobError(429, "DAILY_LIMIT")
            job_id = uuid4().hex
            if self.billing:
                self.billing.reserve(db, now, owner, key, job_id, duration_ms)
            db.execute("""INSERT INTO jobs(id,owner,idem,request,upload,core_version,due,created_at)
                          VALUES(?,?,?,?,?,?,?,?)""",
                       (job_id, owner, key, encoded, upload, __version__, now, now))
            return job_id

    def owned(self, owner, job_id, *, action="read"):
        with self.connect(write=action != "read") as db:
            job = db.execute("""SELECT * FROM jobs WHERE owner=? AND id=?
                                AND (expires IS NULL OR expires>?)""",
                             (owner, job_id, self.clock())).fetchone()
            if not job:
                raise JobError(404, "JOB_NOT_FOUND")
            if action == "delete":
                if job["expires"] is None:
                    raise JobError(409, "JOB_ACTIVE")
                db.execute("UPDATE jobs SET expires=0 WHERE id=?", (job_id,))
            elif action == "cancel" and job["expires"] is None:
                if job["status"] == "queued":
                    now = self.clock()
                    if self.billing:
                        self.billing.finish(db, now, job_id, "cancelled")
                    db.execute("UPDATE jobs SET status='cancelled',cancel=1,expires=?,finished_at=? WHERE id=?",
                               (now + self.limits.retention, now, job_id))
                else:
                    db.execute("UPDATE jobs SET cancel=1 WHERE id=?", (job_id,))
                job = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            return job

    def running(self):
        with self.connect() as db:
            return db.execute("SELECT * FROM jobs WHERE status='running'").fetchone()

    def claim(self):
        with self.connect(write=True) as db:
            now = self.clock()
            row = db.execute("""SELECT id,attempt,created_at FROM jobs WHERE status='queued' AND due<=?
                                ORDER BY due, rowid LIMIT 1""", (now,)).fetchone()
            if not row:
                return None
            job_id = row["id"]
            since = row["created_at"]
            if row["attempt"]:
                previous = db.execute("SELECT ended FROM job_attempts WHERE job_id=? AND attempt=?",
                                      (job_id, row["attempt"])).fetchone()
                since = previous["ended"] if previous else None
            queue_ms = None if since is None else max(0, round((now - since) * 1000))
            db.execute("""INSERT INTO job_attempts(job_id,attempt,queue_ms) VALUES(?,?,?)""",
                       (job_id, row["attempt"] + 1, queue_ms))
            db.execute("""UPDATE jobs SET status='running',attempt=attempt+1,stage='source',
                          started_at=coalesce(started_at,?),percent=0 WHERE id=?""", (now, job_id))
            return db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()

    def progress(self, job_id, stage, percent):
        if type(percent) not in (float, int) or not 0 <= percent <= 100:
            percent = None
        with self.connect(write=True) as db:
            db.execute("UPDATE jobs SET stage=?,percent=? WHERE id=?", (stage_name(stage), percent, job_id))

    def cancelled(self, job_id):
        with self.connect() as db:
            return bool(db.execute("SELECT cancel FROM jobs WHERE id=?", (job_id,)).fetchone()[0])

    def finish(self, job_id, status, clips, error=None, *, transient=False, usage=None,
               output_bytes=0, measurement=None):
        with self.connect(write=True) as db:
            job = db.execute("SELECT * FROM jobs WHERE id=? AND status='running'", (job_id,)).fetchone()
            if not job:
                return
            if self.billing and usage is not None:
                db.execute("""INSERT INTO attempt_usage
                              SELECT job_id,?,?,?,?,? FROM job_usage WHERE job_id=?""",
                           (job["attempt"], *usage, job_id))
            now = self.clock()
            if job["cancel"]:
                status, error = "cancelled", None
            elif (transient and not clips and job["attempt"] < self.limits.attempts
                  and job["stage"] in ("source", "configure", "download", "transcribe")):
                status = "retry"
            # On restart the last durable stage is known, but elapsed time and
            # memory would include downtime or a different process. Leave them null.
            db.execute("""INSERT INTO job_attempts(job_id,attempt) VALUES(?,?)
                          ON CONFLICT DO NOTHING""", (job_id, job["attempt"]))
            db.execute("""UPDATE job_attempts SET last_stage=?,recovered=?,outcome=?,ended=?,
                          source_ms=?,stage_ms=?,peak_rss_bytes=? WHERE job_id=? AND attempt=?""",
                       (measurement.stage if measurement else stage_name(job["stage"]),
                        measurement is None, status, now, measurement.source_ms if measurement else None,
                        measurement.durations() if measurement else None, measurement.peak if measurement else None,
                        job_id, job["attempt"]))
            if status == "retry":
                db.execute("""UPDATE jobs SET status='queued',stage='queue',percent=0,due=?
                              WHERE id=?""", (now + job["attempt"], job_id))
                return
            if self.billing:
                self.billing.finish(db, now, job_id, status, output_bytes)
            db.execute("""UPDATE jobs SET status=?,clips=?,error=?,expires=?,finished_at=?,
                          percent=CASE WHEN ?='completed' THEN 100 ELSE percent END WHERE id=?""",
                       (status, json.dumps(clips), error, now + self.limits.retention, now,
                        status, job_id))

    def clean(self, *, startup=False):
        # Keep the row until private files are gone. A busy Windows file or
        # interrupted deletion can be retried by the next sweep.
        now = self.clock()
        with self.connect(write=True) as db:
            for row in db.execute("SELECT id FROM jobs WHERE expires<=?", (now,)).fetchall():
                directory = self.jobs / row["id"]
                try:
                    if directory.exists():
                        shutil.rmtree(directory)
                    if self.billing:
                        db.execute("UPDATE job_usage SET removed_at=? WHERE job_id=?", (now, row["id"]))
                    db.execute("DELETE FROM job_attempts WHERE job_id=?", (row["id"],))
                    db.execute("DELETE FROM jobs WHERE id=?", (row["id"],))
                except OSError:
                    continue
            expired = db.execute("""SELECT id FROM uploads WHERE expires<=? AND NOT EXISTS
                (SELECT 1 FROM jobs WHERE upload=uploads.id AND expires IS NULL)""", (now,)).fetchall()
            for row in expired:
                try:
                    (self.uploads / (row["id"] + ".mp4")).unlink(missing_ok=True)
                    db.execute("DELETE FROM uploads WHERE id=?", (row["id"],))
                except OSError:
                    continue
            if startup:
                for path in self.uploads.iterdir():
                    if not re.fullmatch("[0-9a-f]{32}", path.stem):
                        continue
                    if path.suffix == ".part" or (path.suffix == ".mp4" and not db.execute(
                        "SELECT 1 FROM uploads WHERE id=?", (path.stem,)
                    ).fetchone()):
                        path.unlink(missing_ok=True)
                for row in db.execute("SELECT id FROM jobs WHERE status!='running'"):
                    self.discard_work(row["id"])

    def discard_work(self, job_id):
        for path in (self.jobs / job_id).glob("attempt-*"):
            shutil.rmtree(path, ignore_errors=True)
