"""Local operator commands for a single private managed data directory."""

from __future__ import annotations

import argparse
from contextlib import closing, contextmanager
import hashlib
import json
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile
import time

from . import media, telemetry
from .store import exclusive_worker, require_private


DATABASE = "jobs.sqlite3"


def _file(root, relative):
    path = root / relative
    if path.resolve() != path or not path.is_file() or not path.stat().st_size:
        raise ValueError("Missing or invalid private file")
    return path


@contextmanager
def _database(root, *, writable=False):
    path = _file(root, DATABASE)
    mode = "rw" if writable else "ro"
    with closing(sqlite3.connect(path.as_uri() + "?mode=" + mode, uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN IMMEDIATE" if writable else "BEGIN")
        yield db


def trace(root, job_id):
    with _database(root.resolve() / "managed-v1") as db:
        return telemetry.report(db, job_id, time.time())


def _identifier(value):
    if not re.fullmatch("[0-9a-f]{32}", value):
        raise ValueError("Invalid media identifier")
    return value


def _inventory(db):
    """Derive every relative path from the queue, never from a supplied file list."""
    if [row[0] for row in db.execute("PRAGMA integrity_check")] != ["ok"]:
        raise ValueError("SQLite integrity check failed")
    if db.execute("SELECT 1 FROM jobs WHERE status='running' LIMIT 1").fetchone():
        raise ValueError("Reconcile interrupted jobs before taking a backup")
    if db.execute("""SELECT 1 FROM jobs WHERE status='queued' AND upload IS NOT NULL
                     AND NOT EXISTS (SELECT 1 FROM uploads WHERE uploads.id=jobs.upload)""").fetchone():
        raise ValueError("Queued source unavailable")
    yield DATABASE
    for row in db.execute("SELECT id FROM uploads"):
        yield "uploads/" + _identifier(row["id"]) + ".mp4"
    for row in db.execute("SELECT id,clips FROM jobs"):
        clips = json.loads(row["clips"])
        if not clips:
            continue
        prefix = "jobs/" + _identifier(row["id"]) + "/files/"
        yield prefix + "index.json"
        for clip in clips:
            rank = clip["rank"]
            files = clip["artifacts"]
            if type(rank) is not int or rank < 1 or "video" not in files:
                raise ValueError("Invalid delivery")
            for kind, name in files.items():
                if not any(name == f"{rank}-{kind}{ext}" for ext in media.SUFFIXES.get(kind, ())):
                    raise ValueError("Invalid artifact name")
                yield prefix + name


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@contextmanager
def _new_directory(source, target):
    """Publish only after verification. Never merge a snapshot into a live root."""
    require_private(target.resolve())
    if (target.exists() or target.is_symlink() or target.resolve().is_relative_to(source)
            or not target.parent.is_dir()):
        raise ValueError("Use a new destination outside the source under an existing private directory")
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".osc-copy-") as temporary:
        stage = Path(temporary).resolve() / "verified"
        stage.mkdir(mode=0o700)
        yield stage
        if target.exists() or target.is_symlink():
            raise ValueError("Destination already exists")
        stage.rename(target)


def _copy_media(source, target, paths):
    for relative in paths:
        if relative != DATABASE:
            dest = target / relative
            dest.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            shutil.copyfile(_file(source, relative), dest)


def backup(root, destination):
    """Stopped-service snapshot. Exclude scratch space, sessions and untracked files."""
    source = root.resolve() / "managed-v1"
    require_private(source)
    _file(source, DATABASE)
    with exclusive_worker(source), _database(source, writable=True) as db:
        now = time.time()
        if db.execute("""SELECT 1 FROM jobs WHERE expires<=? UNION ALL
                         SELECT 1 FROM uploads WHERE expires<=? AND NOT EXISTS
                         (SELECT 1 FROM jobs WHERE upload=uploads.id AND expires IS NULL)""",
                      (now, now)).fetchone():
            raise ValueError("Run retention cleanup before backup")
        with _new_directory(source, destination) as stage:
            # Use a separate reader while the first connection excludes writers.
            with _database(source) as reader, closing(sqlite3.connect(stage / DATABASE)) as snapshot:
                reader.backup(snapshot)
            with _database(stage) as saved:
                paths = list(_inventory(saved))
            _copy_media(source, stage, paths)
            hashes = {DATABASE: _digest(stage / DATABASE)}
            for name in paths[1:]:
                hashes[name] = _digest(source / name)
                if _digest(stage / name) != hashes[name]:
                    raise ValueError("Snapshot copy failed verification")
            manifest = {"format": 1, "sha256": hashes}
            (stage / "snapshot.json").write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
    return {"verified_files": len(paths)}


def restore(snapshot, destination):
    """Verify a trusted, operator-held snapshot before making a new root visible."""
    source = snapshot.resolve()
    manifest = json.loads(_file(source, "snapshot.json").read_text(encoding="utf-8"))
    if (not isinstance(manifest, dict) or manifest.get("format") != 1
            or not isinstance(manifest.get("sha256"), dict)):
        raise ValueError("Unknown snapshot format")
    hashes = manifest["sha256"]
    with _new_directory(source, destination) as stage:
        data = stage / "managed-v1"
        data.mkdir(mode=0o700)
        shutil.copyfile(_file(source, DATABASE), data / DATABASE)
        if _digest(data / DATABASE) != hashes.get(DATABASE):
            raise ValueError("Snapshot database mismatch")
        with _database(data) as db:
            paths = list(_inventory(db))
        if set(paths) != hashes.keys():
            raise ValueError("Snapshot inventory mismatch")
        _copy_media(source, data, paths)
        if any(_digest(data / name) != hashes[name] for name in paths):
            raise ValueError("Snapshot content mismatch")
    return {"verified_files": len(paths)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, action in (("trace", trace), ("backup", backup), ("restore", restore)):
        command = commands.add_parser(name)
        command.set_defaults(action=action)
        command.add_argument("snapshot" if name == "restore" else "root", type=Path)
        if name == "trace":
            command.add_argument("job_id")
        else:
            command.add_argument("destination", type=Path)
    options = vars(parser.parse_args())
    options.pop("command")
    action = options.pop("action")
    try:
        print(json.dumps(action(**options), indent=2))
    except (ValueError, RuntimeError, OSError, sqlite3.Error, KeyError, TypeError) as exc:
        # Do not dump paths, database contents or raw exception messages.
        parser.exit(1, f"Managed operation failed ({type(exc).__name__}). Check the operations guide.\n")


if __name__ == "__main__":
    main()
