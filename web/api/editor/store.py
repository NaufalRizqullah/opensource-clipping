"""SQLite stores decisions and references, never video blobs or credentials."""
import json
import os
import re
import shutil
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import HTTPException

from .captions import Draft

ACTIVE = ("queued", "running", "verifying")
preparing = set()


def uid():
    return uuid4().hex


def root():
    return Path(os.getenv("OSC_EDITOR_ROOT", Path(__file__).resolve().parents[3] / ".cache/editor")).resolve()


def clip_dir(clip_id):
    if not re.fullmatch("[0-9a-f]{32}", clip_id):
        raise HTTPException(404, "Klip tidak ditemukan.")
    return root() / "clips" / clip_id


@contextmanager
def db(write=False):
    conn = sqlite3.connect(root() / "editor.sqlite3", timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            if write:
                conn.execute("BEGIN IMMEDIATE")
            yield conn
    finally:
        conn.close()


def initialize():
    for sub in ("work", "clips", "sources"):
        (root() / sub).mkdir(parents=True, exist_ok=True)
    with db(True) as con:
        if con.execute("PRAGMA user_version").fetchone()[0] > 1:
            raise RuntimeError("Skema editor lebih baru. Gunakan image yang sesuai.")
        con.executescript("""
        CREATE TABLE IF NOT EXISTS uploads(id TEXT PRIMARY KEY, name TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS clips(
          id TEXT PRIMARY KEY, job TEXT NOT NULL, generation TEXT NOT NULL, rank INTEGER NOT NULL,
          info TEXT NOT NULL, original TEXT NOT NULL, draft TEXT NOT NULL,
          version INTEGER NOT NULL DEFAULT 0, active TEXT, parent TEXT,
          UNIQUE(job, generation, rank));
        CREATE TABLE IF NOT EXISTS exports(
          id TEXT PRIMARY KEY, clip TEXT NOT NULL REFERENCES clips(id), request TEXT NOT NULL,
          version INTEGER NOT NULL, snapshot TEXT NOT NULL, parent TEXT,
          status TEXT NOT NULL DEFAULT 'queued', progress INTEGER DEFAULT 0, error TEXT,
          created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, UNIQUE(clip, request));
        PRAGMA user_version=1;
        """)
        con.execute("UPDATE exports SET status='interrupted', error='Proses berhenti. Coba ekspor lagi.' "
                    "WHERE status IN ('queued','running','verifying')")
        incomplete = con.execute("SELECT id, clip FROM exports WHERE status != 'succeeded'").fetchall()
        known = con.execute("SELECT id,generation FROM clips").fetchall()
    # A crash between an atomic move and the SQLite commit can leave private orphans.
    for sub, key in (("clips", "id"), ("sources", "generation")):
        keep = {item[key] for item in known}
        for folder in (root() / sub).iterdir():
            if (folder.name not in keep and re.fullmatch("[a-f0-9]{32}", folder.name)
                    and folder.is_dir() and not folder.is_symlink()):
                shutil.rmtree(folder)
    for task in incomplete:
        if not re.fullmatch("[a-f0-9]{32}", task["id"]):
            continue
        folder = clip_dir(task["clip"])
        if folder.is_symlink():
            continue
        (folder / (task["id"] + ".mp4")).unlink(missing_ok=True)
        version = folder / "versions" / task["id"]
        if not version.parent.is_symlink() and not version.is_symlink() and version.is_dir():
            shutil.rmtree(version)
    for folder in (root() / "work").iterdir():
        if re.fullmatch("[a-f0-9]{32}", folder.name) and folder.is_dir() and not folder.is_symlink():
            shutil.rmtree(folder)


def remember_upload(name):
    key = uid()
    with db(True) as con:
        con.execute("INSERT INTO uploads VALUES (?,?)", (key, name))
    return key


def upload_name(key):
    with db() as con:
        row = con.execute("SELECT name FROM uploads WHERE id=?", (key,)).fetchone()
    if not row:
        raise HTTPException(404, "Unggahan tidak ditemukan.")
    return row["name"]


def publish(clip_id, job_id, generation, rank, info, draft):
    draft.validate_time(info["duration"])
    snapshot = draft.model_dump_json()
    with db(True) as con:
        con.execute("INSERT INTO clips(id,job,generation,rank,info,original,draft) VALUES (?,?,?,?,?,?,?)",
                    (clip_id, job_id, generation, rank, json.dumps(info), snapshot, snapshot))


def generations(job_id):
    with db() as con:
        rows = con.execute("SELECT generation,rank,id,active FROM clips WHERE job=? ORDER BY rowid DESC", (job_id,))
        return [dict(row) for row in rows]


def get(job_id, clip_id):
    with db() as con:
        row = con.execute("SELECT * FROM clips WHERE id=? AND job=?", (clip_id, job_id)).fetchone()
    if not row:
        raise HTTPException(404, "Klip tidak ditemukan pada job ini.")
    return dict(row, info=json.loads(row["info"]), draft=json.loads(row["draft"]))


def save(clip, version, draft: Draft, parent=None):
    from .timeline import program_info
    draft.validate_time(program_info(clip, draft.cuts, draft.framing, draft.composition)["duration"])
    with db(True) as con:
        changed = con.execute("UPDATE clips SET draft=?,version=version+1,parent=coalesce(?,parent) "
                              "WHERE id=? AND version=?",
                              (draft.model_dump_json(), parent, clip["id"], version))
        if not changed.rowcount:
            raise HTTPException(409, "Draf telah diubah di tab lain.")
    return {"version": version+1, "draft": draft}


def queue(clip_id, version, key, retry=None):
    with db(True) as con:
        previous = con.execute("SELECT id,version FROM exports WHERE clip=? AND request=?",
                               (clip_id, key)).fetchone()
        if previous:
            if previous["version"] != version:
                raise HTTPException(409, "Kunci ekspor sudah dipakai.")
            return previous["id"], False
        if con.execute("SELECT 1 FROM exports WHERE clip=? AND status IN ('queued','running','verifying')",
                       (clip_id,)).fetchone():
            raise HTTPException(409, "Ekspor klip ini masih berjalan.")
        eid = uid()
        insert = "INSERT INTO exports(id,clip,request,version,snapshot,parent) "
        if retry:
            row = con.execute(insert + "SELECT ?,clip,?,version,snapshot,parent FROM exports "
                               "WHERE clip=? AND id=? AND version=? AND status IN ('cancelled','failed','interrupted')",
                               (eid, key, clip_id, retry, version))
        else:
            row = con.execute(insert + "SELECT ?,id,?,version,draft,coalesce(parent,active,'original') "
                              "FROM clips WHERE id=? AND version=?", (eid, key, clip_id, version))
        if not row.rowcount:
            raise HTTPException(409, "Simpan ulang draf sebelum ekspor.")
    return eid, True


def job_busy(job_id):
    if job_id in preparing:
        return True
    with db() as con:
        return bool(con.execute("SELECT 1 FROM clips c JOIN exports e ON c.id=e.clip "
                                "WHERE c.job=? AND e.status IN ('queued','running','verifying')",
                                (job_id,)).fetchone())


def history(clip_id):
    with db() as con:
        return [dict(row, thumbnail=row["status"]=="succeeded" and
                     (clip_dir(clip_id)/"versions"/row["id"]/"thumbnail.jpg").is_file())
                for row in con.execute(
            "SELECT id,version,status,created,parent,error,progress FROM exports WHERE clip=? ORDER BY rowid DESC",
            (clip_id,))]


def task(clip_id, eid):
    with db() as con:
        row = con.execute("SELECT * FROM exports WHERE clip=? AND id=?", (clip_id, eid)).fetchone()
    if not row:
        raise HTTPException(404, "Versi tidak ditemukan.")
    return dict(row)


def update_task(eid, status, progress=0, error=None):
    with db(True) as con:
        con.execute("UPDATE exports SET status=?, progress=?, error=? WHERE id=?",
                    (status, progress, error, eid))
        if status == "succeeded":
            con.execute("UPDATE clips SET active=?,parent=? WHERE (id,version)="
                        "(SELECT clip,version FROM exports WHERE id=?)", (eid, eid, eid))


def restore(clip, eid, version):
    if eid == "original":
        data = clip["original"]
    else:
        row = task(clip["id"], eid)
        if row["status"] != "succeeded":
            raise HTTPException(409, "Versi belum siap.")
        data = row["snapshot"]
    return save(clip, version, Draft.model_validate_json(data), eid)
