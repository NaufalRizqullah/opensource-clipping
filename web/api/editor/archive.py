"""Backup utility for stopped Docker volumes, invoked only by the package operator."""
import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import tarfile
from contextlib import closing
from pathlib import Path, PurePosixPath

VOLUMES = ("uploads", "outputs", "editor", "fonts")


def validate_library(root):
    database = root / "editor/editor.sqlite3"
    if not database.is_file() or database.is_symlink():
        raise ValueError("Indeks editor tidak tersedia.")
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("PRAGMA user_version").fetchone()[0] != 1:
            raise ValueError("Versi database tidak didukung.")
        if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("Indeks editor rusak.")
        if db.execute("SELECT 1 FROM exports WHERE status IN ('queued','running','verifying') LIMIT 1").fetchone():
            raise ValueError("Ekspor belum selesai. Jalankan kembali editor sebelum mencadangkan.")
        count = db.execute("SELECT count(*) FROM clips").fetchone()[0]
    jobs = root / "outputs/jobs.json"
    if count or jobs.exists():
        if not jobs.is_file() or jobs.is_symlink() or not isinstance(json.loads(jobs.read_text("utf-8")), dict):
            raise ValueError("Daftar job tidak lengkap.")
    return count


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def backup(root, folder):
    count = validate_library(root)
    if any(folder.iterdir()):
        raise ValueError("Gunakan direktori cadangan baru.")
    result = {"format": 1, "schema": 1, "release": os.getenv("OSC_EDITOR_RELEASE"), "clips": count, "volumes": {}}
    for name in VOLUMES:
        source = root / name
        if not source.is_dir() or source.is_symlink():
            raise ValueError("Volume tidak tersedia.")
        archive = folder / (name + ".tar")
        # Several clips can point to the same physical inode. Store regular files only.
        with tarfile.open(archive, "x", dereference=True) as out:
            def add(path):
                if path.is_symlink() or not (path.is_dir() or path.is_file()):
                    raise ValueError("Volume memuat tautan atau berkas khusus.")
                out.add(path, arcname=path.relative_to(source).as_posix(), recursive=False)
                if path.is_dir():
                    for child in path.iterdir():
                        add(child)
            for item in source.iterdir():
                add(item)
        result["volumes"][name] = checksum(archive)
    # The manifest is written last. An interrupted backup is never accepted.
    with (folder / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    return count


def files(archive):
    for entry in archive:
        path = PurePosixPath(entry.name)
        if (not path.parts or path.is_absolute() or ".." in path.parts or "\\" in entry.name
                or not (entry.isfile() or entry.isdir())):
            raise ValueError("Entri arsip tidak didukung.")
        yield entry, path


def verify(folder):
    metadata = folder / "manifest.json"
    if metadata.is_symlink() or not metadata.is_file():
        raise ValueError("Manifest cadangan tidak tersedia.")
    report = json.loads(metadata.read_text("utf-8"))
    if report.get("format") != 1 or report.get("schema") != 1 or set(report["volumes"]) != set(VOLUMES):
        raise ValueError("Format cadangan tidak didukung.")
    for name in VOLUMES:
        path = folder / (name + ".tar")
        if path.is_symlink() or not path.is_file() or checksum(path) != report["volumes"][name]:
            raise ValueError(f"Periksa checksum volume {name}.")
        with tarfile.open(path, "r:") as archive:
            for _ in files(archive):
                pass
    return report["clips"]


def restore(root, folder):
    if any((root / name).is_symlink() or any((root / name).iterdir()) for name in VOLUMES):
        raise ValueError("Pemulihan memerlukan empat volume kosong.")
    expected = verify(folder)
    for name in VOLUMES:
        with tarfile.open(folder / (name + ".tar"), "r:") as archive:
            for entry, path in files(archive):
                target = root / name / path
                if entry.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.extractfile(entry) as source, target.open("xb") as output:
                        shutil.copyfileobj(source, output, 1024 * 1024)
    if validate_library(root) != expected:
        raise ValueError("Jumlah klip berbeda dari manifest.")
    return expected


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("backup", "verify", "restore"))
    action = parser.parse_args().operation
    root, folder = Path("/library"), Path("/archive")
    try:
        count = verify(folder) if action == "verify" else {"backup": backup, "restore": restore}[action](root, folder)
    except (KeyError, ValueError, OSError, sqlite3.Error, tarfile.TarError) as error:
        raise SystemExit(f"Gagal {action} — {error}") from None
    print(f"{action} OK — {count} klip, 4 volume")
