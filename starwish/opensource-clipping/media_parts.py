"""Byte-for-byte transfer of a private tool's MP4 to the workspace."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

PART_BYTES = 32 * 1024 * 1024
BLOCK = 1024 * 1024


def part_path(directory, video_id, index):
    return directory / f"{video_id}.{index:04d}.part"


def save_manifest(directory, video_id, sizes, digest):
    if not sizes:
        raise ValueError("The tool produced an empty MP4.")
    manifest = {"version": 1, "bytes": sum(sizes), "parts": len(sizes), "sha256": digest.hexdigest()}
    (directory / f"{video_id}.parts.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def split_stream(stream, directory, video_id, *, open_part=None):
    if open_part is None:
        def open_part(index):
            return part_path(directory, video_id, index).open("xb")
    digest = hashlib.sha256()
    sizes = []
    while block := stream.read(BLOCK):
        size = 0
        with open_part(len(sizes)) as output:
            while block:
                output.write(block)
                digest.update(block)
                size += len(block)
                if size == PART_BYTES:
                    break
                block = stream.read(min(BLOCK, PART_BYTES - size))
        sizes.append(size)
    return save_manifest(directory, video_id, sizes, digest)


def split_file(path, directory, video_id):
    # Release the input blocks before allocating each output part on the same device.
    with path.open("r+b") as src:
        digest = hashlib.sha256()
        for block in iter(lambda: src.read(BLOCK), b""):
            digest.update(block)
        end = src.tell()
        sizes = []
        while end:
            index = (end - 1) // PART_BYTES
            start = index * PART_BYTES
            src.seek(start)
            data = src.read(end - start)
            if len(data) != end - start:
                raise OSError("Staged video changed during splitting.")
            src.truncate(start)
            with part_path(directory, video_id, index).open("xb") as output:
                output.write(data)
            sizes.append(len(data))
            end = start
    return save_manifest(directory, video_id, sizes, digest)


def join_parts(manifest_path, video_id, destination):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    size, count, expected = (manifest.get(k) for k in ("bytes", "parts", "sha256"))
    if (manifest.get("version") != 1 or type(size) is not int or size <= 0
            or type(count) is not int or not 1 <= count <= 10000
            or count != (size + PART_BYTES - 1) // PART_BYTES
            or not isinstance(expected, str) or not re.fullmatch("[0-9a-f]{64}", expected)):
        raise ValueError("Invalid MP4 parts manifest.")
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        with temp_path.open("wb") as out:
            for index in range(count):
                p = part_path(manifest_path.parent, video_id, index)
                if p.is_symlink() or not p.is_file() or p.stat().st_size != min(PART_BYTES, size - index * PART_BYTES):
                    raise ValueError(f"Missing or incomplete MP4 part {index + 1}/{count}.")
                with p.open("rb") as src:
                    shutil.copyfileobj(src, out, BLOCK)
        digest = hashlib.sha256()
        with temp_path.open("rb") as assembled:
            for block in iter(lambda: assembled.read(BLOCK), b""):
                digest.update(block)
            if assembled.tell() != size or digest.hexdigest() != expected:
                raise ValueError("The assembled MP4 size or SHA-256 differs from the tool.")
        os.replace(temp_path, destination)
        print(f"WORKSPACE_MP4_VERIFIED parts={count} bytes={size} sha256={expected}", flush=True)
    finally:
        temp_path.unlink(missing_ok=True)
