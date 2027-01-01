"""Immutable, clip-scoped media. No paths or remote media locators in recipes."""
import hashlib
import importlib.util
import json
import math
import os
import re
import subprocess
from functools import lru_cache
from pathlib import Path

from clipping import hook_core
from . import render, store

AUDIO_INPUT = ["-protocol_whitelist","file","-format_whitelist","wav,mp3,flac,aac,ogg,mov,matroska,webm,mpegts"]
MOODS = ("chill","upbeat","sad","epic","suspense")
LIMIT = 2 * 1024**3


def _shared(name):
    # These dependency-free helpers live behind the heavyweight clipping.studio facade.
    path = Path(hook_core.__file__).parent / "studio" / (name+".py")
    spec = importlib.util.spec_from_file_location("editor_"+name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bgm = _shared("audio_bgm")


def directory(cid):
    return store.clip_dir(cid) / "assets"


def audio_probe(path):
    try:
        result = subprocess.check_output(["ffprobe","-v","error",*AUDIO_INPUT,
            "-select_streams","a:0","-show_streams","-show_format","-of","json",str(path)], timeout=15)
        data = json.loads(result)
        stream = data["streams"][0]
        seconds = float(stream.get("duration") or data["format"]["duration"])
        if not math.isfinite(seconds) or not .01 <= seconds <= 86400:
            raise ValueError
        return dict(duration=round(seconds*1000),audio=stream["codec_name"])
    except (ValueError, TypeError, IndexError, KeyError, subprocess.SubprocessError) as exc:
        raise ValueError("Audio tidak dapat dibaca. Gunakan WAV, MP3, M4A, Ogg atau FLAC lokal.") from exc


def save(cid, file, name, kind):
    folder = directory(cid)
    folder.mkdir(exist_ok=True)
    key = store.uid()
    path = folder / key
    try:
        with path.open("xb") as out:
            while chunk := file.read(1024*1024):
                if out.tell()+len(chunk) > LIMIT:
                    raise ValueError("Batas berkas 2 GB.")
                out.write(chunk)
        meta = render.probe(path) if kind == "video" else audio_probe(path)
        asset = dict(id=key,name=Path(name or kind).name[:160],kind=kind,hash=render.fingerprint(path),
                     duration=meta["duration"],audio=bool(meta["audio"]))
        temp = folder / (key+".tmp")
        temp.write_text(json.dumps(asset),encoding="utf-8")
        os.replace(temp,folder/(key+".json"))
        return dict(asset,available=True)
    except Exception:
        path.unlink(missing_ok=True)
        raise


def capture(cid, path, kind):
    path = Path(path)
    render.require_space(store.clip_dir(cid),path.stat().st_size)
    with path.open("rb") as stream:
        return save(cid,stream,path.name,kind)


@lru_cache(maxsize=128)
def _hash(path, size, modified):
    return render.fingerprint(path)


def lookup(cid, key, kind=None, required=True):
    folder = directory(cid)
    if not re.fullmatch("[a-f0-9]{32}",key):
        raise ValueError("ID aset tidak sah.")
    path, meta = folder/key, folder/(key+".json")
    try:
        if path.is_symlink() or meta.is_symlink() or folder.is_symlink():
            raise ValueError
        record = json.loads(meta.read_text(encoding="utf-8"))
        if record["id"] != key or (kind and record["kind"] != kind):
            raise ValueError
        stat = path.stat() if path.is_file() else None
        valid = bool(stat and _hash(path,stat.st_size,stat.st_mtime_ns) == record["hash"])
        if required and not valid:
            raise ValueError
        return path, dict(record,available=valid)
    except (OSError, KeyError, ValueError) as exc:
        raise ValueError("Aset lokal hilang atau berubah. Ganti atau hapus dari komposisi.") from exc


def tracks():
    folder = Path(os.getenv("OSC_BGM_DIR", Path(hook_core.__file__).parents[1]/"assets"/"bgm"))
    for mood in MOODS:
        base = folder/mood
        if base.is_symlink() or not base.is_dir():
            continue
        try:
            candidates = sorted(base.iterdir())
        except OSError:
            continue
        for path in candidates:
            if path.suffix.lower()==".mp3" and path.is_file() and not path.is_symlink():
                key = hashlib.sha256((mood+"/"+path.name).encode()).hexdigest()
                yield path,dict(id=key,mood=mood,name=path.name)


def catalog(cid):
    assets = []
    for file in sorted(directory(cid).glob("*.json")):
        try:
            assets.append(lookup(cid,file.stem,required=False)[1])
        except ValueError:
            continue
    return dict(assets=assets, tracks=[t for _,t in tracks()])


def select(cid, mood, track):
    available = dict(tracks())
    if track:
        choice = next((p for p,item in available.items() if item["id"] == track),None)
    elif mood in MOODS and available:
        root = next(iter(available)).parent.parent
        file = bgm.get_local_bgm_file(mood,root) or bgm.get_local_bgm_file("chill",root)
        choice = Path(file) if file else None
    else:
        choice = None
    if choice not in available:
        raise ValueError("Koleksi kosong. Unggah musik lokal atau pilih suasana lain.")
    fingerprint = render.fingerprint(choice)
    for item in catalog(cid)["assets"]:
        if item["available"] and item["kind"] == "audio" and item["hash"] == fingerprint:
            return item
    return capture(cid,choice,"audio")
