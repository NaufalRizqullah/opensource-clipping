"""Decision lists for the web editor. No providers, detectors or changes to the source."""
from __future__ import annotations

import json
import sqlite3
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

from clipping import trim_core
from .. import store as jobs
from ..config_adapter import resolve_upload_path
from . import render, store
from .captions import Cut, Draft, Word

FPS = trim_core.FPS


def frame(ms):
    return (ms * FPS + 500) // 1000


def millis(frames):
    return (frames * 1000 + FPS//2) // FPS


def source_dir(clip):
    return store.root() / "sources" / clip["generation"]


@lru_cache(maxsize=32)
def _verified(path, size, modified, expected):
    return render.fingerprint(path) == expected, render.probe(path)


def source(clip):
    """Resolve only private generation files or the job's own immutable upload."""
    info = clip["info"]
    meta = info.get("source_media")
    path = source_dir(clip) / "source.media"
    if not path.exists():
        job = jobs.get_job(clip["job"]) or {}
        if job.get("source") == "local" and job.get("upload_filename"):
            path = Path(resolve_upload_path(job["upload_filename"]))
    if not info.get("source_hash") or not path.is_file() or path.is_symlink():
        return None, meta
    try:
        stat = path.stat()
        matches, actual = _verified(path, stat.st_size, stat.st_mtime_ns, info["source_hash"])
        return (path, actual) if matches else (None, meta)
    except (OSError, ValueError):
        return None, meta


def main_parts(info):
    return [p for p in info.get("parts", []) if p["kind"] == "main"]


def baseline(info):
    parts = main_parts(info)
    cuts = []
    for i, p in enumerate(parts):
        start = frame(p["start"])
        # Anchor to decoded program frames, including the last partial source frame.
        next_ms = parts[i+1]["offset"] if i+1 < len(parts) else info["duration"]
        length = max(1, frame(next_ms)-frame(p["offset"]))
        length = min(length, max(1, frame(p["end"])-start))
        cuts.append(Cut(id=p["id"], first=start, stop=start+length))
    return cuts


def intro(info):
    parts = main_parts(info)
    return frame(parts[0]["offset"]) if parts else 0


def offsets(info, cuts, head=None):
    cursor = intro(info) if head is None else head
    for cut in cuts:
        yield cut, cursor
        cursor += cut.stop-cut.first


def bounds(info):
    return max((c.stop for c in baseline(info)), default=0)


def describe(clip):
    info = clip["info"]
    path, metadata = source(clip)
    metadata = metadata or {}
    frames = max(bounds(info), trim_core.frame_count(metadata["duration"]/1000) if metadata else 0)
    direct = (metadata.get("codec") == "h264" and metadata.get("audio") in (None, "aac")
              and metadata.get("pixel_format") in ("yuv420p", "yuvj420p")
              and "mov" in metadata.get("container", ""))
    return dict(available=bool(path), relink=bool(info.get("source_hash")), frames=frames, direct=direct, media=metadata,
                baseline=baseline(info), intro=intro(info), fps=FPS)


def pieces(info, cuts, include_intro=True):
    """Partition on original master boundaries, preserving repeated and reverse selections."""
    originals = [(cut, frame(p["offset"])) for cut, p in zip(baseline(info), main_parts(info))]
    if include_intro and intro(info):
        yield "master", 0, intro(info)
    for cut in cuts:
        cursor = cut.first
        for existing, offset in originals:
            if cursor >= cut.stop:
                break
            if existing.stop <= cursor or existing.first >= cut.stop:
                continue
            if cursor < existing.first:
                yield "source", cursor, existing.first - cursor
                cursor = existing.first
            stop = min(cut.stop, existing.stop)
            yield "master", offset+cursor-existing.first, stop-cursor
            cursor = stop
        if cursor < cut.stop:
            yield "source", cursor, cut.stop-cursor


def duration_of(info, cuts):
    if not cuts:
        return info["duration"]
    return millis(intro(info)+sum(c.stop-c.first for c in cuts))


def _cut_info(clip, cuts):
    info = clip["info"]
    if not cuts:
        return info
    if len({c.id for c in cuts}) != len(cuts) or not main_parts(info):
        raise ValueError("ID bagian ganda atau peta waktu tidak tersedia.")
    duration = intro(info) + sum(c.stop-c.first for c in cuts)
    if duration > 86400*FPS:
        raise ValueError("Durasi hasil melebihi 24 jam.")
    outside = any(kind == "source" for kind, _, _ in pieces(info, cuts))
    if outside:
        meta = describe(clip)
        if not meta["available"]:
            raise ValueError("Sumber hilang atau berubah. Gunakan rentang yang tersedia di master.")
        if any(c.stop > meta["frames"] for c in cuts):
            raise ValueError("Batas potong melewati akhir sumber.")
        if (info.get("overlays") or info.get("bgm") or info.get("split") or info.get("seam")
                or info.get("camera_switch")):
            raise ValueError("Bagian baru memerlukan aset atau tata letak terpisah. Gunakan potongan dalam master.")
    # Validate ordered selections using the existing engine. Arbitrary orders never go through it.
    monotone = all(a.stop <= b.first for a,b in zip(cuts, cuts[1:]))
    if len(cuts) > 1 and monotone:
        spans = trim_core.segment_frames([dict(start_time=c.first/FPS, end_time=c.stop/FPS)
                                          for c in cuts], cuts[0].first/FPS, cuts[-1].stop/FPS)
        if sum(b-a for a,b in spans) != duration-intro(info):
            raise ValueError("Batas frame tidak konsisten.")
    if not monotone and (info.get("bgm") or info.get("overlays")):
        raise ValueError("Susunan ini memerlukan musik atau overlay terpisah. Master hanya mendukung urutan asli.")
    seams = [millis(pos) for _,pos in offsets(info,cuts)]
    return {**info, "duration":duration_of(info,cuts), "joins":seams}


def program_info(clip, cuts, framing=None, composition=None):
    if composition:
        from .arrange import plan
        return plan(clip,cuts,framing,composition)
    info = _cut_info(clip, cuts)
    if not framing:
        return info
    path, meta = source(clip)
    if not path:
        raise ValueError("Sumber hilang atau berubah. Hubungkan video asli atau pulihkan bingkai asli.")
    if info.get("overlays"):
        raise ValueError("Overlay sudah menyatu dengan master. Pulihkan bingkai asli untuk mempertahankannya.")
    sequence = cuts or baseline(info)
    (width, height), layouts = framing.resolve(meta, sequence)
    # A layout entry applies to one range on the program clock. Hook footage
    # uses the view of its first matching occurrence. Inserts keep their master.
    shots = []
    for p in info["parts"]:
        if p["kind"] == "main":
            break
        start = frame(p["start"])
        shared = (p["kind"] in ("hook", "hook_v2") and
                  not info.get("custom_hook", p["kind"] == "hook" and not p.get("caption", True)))
        match = next((c for c in sequence if c.first <= start < c.stop), sequence[0])
        shots.append((frame(p["offset"]), start, layouts[match.id] if shared else None))
    shots.extend((pos, cut.first, layouts[cut.id]) for cut, pos in offsets(info, sequence))
    if shots[0][0] != 0:
        raise ValueError("Peta waktu intro tidak tersedia.")
    scale = min(width/info["width"], height/info["height"])
    original_top = info.get("seam") or 0
    if original_top:
        original_top = round((height-info["height"]*scale)/2 + original_top*scale)
    tops = [layout.top if layout is not None else original_top for _, _, layout in shots]
    return {**info, "width": width, "height": height, "shots": shots, "layouts": layouts,
            "joins": [millis(pos) for pos, _, _ in shots[1:]], "panel_tops": tops, "seam": tops[0]}


def _records(clip):
    path = source_dir(clip) / "words.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))["words"]
    # v1 imports kept only the selected SRT cues. Never project later edits onto the source.
    original = Draft.model_validate_json(clip["original"])
    parts = main_parts(clip["info"])
    if len(parts) != 1:
        return []
    offset = parts[0]["start"]-parts[0]["offset"]
    return [dict(w.model_dump(), start=w.start+offset, end=w.end+offset) for w in original.words
            if w.start >= parts[0]["offset"]]


def index(clip):
    folder = source_dir(clip)
    folder.mkdir(exist_ok=True)
    db = sqlite3.connect(folder / "transcript.sqlite3", timeout=20)
    db.row_factory = sqlite3.Row
    try:
        if not db.execute("PRAGMA user_version").fetchone()[0]:
            with db:
                db.execute("BEGIN IMMEDIATE")
                if not db.execute("PRAGMA user_version").fetchone()[0]:
                    db.execute("CREATE TABLE words(id TEXT, text TEXT, normalized TEXT, start INT, end INT, cue TEXT, estimated INT)")
                    db.executemany("INSERT INTO words VALUES(?,?,?,?,?,?,?)",
                                   ((w["id"],w["text"],w["text"].casefold(),w["start"],w["end"],
                                     w["group"],int(w["estimated"])) for w in _records(clip)))
                    db.execute("CREATE INDEX clock ON words(start)")
                    db.execute("PRAGMA user_version=1")
        return db
    except Exception:
        db.close()
        raise


def words(db, start, stop, query="", offset=0, limit=6001):
    sql = ('SELECT id,text,start,end,cue AS "group",estimated FROM words WHERE start < ? AND end > ? '
           'AND instr(normalized, ?) > 0 ORDER BY start LIMIT ? OFFSET ?')
    return [Word(**dict(r,estimated=bool(r["estimated"]))) for r in
            db.execute(sql,(stop,start,query.casefold(),limit,offset))]


def retime(clip, draft, cuts, copies):
    """Keep per-occurrence spelling and deletions. Only newly exposed ranges read source words."""
    info = clip["info"]
    # A lost source must not prevent recovery by trimming the draft back into the master.
    head_frames = draft.composition.intro if draft.composition else intro(info)
    draft.validate_time(duration_of(info,draft.cuts)+millis(head_frames)-millis(intro(info))+1)
    framing = draft.framing.recut(cuts, copies) if draft.framing else None
    duration = program_info(clip, cuts, framing, draft.composition)["duration"]
    old = {c.id:(c, pos) for c,pos in offsets(info, draft.cuts or baseline(info),head_frames)}
    head = millis(head_frames)
    result = [w.model_copy(update={"end":min(head,w.end)}) for w in draft.words if w.start < head]
    seen = {w.id for w in result}
    reserved = {w.id for w in draft.words}
    previous_tail = None
    db = index(clip)
    try:
        for cut, pos in offsets(info, cuts,head_frames):
            parent = copies.get(cut.id,cut.id)
            a, b = millis(cut.first), millis(cut.stop)
            begin, finish = millis(pos), millis(pos+cut.stop-cut.first)
            intervals = []
            if parent in old:
                prev, anchor = old[parent]
                left = millis(prev.first)
                right = millis(prev.stop)
                delta = left-millis(anchor)
                if a < left:
                    intervals.append((a,min(b,left),None,0))
                if max(a,left) < min(b,right):
                    intervals.append((max(a,left),min(b,right),draft.words,delta))
                if right < b:
                    intervals.append((max(a,right),b,None,0))
            else:
                intervals.append((a,b,None,0))
            for left,right,items,delta in intervals:
                if items is None:
                    items = words(db,left,right)
                for word in items:
                    start = max(left, word.start+delta)
                    stop = min(right, word.end+delta)
                    if stop <= start:
                        continue
                    t0 = max(result[-1].end if result else 0, begin+start-a)
                    t1 = min(finish,begin+stop-a)
                    if t0 >= t1:
                        continue
                    if previous_tail == (word.id,start) and result[-1].end == t0:
                        result[-1] = result[-1].model_copy(update={"end":t1})
                    else:
                        keep = (word.id not in seen and cut.id == parent
                                and (items is draft.words or word.id not in reserved))
                        identity = word.id if keep else uuid4().hex
                        seen.add(identity)
                        result.append(word.model_copy(update=dict(id=identity,start=t0,end=t1)))
                    previous_tail = (word.id,stop)
    finally:
        db.close()
    return Draft(style=draft.style, words=result, cuts=cuts, framing=framing, headline=draft.headline,
                 composition=draft.composition).validate_time(duration)
