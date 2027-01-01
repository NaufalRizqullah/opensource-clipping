"""One 30 fps program clock shared by the web mixer, captions, proxy and export."""
from contextlib import closing
from uuid import uuid4

from clipping import broll_core, gaming_split, hook_core, voiceover_core
from . import library, store, timeline as tl
from .captions import Composition, Draft, Level, Word
from .framing import oriented


def opening(clip, comp, *, previous=False):
    info = clip["info"]
    parts = info["parts"]
    sections = []
    cursor = 0

    def add(identity, kind, first, count, master=None):
        nonlocal cursor
        if count > 0:
            sections.append(dict(id=identity,kind=kind,first=first,count=count,offset=cursor,master=master))
            cursor += count

    choice = comp.opening
    if choice.mode == "original":
        for i, p in enumerate(parts):
            if p["kind"] in ("voiceover","main"):
                break
            start = tl.frame(p["offset"])
            add(p["id"],p["kind"],tl.frame(p["start"]),tl.frame(parts[i+1]["offset"])-start,start)
    elif choice.clips:
        if not previous and not tl.source(clip)[0]:
            raise ValueError("Hubungkan sumber untuk menyusun hook.")
        spans = hook_core.intro_spans([dict(start=c.first/30,end=c.stop/30) for c in choice.clips],
            flash_frames=choice.frames if choice.transition!="none" else 0,
            source_end=float("inf") if previous else tl.describe(clip)["frames"]/30)
        for c,span in zip(choice.clips,spans):
            add("hook-"+c.id,"hook_v2" if choice.mode=="v2" else "hook",c.first,span.frames)
            add("fx-"+c.id,choice.transition,0,span.flash_frames)
    if comp.voice == "original":
        original = next((p for p in parts if p["kind"]=="voiceover"),None)
        if original:
            start = tl.frame(original["offset"])
            add(original["id"],"voiceover",0,tl.intro(info)-start,start)
    elif comp.voice != "off":
        if previous:
            count = comp.intro-cursor
        else:
            _, meta = library.lookup(clip["id"],comp.voice,"audio")
            count = voiceover_core.studio_frames(meta["duration"]/1000,())
        add("voice-"+comp.voice,"voiceover",0,count)
    return sections, cursor


def source_layout(info, meta):
    # When removing a baked overlay, rebuild from the clean source, never from those pixels.
    layout = info.get("layout") or {}
    roi = layout.get("facecam_roi")
    if roi and not isinstance(roi,(list,tuple)):
        raise ValueError("Koordinat kamera tidak tersedia. Pilih bingkai manual.")
    return gaming_split.plan(oriented(meta),(info["width"],info["height"]),roi,
        layout.get("top_ratio",.35),layout.get("game_crop","1:1"),
        fit_camera=layout.get("requested_roi")=="auto",auto_height=layout.get("auto_facecam_height",False))


def placements(layer, sequence, intro, total):
    """Advance footage through retained speech only. Absolute anchors never follow cuts."""
    span = broll_core.Placement(layer.first,layer.stop)
    if layer.anchor != "source":
        span = span.shifted(intro if layer.anchor=="body" else 0)
        return [(span.first,min(total,span.stop)-span.first,0)] if span.first < total else []
    # Count each retained source frame once, independent of playback order.
    # A duplicate (including a partial overlap) must replay the same footage.
    intervals = [(max(span.first,c.first),min(span.stop,c.stop)) for c in sequence]
    offsets = {}
    elapsed, last = 0, span.first
    for a,b in sorted(intervals):
        if b <= a:
            continue
        offsets[a] = elapsed - max(0,last-a)
        elapsed += max(0,b-max(last,a))
        last = max(last,b)
    cursor, result = intro, []
    for cut,(a,b) in zip(sequence,intervals):
        if b>a:
            result.append((cursor+a-cut.first,b-a,offsets[a]))
        cursor += cut.stop-cut.first
    return result


def plan(clip, cuts, framing, comp):
    from .media import Piece
    raw = clip["info"]
    sequence = cuts or tl.baseline(raw)
    if not sequence:
        raise ValueError("Tidak ada susunan sumber.")
    head, intro = opening(clip,comp)
    if intro != comp.intro:
        raise ValueError("Terapkan pembuka sebelum menyimpan perubahan waktu.")
    remix = bool(raw.get("bgm")) and comp.music!="original"
    if raw.get("final_mix") and comp.music!="original":
        raise ValueError("Hanya campuran akhir tersedia. Musik tidak dapat dipisahkan.")
    locked = bool(raw.get("bgm") or raw.get("final_mix")) and not remix
    rebuild = bool(raw.get("overlays")) and comp.overlays is not None
    if locked and (comp.voice!="original" or comp.narration!=Level() or comp.opening.mode!="original"):
        raise ValueError("Pilih suara sumber atau lagu terpisah sebelum mengubah pembuka pada master campuran.")
    base = {**raw}
    if rebuild:
        base["overlays"] = []
    if remix:
        base["bgm"] = None
    info = dict(tl.program_info(dict(clip,info=base),cuts,framing))
    source, meta = tl.source(clip)
    if (remix or rebuild) and not source:
        raise ValueError("Sumber sebelum mixing tidak tersedia. Pertahankan master asli.")
    original = tl.intro(raw)
    frames = tl.frame(info["duration"])-original+intro
    if not 0 < frames <= 2592000:
        raise ValueError("Durasi program di luar batas.")
    layouts = info.get("layouts",{})
    paths = {}
    inserts = []
    cid = clip["id"]

    def asset(key,kind):
        path, data = library.lookup(cid,key,kind)
        paths[key] = path
        return data

    if comp.music not in ("off","original"):
        if comp.music_offset >= asset(comp.music,"audio")["duration"]:
            raise ValueError("Titik masuk musik melewati akhir lagu.")
    layers = comp.overlays or []
    if len({item.id for item in layers}) != len(layers):
        raise ValueError("ID sisipan ganda.")
    for item in layers:
        data = asset(item.asset,"video")
        available = tl.frame(data["duration"])
        intervals = placements(item,sequence,intro,frames)
        length = max((skip+n for _,n,skip in intervals), default=0)
        for pos,n,skip in intervals:
            if item.offset+skip+n > available:
                raise ValueError("Durasi sisipan melebihi footage. Pangkas rentang atau ganti video.")
            inserts.append(dict(asset=item.asset,start=pos,count=n,skip=skip,offset=item.offset+skip,
                                length=length,sound=data["audio"] and not item.muted))
    if len(inserts)>96:
        raise ValueError("Terlalu banyak perpotongan B-roll. Kurangi rentang sisipan.")

    pieces, starts, tops = [], [], []
    cursor = 0
    voice = None
    saved_top = raw.get("seam") or 0
    if saved_top and framing:
        scale = min(info["width"]/raw["width"],info["height"]/raw["height"])
        saved_top = round((info["height"]-raw["height"]*scale)/2+saved_top*scale)

    def append(kind,start,count,mix,audio_start,layout=None,top=None):
        nonlocal cursor
        if count<=0:
            return
        if ((mix=="source" and not (meta or {}).get("audio")) or (mix=="master" and not raw.get("audio"))):
            mix = None
        starts.append(cursor)
        tops.append(layout.top if layout else (saved_top if top is None else top))
        pieces.append(Piece(kind,start,count,mix,audio_start,layout))
        cursor += count

    for p in head:
        kind, pos, n, old = p["kind"], p["first"], p["count"], p["master"]
        if kind=="voiceover":
            voice = (cursor,n)
            if old is None:
                asset(comp.voice,"audio")
                append("hold",original,n,comp.voice,0,top=0)
            elif remix and raw.get("voice_asset"):
                asset(raw["voice_asset"],"audio")
                append("master",old,n,raw["voice_asset"],0,top=0)
            elif remix:
                raise ValueError("Narasi terpisah hilang. Ganti atau nonaktifkan narasi.")
            else:
                append("master",old,n,"master",old,top=0)
        elif kind in ("flash","glitch"):
            if old is not None:
                append("master",old,n,"master",old,top=0)
            else:
                append(kind,0,n,None,0,top=0)
        else:
            match = next((c for c in sequence if c.first<=pos<c.stop),sequence[0])
            layout = layouts.get(match.id)
            custom = old is not None and raw.get("custom_hook")
            if old is not None and (not layout or custom):
                append("master",old,n,"master",old)
            else:
                append("source",pos,n,"source",pos,layout or source_layout(info,meta))
    for cut in sequence:
        pos = cut.first
        for kind,start,n in tl.pieces(raw,[cut],include_intro=False):
            layout = layouts.get(cut.id)
            if rebuild and layout is None:
                layout = source_layout(info,meta)
            if kind=="source" and not layout:
                layout = gaming_split.plan(oriented(meta),(info["width"],info["height"]),None,.35,"1:1")
            append("source" if layout else kind,pos if layout else start,n,
                   "source" if remix else kind,pos if remix else start,layout)
            pos += n
    # Generated masters may contain a fractional final frame beyond the last source span.
    if cursor != frames:
        last = pieces[-1]
        if last.count+frames-cursor<1:
            raise ValueError("Durasi susunan tidak konsisten.")
        pieces[-1] = last._replace(count=last.count+frames-cursor)
    if any(p.kind=="source" or p.audio=="source" for p in pieces) and not source:
        raise ValueError("Video sumber tidak tersedia.")
    if source:
        paths["source"] = source
    paths["master"] = store.clip_dir(cid)/"master.mp4"
    return dict(info, duration=tl.millis(frames),audio="aac",joins=[tl.millis(v) for v in starts[1:]],
                panel_tops=tops,seam=tops[0],pieces=pieces,starts=starts,voice=None if locked else voice,paths=paths,
                inserts=inserts,frames=frames,head=head)


def revise(clip,draft,comp,link=False):
    """Only this explicit operation reprojects the intro and copies corrections."""
    old = draft.composition or Composition(intro=tl.intro(clip["info"]))
    before, was = opening(clip,old,previous=True)
    sections, now = opening(clip,comp)
    comp = comp.model_copy(update={"intro":now})
    info = plan(clip,draft.cuts,draft.framing,comp)
    if before == sections and not link and comp.script == old.script:
        return draft.model_copy(update={"composition":comp}).validate_time(info["duration"])
    delta = tl.millis(now)-tl.millis(was)
    body = [w.model_copy(update={"start":max(w.start,tl.millis(was))+delta,
                               "end":min(w.end+delta,info["duration"])})
            for w in draft.words if w.end>tl.millis(was)]
    sequence = draft.cuts or tl.baseline(clip["info"])
    replacements = {}
    if link:
        for cut,offset in tl.offsets(clip["info"],sequence,now):
            begin = tl.millis(offset)
            end = tl.millis(offset+cut.stop-cut.first)
            for word in body:
                if begin <= word.start < end:
                    key = tl.millis(cut.first)+word.start-begin
                    replacements.setdefault(key,word.text)
                    word.text = replacements[key]

    result = []
    seen = {w.id for w in body}
    for p in sections:
        if p["kind"] in ("flash","glitch"):
            continue
        first, stop = tl.millis(p["offset"]),tl.millis(p["offset"]+p["count"])
        prev = next((q for q in before if all(q[k]==p[k] for k in ("id","first","count","kind"))),None)
        voice = p["kind"]=="voiceover"
        if prev and not (voice and comp.script!=old.script):
            a = tl.millis(prev["offset"])
            b = tl.millis(prev["offset"]+prev["count"])
            tokens = [w for w in draft.words if a<=w.start<b]
        elif p["master"] is not None:
            a = tl.millis(p["master"])
            b = tl.millis(p["master"]+p["count"])
            tokens = [w for w in Draft.model_validate_json(clip["original"]).words if a<=w.start<b]
        elif voice:
            a = 0
            text = comp.script.split()
            tokens = [Word(text=t,start=i*(stop-first)//len(text),end=(i+1)*(stop-first)//len(text),
                           group=p["id"],estimated=True) for i,t in enumerate(text)]
        else:
            a = tl.millis(p["first"])
            with closing(tl.index(clip)) as db:
                tokens = tl.words(db,a,tl.millis(p["first"]+p["count"]))
        for w in tokens:
            left = max(first,first+w.start-a,result[-1].end if result else 0)
            right = min(stop,first+w.end-a)
            if left<right:
                text = replacements.get(tl.millis(p["first"])+left-first,w.text) if not voice else w.text
                identity = w.id if prev and w.id not in seen else uuid4().hex
                seen.add(identity)
                result.append(w.model_copy(update=dict(start=left,end=right,text=text,
                                     id=identity)))
    return Draft(**{**draft.model_dump(),"words":result+body,"composition":comp}).validate_time(info["duration"])
