"""CPU-only source navigation, multiresolution peaks and frame-accurate program assembly."""
import hashlib
import json
import os
import struct
import subprocess
from contextlib import ExitStack

from . import render, store, timeline


def require_source(clip):
    path, meta = timeline.source(clip)
    if not path:
        raise ValueError("Sumber hilang atau berubah. Potongan di dalam master tetap tersedia.")
    return path, meta


def proxy_path(clip):
    return timeline.source_dir(clip) / "proxy.mp4"


def relink(clip, work, report, upload):
    """Restore a missing source only if the entire upload matches this generation."""
    expected = clip["info"].get("source_hash")
    if not expected or not upload.is_file() or upload.is_symlink():
        raise ValueError("Identitas sumber tidak tersedia.")
    target = timeline.source_dir(clip) / "source.media"
    if target.exists() or target.is_symlink() or timeline.source(clip)[0]:
        raise ValueError("Berkas sumber masih ada. Tidak ada yang ditimpa.")
    render.require_space(work,upload.stat().st_size)
    staged = work / "replacement.media"
    digest = hashlib.sha256()
    with upload.open("rb") as src, staged.open("xb") as dest:
        while chunk := src.read(1024*1024):
            report(0)
            digest.update(chunk)
            dest.write(chunk)
    if digest.hexdigest() != expected:
        raise ValueError("Berkas berbeda dari video sumber awal.")
    target.parent.mkdir(exist_ok=True)
    os.link(staged,target)
    return timeline.describe(clip)


def source_proxy(clip, work, report):
    source, meta = require_source(clip)
    target = proxy_path(clip)
    if not target.exists():
        target.parent.mkdir(exist_ok=True)
        result = work / "source.mp4"
        render.require_space(work, source.stat().st_size)
        render.execute([*render.INPUT, "-i", str(source), "-map", "0:v:0", "-map", "0:a:0?",
                        "-vf", "fps=30,scale=w='min(960,iw)':h='min(960,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1",
                        *render.ENCODE, "-g", "15", "-c:a", "aac", "-ar", "48000", str(result)],
                       work, meta["duration"], report)
        actual = render.verify(result, meta["duration"])
        mapping = dict(source=meta, proxy=actual, source_hash=clip["info"]["source_hash"],
                       origin_pts=meta["start_pts"], time_base=meta["time_base"])
        (target.parent / "proxy.json").write_text(json.dumps(mapping), encoding="utf-8")
        os.replace(result, target)
    return {"ready":True}


# Each 10 ms bucket has two signed 16-bit samples. Every higher level merges four buckets.
PAIR = struct.Struct("<hh")
SAMPLES = struct.Struct("<80h")
LEVELS = [10*4**i for i in range(9)]


def _peaks(source, folder, report):
    with ExitStack() as stack:
        streams = [stack.enter_context((folder / f"{ms}.bin").open("wb")) for ms in LEVELS]
        pending = [[] for _ in streams]

        def emit(level, low, high):
            streams[level].write(PAIR.pack(low, high))
            if level+1 < len(streams):
                group = pending[level]
                group.append((low, high))
                if len(group) == 4:
                    emit(level+1, min(x for x,_ in group), max(y for _,y in group))
                    group.clear()

        args = ["ffmpeg", "-nostdin", "-v", "error", *render.INPUT, "-i", str(source),
                "-map", "0:a:0", "-ac", "1", "-ar", "8000", "-f", "s16le", "-"]
        with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
            try:
                while block := proc.stdout.read(SAMPLES.size*100):
                    report(0)
                    padded = block + bytes((-len(block)) % SAMPLES.size)
                    for bucket in SAMPLES.iter_unpack(padded):
                        emit(0,min(bucket),max(bucket))
                if proc.wait(timeout=10):
                    raise ValueError("Waveform tidak tersedia.")
            finally:
                if proc.poll() is None:
                    proc.kill()
        for level, group in enumerate(pending[:-1]):
            if group:
                emit(level+1, min(x for x,_ in group), max(y for _,y in group))


def peak_window(clip, work, report, start, stop, pixels):
    source, meta = require_source(clip)
    if not meta["audio"]:
        return dict(peaks=[], gaps=[], step=0)
    folder = store.root() / "peaks" / clip["info"]["source_hash"]
    if not folder.exists():
        folder.parent.mkdir(exist_ok=True)
        tmp = work / "peaks"
        tmp.mkdir()
        _peaks(source, tmp, report)
        os.replace(tmp, folder)
    step = next((v for v in LEVELS if (stop-start) <= v*pixels*2), LEVELS[-1])
    peaks = []
    with (folder / f"{step}.bin").open("rb") as file:
        file.seek(start//step * PAIR.size)
        for low,high in PAIR.iter_unpack(file.read(((stop-1)//step-start//step+1)*PAIR.size)):
            peaks.extend((low,high))
    # Only genuine low-amplitude intervals are candidates. Leave two frames on both sides.
    gaps = []
    quiet = None
    with (folder / "10.bin").open("rb") as file:
        i = start//10
        file.seek(i*PAIR.size)
        remaining = (stop+9)//10-i
        while remaining and len(gaps) < 128:
            data = file.read(min(remaining,4096)*PAIR.size)
            if not data:
                break
            for low, high in PAIR.iter_unpack(data):
                if max(abs(low),abs(high)) < 412:
                    if quiet is None:
                        quiet = i
                else:
                    if quiet is not None and i-quiet >= 40 and quiet*10 > start:
                        gaps.append(dict(first=(quiet*3+9)//10+2,stop=i*3//10-2))
                    quiet = None
                i += 1
            remaining -= len(data)//PAIR.size
            report(0)
    return dict(peaks=peaks, gaps=gaps[:128], step=step, start=start//step*step)


def program_key(cuts):
    data = [(cut.first, cut.stop) for cut in cuts]
    return hashlib.sha256(json.dumps(data).encode()).hexdigest()


def program_path(clip, cuts):
    return store.clip_dir(clip["id"]) / "program" / (program_key(cuts)+".mp4")


def _batch(paths, parts, dest, width, height, audio, preview, report, intermediate):
    # A separate input seek per occurrence keeps repeated/backwards decisions independent.
    args, graph, pins = [], [], []
    for i, (kind, start, count) in enumerate(parts):
        args.extend([*render.INPUT, "-threads", "1", "-ss", f"{start/30:.9f}",
                     "-t", f"{count/30+.25:.9f}", "-i", str(paths[kind])])
        graph.append(f"[{i}:v:0]fps=30:start_time=0,tpad=stop_mode=clone:stop_duration=1,"
                     f"trim=end_frame={count},setpts=N/30/TB,"
                     f"scale={width}:{height}:force_original_aspect_ratio=increase,"
                     f"crop={width}:{height},setsar=1,format=yuv420p[v{i}]")
        pins.append(f"[v{i}]")
        if audio:
            graph.append(f"[{i}:a:0]aresample=48000:async=1:first_pts=0,aformat=channel_layouts=stereo,"
                         f"apad,atrim=end_sample={count*1600},asetpts=N/SR/TB[a{i}]")
            pins.append(f"[a{i}]")
    graph.append("".join(pins)+f"concat=n={len(parts)}:v=1:a={int(audio)}[v]"+("[a]" if audio else ""))
    args += ["-filter_complex_threads","2","-filter_complex",";".join(graph),"-map","[v]"]
    if audio:
        args += ["-map","[a]","-c:a","pcm_s16le" if intermediate else "aac"]
    args += [*render.ENCODE,"-r","30"]
    if preview:
        args += ["-g","15","-crf","24","-preset","ultrafast"]
    render.execute([*args,str(dest)],dest.parent,timeline.millis(sum(p[2] for p in parts)),report)


def compose(clip, cuts, dest, preview, report):
    info = timeline.program_info(clip,cuts)
    master = store.clip_dir(clip["id"]) / "master.mp4"
    paths = {"master":master}
    # Only the immutable master clock can locate a late slice of a shortened result.
    parts = list(timeline.pieces(clip["info"], cuts))
    if any(k == "source" for k,_,_ in parts):
        paths["source"] = require_source(clip)[0]
    render.require_space(dest.parent, int(master.stat().st_size*info["duration"]/clip["info"]["duration"]*2))
    width, height = info["width"], info["height"]
    if preview:
        factor = min(1, 854/max(width,height))
        width, height = (max(2,round(n*factor/2)*2) for n in (width,height))
    # Bound open decoders. Use PCM between batches to avoid inserting AAC priming at joins.
    batches = [parts[i:i+8] for i in range(0,len(parts),8)]
    files = []
    for i, batch in enumerate(batches):
        output = dest if len(batches) == 1 else dest.parent / f"piece{i}.mkv"
        report(i*90//len(batches))
        _batch(paths,batch,output,width,height,bool(info["audio"]),preview,
               lambda p: report((i*90+p*9//10)//len(batches)),len(batches)>1)
        files.append(f"file '{output.name}'\nduration {sum(n for _,_,n in batch)/30:.9f}\n")
    if len(batches)>1:
        (dest.parent/"join.txt").write_text("".join(files),encoding="ascii")
        render.execute(["-f","concat","-safe","1","-i","join.txt","-c:v","copy","-c:a","aac",
                        "-movflags","+faststart",str(dest)],dest.parent,info["duration"],lambda p:report(90+p//12))
    actual = render.verify(dest,info["duration"])
    if ((actual["width"],actual["height"]) != (width,height)
            or bool(actual["audio"]) != bool(info["audio"])
            or abs(actual["duration"]-info["duration"]) > 34):
        raise ValueError("Periksa durasi atau stream hasil potongan.")


def proxy(clip, work, report, cuts):
    target = program_path(clip,cuts)
    if not target.is_file():
        target.parent.mkdir(exist_ok=True)
        result = work / "program.mp4"
        compose(clip,cuts,result,True,report)
        report(99)
        os.replace(result,target)
    target.touch()
    for old in sorted(target.parent.glob("*.mp4"),key=lambda p:p.stat().st_mtime,reverse=True)[8:]:
        old.unlink(missing_ok=True)
    return {"id":target.stem}
