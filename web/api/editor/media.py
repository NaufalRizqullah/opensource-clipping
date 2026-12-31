"""CPU-only source navigation, multiresolution peaks and frame-accurate program assembly."""
import hashlib
import json
import os
import struct
import subprocess
import tempfile
from contextlib import ExitStack
from pathlib import Path
from typing import NamedTuple

from clipping import hook_core, voiceover_core
from clipping.gaming_split import Layout
from . import library, render, store, timeline
from .framing import geometry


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


def program_key(cuts, framing=None, composition=None):
    data = [(cut.first, cut.stop) for cut in cuts or []]
    if framing:
        # Cut IDs select per-occurrence views even when two ranges coincide.
        data = ["framing-v1", data, [cut.id for cut in cuts or []], framing.model_dump()]
    if composition:
        data = ["mix-v2", data, composition.model_dump(exclude={"script"})]
    return hashlib.sha256(json.dumps(data).encode()).hexdigest()


def program_path(clip, cuts, framing=None, composition=None):
    return store.clip_dir(clip["id"]) / "program" / (program_key(cuts, framing, composition)+".mp4")


class Piece(NamedTuple):
    kind: str
    start: int
    count: int
    audio: str | None
    audio_start: int
    layout: Layout | None


def _pieces(original, cuts, info):
    # Walk both clocks. Reframing never replaces the original mix with source audio.
    ranges = timeline.pieces(original, cuts) if cuts else [("master", 0, timeline.frame(info["duration"]))]
    shots = info.get("shots", [(0, 0, None)])
    pos = index = 0
    for kind, start, count in ranges:
        while count:
            while index+1 < len(shots) and shots[index+1][0] <= pos:
                index += 1
            offset, first, layout = shots[index]
            n = min(count, shots[index+1][0]-pos) if index+1 < len(shots) else count
            if layout is None:
                yield Piece(kind, start, n, kind, start, None)
            else:
                yield Piece("source", first+pos-offset, n, kind, start, layout)
            pos += n
            start += n
            count -= n


def _crop(box):
    return f"crop={box.width}:{box.height}:{box.x}:{box.y}:exact=1"


def _picture(layout, width, height, i):
    """Use the hybrid renderer's fixed camera/game plan at export resolution."""
    if layout is None:
        return (f"scale={width}:{height}:force_original_aspect_ratio=decrease:force_divisible_by=2,"
                f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2")
    if not layout.top:
        return f"{_crop(layout.game)},scale={width}:{height}"
    top, target = layout.top, layout.camera_target
    camera = _crop(layout.camera)
    if (target.width, target.height) == (width, top):
        camera += f",scale={width}:{top}"
    else:
        # Hybrid fit_camera extends a blurred copy behind the undistorted ROI.
        camera += (f",split[bg{i}][fg{i}];[bg{i}]scale=48:32,gblur=sigma=3,"
                   f"scale={width}:{top},format=yuv444p[back{i}];"
                   f"[fg{i}]scale={target.width}:{target.height},format=yuv444p[face{i}];"
                   f"[back{i}][face{i}]overlay={target.x}:{target.y}:format=yuv444")
    return (f"split[cam{i}][play{i}];[cam{i}]{camera},setsar=1,format=yuv420p[top{i}];"
            f"[play{i}]{_crop(layout.game)},scale={width}:{height-top},setsar=1,format=yuv420p[bottom{i}];"
            f"[top{i}][bottom{i}]vstack")


def _preview_size(width, height):
    factor = min(1, 854/max(width,height))
    return tuple(max(2,round(n*factor/2)*2) for n in (width,height))


def still(clip, cuts, info, ass, ms):
    """A single local frame while the full program proxy is still encoding."""
    frame = min(ms*30//1000, timeline.frame(info["duration"])-1)
    for piece in _pieces(clip["info"], cuts, info):
        if frame < piece.count:
            break
        frame -= piece.count
    else:
        raise ValueError("Frame tidak tersedia.")
    path = (require_source(clip)[0] if piece.kind == "source"
            else store.clip_dir(clip["id"])/"master.mp4")
    w, h = info["width"], info["height"]
    pw, ph = _preview_size(w,h)
    graph = (f"[0:v:0]fps=30:start_time=0,tpad=stop_mode=clone:stop_duration=1,trim=end_frame=1,"
             f"{_picture(piece.layout,w,h,0)},setsar=1,format=yuv420p,settb=1/1000,setpts={ms},"
             f"{render.subtitle_filter()},scale={pw}:{ph}[v]")
    with tempfile.TemporaryDirectory() as tmp:
        render.prepare(Path(tmp),ass)
        try:
            return subprocess.check_output(["ffmpeg","-nostdin","-v","error",*render.INPUT,
                "-ss",f"{(piece.start+frame)/30:.9f}","-i",str(path),"-filter_complex_threads","2",
                "-filter_complex",graph,"-map","[v]","-frames:v","1","-threads","1",
                "-f","image2pipe","-vcodec","png","-"],cwd=tmp,timeout=15)
        except subprocess.SubprocessError as exc:
            raise ValueError("Pratinjau bingkai belum tersedia.") from exc


def _batch(paths, parts, dest, width, height, audio, preview, report, intermediate, info):
    # A separate input seek per occurrence keeps repeated/backwards decisions independent.
    args, graph, pins = [], [], []
    inputs = 0

    def add(kind, start, count):
        nonlocal inputs
        options = render.INPUT if kind in ("master","source") else library.AUDIO_INPUT
        args.extend([*options, "-threads", "1", "-ss", f"{start/30:.9f}",
                     "-t", f"{count/30+.25:.9f}", "-i", str(paths[kind])])
        inputs += 1
        return inputs-1

    for i, (kind, start, count, mix, audio_start, layout) in enumerate(parts):
        if kind in ("flash","glitch"):
            color = hook_core.FLASH_COLOR if kind=="flash" else hook_core.GLITCH_COLOR
            effect = ","+hook_core.glitch_filter() if kind=="glitch" else ""
            graph.append(f"color=c={color}:s={width}x{height}:r=30,trim=end_frame={count}{effect},format=yuv420p[v{i}]")
            pins.append(f"[v{i}]")
            if audio:
                graph.append(hook_core.transition_audio(count)+f",atrim=end_sample={count*1600}[a{i}]")
                pins.append(f"[a{i}]")
            continue
        video = add("master" if kind=="hold" else kind,start,1 if kind=="hold" else count)
        if "shots" in info or "pieces" in info:
            transform = _picture(layout, info["width"], info["height"], i)
            if preview:
                transform += f",scale={width}:{height}"
        else:
            transform = f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height}"
        freeze = "trim=end_frame=1," if kind=="hold" else ""
        graph.append(f"[{video}:v:0]fps=30:start_time=0,{freeze}tpad=stop_mode=clone:stop_duration={count/30+1},"
                     f"trim=end_frame={count},setpts=N/30/TB,{transform},setsar=1,format=yuv420p[v{i}]")
        pins.append(f"[v{i}]")
        if audio:
            if mix is None:
                graph.append(f"anullsrc=r=48000:cl=stereo,atrim=end_sample={count*1600}[a{i}]")
            else:
                sound = video if (mix,audio_start) == (kind,start) else add(mix,audio_start,count)
                filters = voiceover_core.narration_filter(count) if mix not in ("master","source") else (
                    f"aresample=48000:async=1:first_pts=0,aformat=channel_layouts=stereo,"
                    f"apad,atrim=end_sample={count*1600},asetpts=N/SR/TB")
                graph.append(f"[{sound}:a:0]{filters}[a{i}]")
            pins.append(f"[a{i}]")
    graph.append("".join(pins)+f"concat=n={len(parts)}:v=1:a={int(audio)}[v]"+("[a]" if audio else ""))
    args += ["-filter_complex_threads","2","-filter_complex",";".join(graph),"-map","[v]"]
    if audio:
        args += ["-map","[a]","-c:a","pcm_s16le" if intermediate else "aac"]
    args += [*render.ENCODE,"-r","30"]
    if preview:
        args += ["-g","15","-crf","24","-preset","ultrafast"]
    render.execute([*args,str(dest)],dest.parent,timeline.millis(sum(p[2] for p in parts)),report)


def compose(clip, cuts, dest, preview, report, framing=None, composition=None):
    info = timeline.program_info(clip,cuts,framing,composition)
    if composition:
        from .mix import assemble
        return assemble(info,composition,dest,preview,report)
    master = store.clip_dir(clip["id"]) / "master.mp4"
    paths = {"master":master}
    # Only the immutable master clock can locate a late slice of a shortened result.
    parts = list(_pieces(clip["info"], cuts, info))
    if any(p.kind == "source" or p.audio == "source" for p in parts):
        paths["source"] = require_source(clip)[0]
    render.require_space(dest.parent, int(master.stat().st_size*info["duration"]/clip["info"]["duration"]*2))
    width, height = info["width"], info["height"]
    if preview:
        width, height = _preview_size(width,height)
    # Bound open decoders. Use PCM between batches to avoid inserting AAC priming at joins.
    limit = 8  # same PCM batch boundaries with or without a framing decision
    batches = [parts[i:i+limit] for i in range(0,len(parts),limit)]
    copy_mix = bool(info["audio"] and not cuts)
    output_path = dest.parent / "picture.mp4" if copy_mix else dest
    files = []
    for i, batch in enumerate(batches):
        output = output_path if len(batches) == 1 else dest.parent / f"piece{i}.mkv"
        report(i*90//len(batches))
        _batch(paths,batch,output,width,height,bool(info["audio"]) and not copy_mix,preview,
               lambda p: report((i*90+p*9//10)//len(batches)),len(batches)>1,info)
        files.append(f"file '{output.name}'\nduration {sum(p.count for p in batch)/30:.9f}\n")
    if len(batches)>1:
        (dest.parent/"join.txt").write_text("".join(files),encoding="ascii")
        render.execute(["-f","concat","-safe","1","-i","join.txt","-c:v","copy","-c:a","aac",
                        "-movflags","+faststart",str(output_path)],dest.parent,info["duration"],lambda p:report(90+p//16))
    if copy_mix:
        render.execute(["-i",str(output_path),"-i",str(master),"-map","0:v","-map","1:a:0","-c","copy",
                        "-movflags","+faststart",str(dest)],dest.parent,info["duration"],lambda _:report(97))
    actual = render.verify(dest,info["duration"])
    if ((actual["width"],actual["height"]) != (width,height)
            or bool(actual["audio"]) != bool(info["audio"])
            or abs(actual["duration"]-info["duration"]) > 34):
        raise ValueError("Periksa durasi atau stream hasil potongan.")


def proxy(clip, work, report, cuts, framing=None, composition=None):
    info = timeline.program_info(clip, cuts, framing, composition)
    target = program_path(clip,cuts,framing,composition)
    if not target.is_file():
        target.parent.mkdir(exist_ok=True)
        result = work / "program.mp4"
        compose(clip,cuts,result,True,report,framing,composition)
        report(99)
        os.replace(result,target)
    target.touch()
    for old in sorted(target.parent.glob("*.mp4"),key=lambda p:p.stat().st_mtime,reverse=True)[8:]:
        old.unlink(missing_ok=True)
    return {"id":target.stem, "width":info["width"], "height":info["height"],
            "duration":info["duration"], "audio":info.get("audio"),
            "layouts":{key:geometry(view) for key,view in info.get("layouts",{}).items()}}
