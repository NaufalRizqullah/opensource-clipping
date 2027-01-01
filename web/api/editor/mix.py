"""Frame-exact CPU composition. Preview and export differ only in encoding and output size."""
from clipping import voiceover_core
from . import library, media, render, timeline


def level(track, frames):
    size = voiceover_core.samples_for_frames(frames)
    filters = ["volume="+str(0 if track.muted else track.volume/100)]
    if track.fade_in:
        filters.append(f"afade=t=in:ss=0:ns={min(size,track.fade_in*48)}")
    if track.fade_out:
        length = min(size,track.fade_out*48)
        filters.append(f"afade=t=out:ss={size-length}:ns={length}")
    return ",".join(filters)


def _mix(graph, args, info, comp, sounds, index):
    frames = info["frames"]
    fixed = voiceover_core.narration_filter(frames)
    graph.append(f"[0:a]{fixed}[base]")
    if info["voice"]:
        first, count = info["voice"]
        end = first+count
        graph.append("[base]asplit[dialogue][voice]")
        # A frame-level volume enable can leak speech into the adjacent stem.
        # Gate stereo samples on the exact same boundaries as the narration trim.
        gate = f"if(between(n,{first*1600},{end*1600-1}),0,val(ch))"
        graph.append(f"[dialogue]aeval=exprs='{gate}|{gate}':channel_layout=stereo,"
                     f"{level(comp.source,frames)}[dry]")
        graph.append(f"[voice]atrim=start_sample={first*1600}:end_sample={end*1600},asetpts=N/SR/TB,"
                     f"{level(comp.narration,count)},adelay={first*1600}S:all=1[vo]")
        sounds.append("[vo]")
    else:
        graph.append(f"[base]{level(comp.source,frames)}[dry]")
    if sounds:
        graph.append(f"[dry]{''.join(sounds)}amix=inputs={len(sounds)+1}:duration=first:normalize=0[dialog]")
    else:
        graph.append("[dry]anull[dialog]")
    if comp.music not in ("original","off"):
        args.extend([*library.AUDIO_INPUT,"-stream_loop","-1","-ss",str(comp.music_offset/1000),
                     "-i",str(info["paths"][comp.music])])
        graph.append(f"[{index}:a:0]{fixed},{level(comp.song,frames)}[song]")
        # Keep the helper's sidechain curve. Explicit web gains replace its fixed
        # vocal boost and amix normalization, so a muted song leaves speech unchanged.
        mix = library.bgm.build_bgm_filter(comp.mode,1,"[dialog]","[song]")
        graph.append(mix.replace("volume=1.2[voc]","volume=1[voc]").replace("duration=first[","duration=first:normalize=0["))
    else:
        graph.append("[dialog]anull[a_out]")
    graph.append(f"[a_out]alimiter=limit=0.93:level=false:latency=1,{fixed}[mixed]")


def _overlay(graph, args, info, width, height):
    sounds, index, video = [], 1, "[picture]"
    # Back to front. In a gaming shot, only gameplay receives the cutaway.
    for layer in info["inserts"]:
        left, right = layer["start"], layer["start"]+layer["count"]
        for start, end, top, piece in zip(info["starts"],info["starts"][1:]+[info["frames"]],
                                         info["panel_tops"],info["pieces"]):
            a,b = max(left,start),min(right,end)
            if b<=a or piece.kind in ("flash","glitch"):
                continue
            offset = layer["offset"]+a-left
            skip, n = layer["skip"]+a-left,b-a
            top = min(height-2,2*round(top*height/info["height"]/2))
            h = height-top
            args.extend([*render.INPUT,"-threads","1","-ss",f"{offset/30:.9f}","-t",f"{n/30+.25:.9f}",
                         "-i",str(info["paths"][layer["asset"]])])
            length = layer["length"]
            fade = min(9,length//2)
            effects = (f",fade=t=in:st=0:d={fade/30}:alpha=1,fade=t=out:st={(length-fade)/30}:d={fade/30}:alpha=1"
                       if fade else "")
            graph.append(f"[{index}:v:0]fps=30:start_time=0,trim=end_frame={n},"
                         f"scale={width}:{h}:force_original_aspect_ratio=increase,crop={width}:{h},setsar=1,"
                         f"zoompan=z='1+0.10*(on+{skip})/{length}':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':"
                         f"d=1:s={width}x{h}:fps=30,format=yuva420p,settb=1/30,setpts=N+{skip}"
                         f"{effects},setpts=N+{a}[layer{index}]")
            graph.append(f"{video}[layer{index}]overlay=x=0:y={top}:eof_action=pass:repeatlast=0[out{index}]")
            video = f"[out{index}]"
            if layer["sound"]:
                graph.append(f"[{index}:a:0]{voiceover_core.narration_filter(n)},adelay={a*1600}S:all=1[s{index}]")
                sounds.append(f"[s{index}]")
            index += 1
            if index>97:
                raise ValueError("Kurangi jumlah perpotongan sisipan.")
    return video,sounds,index


def assemble(info, comp, dest, preview, report):
    work = dest.parent
    width,height = info["width"],info["height"]
    if preview:
        width,height = media._preview_size(width,height)
    render.require_space(work,info["frames"]*(6400+width*height//12))
    pieces = info["pieces"]
    batches = [pieces[i:i+8] for i in range(0,len(pieces),8)]
    files = []
    for i,batch in enumerate(batches):
        path = work/f"sequence{i}.mkv"
        media._batch(info["paths"],batch,path,width,height,True,preview,
                     lambda p:report((i*65+p*65//100)//len(batches)),True,info)
        files.append(f"file '{path.name}'\nduration {sum(p.count for p in batch)/30:.9f}\n")
    (work/"sequence.txt").write_text("".join(files),encoding="ascii")
    args = ["-f","concat","-safe","1","-i","sequence.txt"]
    graph = ["[0:v]settb=1/30,setpts=N[picture]"]
    video,sounds,index = _overlay(graph,args,info,width,height)
    _mix(graph,args,info,comp,sounds,index)
    args.extend(["-filter_complex_threads","2","-filter_complex",";".join(graph),
                 "-map",video,"-map","[mixed]",*render.ENCODE,"-r","30","-c:a","aac","-ar","48000","-b:a","192k"])
    if preview:
        args.extend(["-g","15","-preset","ultrafast","-crf","24"])
    render.execute([*args,str(dest)],work,info["duration"],lambda p:report(65+p//3))
    result = render.verify(dest,info["duration"],dict(width=width,height=height,audio="aac"))
    if abs(result["duration"]-info["duration"])>34:
        raise ValueError("Panjang komposisi berbeda dari susunan.")
