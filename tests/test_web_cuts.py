"""Offline web EDL tests. Sources are generated in temporary directories, never downloaded."""
import array
import json
import shutil
import subprocess
from contextlib import closing
from threading import Event

import pytest

from web.api.editor import media, render, store, tasks, timeline
from web.api.editor.captions import Cut, Draft, Word, Style, compile_ass

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")


@pytest.fixture
def storage(tmp_path, monkeypatch):
    monkeypatch.setenv("OSC_EDITOR_ROOT", str(tmp_path/"editor"))
    store.initialize()


def cut(name, a, b):
    return Cut(id=name, first=a, stop=b)


def test_intro_repetition_clock_and_edits(storage):
    info = {"duration":5500, "parts":[
        dict(id="p0",kind="hook",offset=0,start=0,end=1500),
        dict(id="a",kind="main",offset=1500,start=10000,end=12000),
        dict(id="b",kind="main",offset=3500,start=14000,end=16000)]}
    draft = Draft(words=[
        Word(id="hook",text="Intro",start=100,end=1400),
        Word(id="A",text="Satu",start=1550,end=3000),
        Word(id="B",text="Dua",start=4000,end=5000)])
    cid = store.uid()
    store.publish(cid,"test",store.uid(),1,info,draft)
    clip = store.get("test",cid)
    a,b = timeline.baseline(info)
    assert timeline.millis(45+a.stop-a.first+15) == 4000
    program = timeline.retime(clip,draft,[b,a,cut("copy",420,480)],{"copy":"b"})
    assert [(w.text,w.start) for w in program.words] == [
        ("Intro",100),("Dua",2000),("Satu",3550),("Dua",6000)]
    assert len({w.id for w in program.words}) == 4
    program.words[-1].text = "Berbeda"
    store.save(clip,0,program)
    loaded = Draft.model_validate(store.get("test",cid)["draft"])
    assert loaded == program
    updated = timeline.retime(clip,loaded,[a,b,loaded.cuts[2]],{})
    assert updated.words[-1].text == "Berbeda" and updated.words[2].text == "Dua"
    assert list(timeline.pieces(info,program.cuts)) == [("master",0,45),("master",105,60),
                                                      ("master",45,60),("master",105,60)]
    assert store.restore(clip,"original",1)["draft"] == draft
    with pytest.raises(ValueError,match="ganda"):
        timeline.program_info(clip,[a,a])
    with pytest.raises(ValueError,match="hilang"):
        timeline.program_info(clip,[cut("long",0,600)])


def test_split_through_word_and_deleted_caption(storage):
    info = {"duration":2000,"parts":[dict(id="main",kind="main",offset=0,start=0,end=2000)]}
    draft = Draft(words=[Word(text="Tetap",start=200,end=1600)])
    cid = store.uid()
    store.publish(cid,"test",store.uid(),1,info,draft)
    clip = store.get("test",cid)
    split = [cut("main",0,30),cut("second",30,60)]
    updated = timeline.retime(clip,draft,split,{"second":"main"})
    assert updated.words == draft.words
    updated.words.clear()
    assert not timeline.retime(clip,updated,split,{}).words
    assert timeline.program_info(clip,[cut("main",7,24)])["duration"] == 567
    assert timeline.program_info(clip,[cut("main",7,24),cut("next",40,60)])["duration"] == 1233


def test_repeated_cue_never_shows_the_next_occurrence_early(storage):
    info = {"width":320,"height":180,"duration":1000,
            "parts":[dict(id="first",kind="main",offset=0,start=0,end=1000)]}
    current = Draft(words=[Word(text="Halo",start=0,end=1000)])
    cid = store.uid()
    store.publish(cid,"test",store.uid(),1,info,current)
    clip = store.get("test",cid)
    cuts = [cut("first",0,30),cut("next",0,30)]
    draft = timeline.retime(clip,current,cuts,{"next":"first"})
    draft.words[1].text = "Lagi"
    lines = [line for line in compile_ass(draft,timeline.program_info(clip,cuts)).splitlines()
             if line.startswith("Dialogue:")]
    assert len(lines)==2 and "Lagi" not in lines[0] and "Halo" not in lines[1]


def test_source_window_bounded(storage):
    clip = {"generation":store.uid()}
    folder = timeline.source_dir(clip)
    folder.mkdir()
    (folder/"words.json").write_text(json.dumps(dict(words=[
        dict(id=f"w{i}",start=i*100,end=i*100+80,text="Kata "+str(i),group="g",estimated=True)
        for i in range(20000)])))
    with closing(timeline.index(clip)) as db:
        assert len(timeline.words(db,0,2000000,limit=100)) == 100
        assert timeline.words(db,0,2000000,"kATA 17256")[0].start == 1725600
        assert timeline.words(db,1999900,2000000)[0].id == "w19999"


def make_clip(tmp_path, sound=True):
    generation, cid = store.uid(), store.uid()
    folder = store.root()/"sources"/generation
    folder.mkdir()
    source = folder/"source.media"
    # 0-2 red, 2-4 green, 4-6 blue. Audio has just one deliberate internal silence.
    visual = ("color=red:s=320x180:r=30:d=6,"
              "drawbox=color=lime:t=fill:enable='between(n,60,119)',"
              "drawbox=color=blue:t=fill:enable='gte(n,120)'")
    tone = ("aevalsrc='if(between(t,2.6,3.25),0,0.2*sin(2*PI*t*"
            "if(lt(t,2),300,if(lt(t,4),500,700))))':s=48000:d=6")
    audio = ["-f","lavfi","-i",tone,"-c:a","aac"] if sound else []
    subprocess.run(["ffmpeg","-v","error","-f","lavfi","-i",visual,*audio,"-c:v","libx264",
                    "-pix_fmt","yuv420p","-g","180","-f","mp4",str(source)],check=True)
    srcwords = [Word(id=str(i),text=text,start=t,end=t+350) for i,(t,text) in
                enumerate([(350,"Merah"),(2250,"Hijau"),(4500,"Biru")])]
    (folder/"words.json").write_text(json.dumps(dict(words=[w.model_dump() for w in srcwords])))
    dest = store.clip_dir(cid)
    dest.mkdir()
    info = render.make_master(source,dest/"master.mp4",2000,6000,lambda _:None)
    info.update(source_hash=render.fingerprint(source),source_media=render.probe(source),
                parts=[dict(id="main",kind="main",start=2000,end=6000,offset=0)])
    draft = Draft(style=Style(enabled=False),
                  words=[w.model_copy(update=dict(start=w.start-2000,end=w.end-2000)) for w in srcwords[1:]])
    store.publish(cid,"test",generation,1,info,draft)
    return store.get("test",cid),source,dest


def colors(path):
    raw = subprocess.check_output(["ffmpeg","-v","error","-i",str(path),"-vf","scale=1:1",
                                   "-f","rawvideo","-pix_fmt","rgb24","-"])
    return [raw[i:i+3].index(max(raw[i:i+3])) for i in range(0,len(raw),3)]


@needs_ffmpeg
def test_vfr_rotation_and_proxy_clock(storage,tmp_path):
    clip,source,_ = make_clip(tmp_path,False)
    vfr = tmp_path/"vfr.mp4"
    subprocess.run(["ffmpeg","-v","error","-i",str(source),"-vf",
                    r"select=if(lt(t\,3)\,not(mod(n\,2))\,1)","-fps_mode","vfr",
                    "-c:v","libx264",str(vfr)],check=True)
    subprocess.run(["ffmpeg","-v","error","-y","-i",str(vfr),"-metadata:s:v:0","rotate=90",
                    "-c","copy","-f","mp4",str(source)],check=True)
    clip["info"].update(source_hash=render.fingerprint(source),source_media=render.probe(source))
    assert timeline.describe(clip)["media"]["rotation"] in (90,270)
    with tasks.workspace() as work:
        media.source_proxy(clip,work,lambda _:None)
        result = media.proxy_path(clip)
        actual = render.probe(result)
        assert (actual["width"],actual["height"]) == (180,320)
        assert abs(actual["duration"]-6000) <= 34
        mapping = json.loads(result.with_name("proxy.json").read_text())
        assert mapping["time_base"] == clip["info"]["source_media"]["time_base"]
        assert colors(result)[30::60] == [0,1,2]


@needs_ffmpeg
def test_cancel_during_composition_does_not_publish(storage,tmp_path,monkeypatch):
    clip,_,folder = make_clip(tmp_path)
    draft = Draft.model_validate(clip["draft"])
    draft.cuts = [cut("main",60,180),cut("dup",60,180)]
    store.save(clip,0,draft)
    eid,_ = store.queue(clip["id"],1,"abort")
    cancelled = Event()
    execute = render.execute
    def interrupt(args, folder, duration, report):
        def early(value):
            cancelled.set()
            report(value)
        return execute(args,folder,duration,early)
    monkeypatch.setattr(render,"execute",interrupt)
    tasks._export(clip,eid,cancelled)
    assert store.task(clip["id"],eid)["status"] == "cancelled"
    assert not (folder/(eid+".mp4")).exists()
    assert not list((store.root()/"work").iterdir())


@needs_ffmpeg
@pytest.mark.parametrize("sound",[True,False])
def test_real_edits_and_export(storage,tmp_path,sound):
    clip,source,folder = make_clip(tmp_path,sound)
    draft = Draft.model_validate(clip["draft"])
    original = render.fingerprint(folder/"master.mp4")
    clips = [cut("B",120,180), cut("main",60,120), cut("copy",120,180),cut("red",3,33)]
    edited = timeline.retime(clip,draft,clips,{"B":"main","copy":"main"})
    assert [w.text for w in edited.words] == ["Biru","Hijau","Biru","Merah"]
    assert edited.words[-1].start == 6250
    store.save(clip,0,edited)
    progress = lambda _:None
    with tasks.workspace() as work:
        windows = media.peak_window(clip,work,progress,0,6000,400)
        assert bool(windows["peaks"]) == sound
        if sound:
            assert min(windows["peaks"])<0<max(windows["peaks"])
            gap, = windows["gaps"]
            assert 78<=gap["first"]<=82 and 94<=gap["stop"]<=98
            assert len(media.peak_window(clip,work,progress,2000,3000,500)["peaks"]) == 200
        else:
            assert windows["gaps"] == []
        proxy = media.proxy(clip,work,progress,clips)
        assert proxy["id"] == media.program_key(clips)
        assert media.program_path(clip,clips).exists()
        media.source_proxy(clip,work,progress)
        assert render.probe(media.proxy_path(clip))["duration"] == 6000
    eid,_ = store.queue(clip["id"],1,"export")
    tasks._export(clip,eid,Event())
    assert store.task(clip["id"],eid)["status"] == "succeeded"
    result = folder/(eid+".mp4")
    assert render.fingerprint(folder/"master.mp4") == original
    assert colors(result) == [2]*60+[1]*60+[2]*60+[0]*30
    assert render.probe(result)["duration"] == 7000
    if sound:
        raw = subprocess.check_output(["ffmpeg","-v","error","-i",str(result),"-ac","1","-ar","48000",
                                       "-f","s16le","-"])
        samples = array.array("h",raw)
        assert abs(len(samples)/48000-7) < 1/30
        for t, hz in [(0,700),(2,500),(4,700),(6,300)]:
            chunk = samples[t*48000+4800:t*48000+14400]
            assert abs(5*sum(a<=0<b for a,b in zip(chunk,chunk[1:]))-hz)<12
    with tasks.workspace() as work:
        # A batch boundary after 8 inputs must not insert extra pictures.
        many = [cut(str(i),60+i,63+i) for i in range(9)]
        media.compose(clip,many,work/"joined.mp4",False,progress)
        assert colors(work/"joined.mp4") == [1]*27
    replacement = tmp_path/"relink.mp4"
    source.rename(replacement)
    assert not timeline.describe(clip)["available"]
    assert timeline.program_info(clip,[clips[1]])["duration"] == 2000
    with tasks.workspace() as work:
        media.compose(clip,[cut("main",143,158)],work/"trim.mp4",False,progress)
        assert colors(work/"trim.mp4") == [2]*15
    with pytest.raises(ValueError,match="hilang"):
        timeline.program_info(clip,clips)
    with tasks.workspace() as work:
        with pytest.raises(ValueError,match="berbeda"):
            media.relink(clip,work,progress,folder/"master.mp4")
        assert not source.exists()
    with tasks.workspace() as work:
        assert media.relink(clip,work,progress,replacement)["available"]
        assert render.fingerprint(source)==clip["info"]["source_hash"]
