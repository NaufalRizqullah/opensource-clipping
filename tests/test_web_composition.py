"""CPU-only edit, render and recovery checks using synthetic local footage."""
import array
import json
import shutil
import subprocess
import threading

import pytest

from web.api.editor import arrange, library, media, render, store, tasks, timeline
from web.api.editor.captions import Composition, Cut, Draft, Headline, Insert, Level, Opening, Word, compile_ass
from web.api.editor.framing import Framing, View


def excerpt(i,a,b):
    return Cut(id=str(i),first=a,stop=b)


def test_title_is_separate_and_safe():
    draft = Draft(headline=Headline(text=r"Hello {\pos(1,2)}",position="bottom",duration=500),
                  words=[Word(start=0,end=900,text="Isi")])
    info = dict(width=360,height=640,duration=1000)
    ass = compile_ass(draft,info)
    assert "Dialogue: 1,0:00:00.00,0:00:00.50" in ass
    assert r"\pos(1,2)" not in ass and r"\pos(180,154)" in ass
    draft.style.enabled = False
    assert "Dialogue: 1" in compile_ass(draft,info) and "Dialogue: 0" not in compile_ass(draft,info)


@pytest.mark.parametrize("mode,lengths",[("v1",[29]),("v1",[301]),("v2",[100]),("v2",[30]*7),("none",[30])])
def test_bad_hook(mode,lengths):
    with pytest.raises(ValueError):
        Opening(mode=mode,clips=[excerpt(i,0,n) for i,n in enumerate(lengths)])


def test_anchor_after_gap():
    seq = [excerpt("a",0,30),excerpt("b",60,90)]
    layer = Insert(id="x",asset="a"*32,first=15,stop=75,anchor="source")
    assert arrange.placements(layer,seq,45,105)==[(60,15,0),(75,15,15)]
    layer.anchor = "program"
    assert arrange.placements(layer,seq,45,105)==[(15,60,0)]
    layer.anchor = "body"
    assert arrange.placements(layer,seq,45,105)==[(60,45,0)]


@pytest.fixture
def job(tmp_path,monkeypatch):
    if not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg required")
    monkeypatch.setenv("OSC_EDITOR_ROOT",str(tmp_path/"ed"))
    store.initialize()
    cid, gen = store.uid(),store.uid()
    folder = store.clip_dir(cid)
    folder.mkdir()
    original = store.root()/"sources"/gen/"source.media"
    original.parent.mkdir()
    def generate(path,color,tone):
        cmd = ["ffmpeg","-v","error","-f","lavfi","-i",f"sine=f={tone}:r=48000:d=4"]
        if color:
            cmd += ["-f","lavfi","-i",f"color={color}:s=320x180:r=30:d=4","-c:v","libx264","-c:a","aac","-f","mp4"]
        subprocess.run([*cmd,str(path)],check=True)
    generate(original,"blue",400)
    generate(tmp_path/"clip.mp4","red",300)
    generate(tmp_path/"voice.wav",None,600)
    generate(tmp_path/"song.mp3",None,800)
    info = render.make_master(original,folder/"master.mp4",0,4000,lambda _:None)
    info.update(source_hash=render.fingerprint(original),source_media=render.probe(original),
                parts=[dict(id="body",kind="main",start=0,end=4000,offset=0)])
    draft = Draft(words=[Word(id="one",text="Satu",start=100,end=500),
                         Word(id="two",text="Dua",start=2200,end=2300)])
    store.publish(cid,"job",gen,1,info,draft)
    clip = store.get("job",cid)
    keys = [library.capture(cid,tmp_path/name,kind)["id"] for name,kind in
            [("clip.mp4","video"),("voice.wav","audio"),("song.mp3","audio")]]
    return clip,draft,*keys


def color(path,t):
    raw = subprocess.check_output(["ffmpeg","-v","error","-ss",str(t),"-i",str(path),
                                   "-frames:v","1","-vf","scale=1:1","-f","rawvideo","-pix_fmt","rgb24","-"])
    return tuple(raw)


def pcm(path):
    return array.array("h",subprocess.check_output(["ffmpeg","-v","error","-i",str(path),"-ac","1",
                                                    "-ar","48000","-f","s16le","-"]))


@pytest.mark.parametrize("mode,fx",[("v1","glitch"),("v2","flash")])
def test_intro_compose_and_retime(job,tmp_path,mode,fx):
    clip,draft,video,voice,song=job
    clips = [excerpt("a",0,30)]
    if mode=="v2":
        clips.insert(0,excerpt("b",60,90))
    comp = Composition(opening=Opening(mode=mode,clips=clips,transition=fx,frames=6))
    draft.words[0].text="Koreksi"
    revised = arrange.revise(clip,draft,comp,link=True)
    count=len(clips)*36
    assert revised.composition.intro == count
    assert [w.text for w in revised.words].count("Koreksi")==2
    assert revised.words[-1].start==timeline.millis(count)+2200
    cuts=[excerpt("body",0,30),excerpt("new",60,90)]
    changed = timeline.retime(clip,revised,cuts,{})
    assert changed.composition==revised.composition and changed.words[0].start==revised.words[0].start
    dest=tmp_path/"hook.mp4"
    media.compose(clip,cuts,dest,False,lambda _:None,composition=changed.composition)
    assert abs(len(pcm(dest))-(count+60)*1600)<1600
    if mode=="v2":
        for t in [1.1,2.3]:
            assert min(color(dest,t))>235
    without = arrange.revise(clip,changed,Composition(opening=Opening(mode="none")))
    assert without.words[0].start==100 and without.words[0].text=="Koreksi"


@pytest.mark.parametrize("mode",["background","ducking"])
def test_stems_and_overlays(job,tmp_path,mode):
    clip,draft,video,voice,song=job
    overlay = Insert(id="o",asset=video,first=0,stop=90,anchor="source",muted=False)
    comp = Composition(overlays=[overlay],music=song,music_offset=500,mode=mode,
                       voice=voice,script="Pembuka lokal",song=Level(volume=15,fade_in=200,fade_out=300))
    cuts = [excerpt("body",0,30),excerpt("b",60,90)]
    revised = arrange.revise(clip,timeline.retime(clip,draft,cuts,{}),comp)
    assert revised.composition.intro==135 and revised.words[0].text=="Pembuka"
    assert revised.words[2].start==4600
    dest=tmp_path/"mixed.mp4"
    media.compose(clip,cuts,dest,False,lambda _:None,composition=revised.composition)
    assert abs(render.probe(dest)["duration"]-6500)<=34
    assert color(dest,5.1)[0]>210 and color(dest,5.8)[0]>210
    sound=pcm(dest)
    assert abs(len(sound)-312000)<1600 and 10<max(sound)<32767
    updated=arrange.revise(clip,revised,Composition(voice="off",music="off",source=Level(muted=True)))
    assert updated.words[0].text=="Satu" and updated.words[0].start==100
    muted=tmp_path/"mute.mp4"
    media.compose(clip,cuts,muted,True,lambda _:None,composition=updated.composition)
    assert max(pcm(muted))==0


def test_missing_asset_and_fallback(job,tmp_path,monkeypatch):
    clip,draft,video,voice,song=job
    with pytest.raises(ValueError):
        library.lookup(store.uid(),video)
    root=tmp_path/"bgm"
    (root/"chill").mkdir(parents=True)
    shutil.copyfile(tmp_path/"song.mp3",root/"chill"/"fallback.mp3")
    monkeypatch.setenv("OSC_BGM_DIR",str(root))
    assert library.select(clip["id"],"epic",None)["id"]==song
    comp=Composition(music=song)
    revised=arrange.revise(clip,draft,comp)
    store.save(clip,0,revised)
    eid,_=store.queue(clip["id"],1,"fail")
    path,_=library.lookup(clip["id"],song)
    path.rename(tmp_path/"saved")
    with pytest.raises(ValueError,match="hilang"):
        arrange.plan(clip,None,None,comp)
    tasks._export(clip,eid,threading.Event())
    assert store.task(clip["id"],eid)["status"]=="failed"
    assert any(not a["available"] for a in library.catalog(clip["id"])["assets"])
    (tmp_path/"saved").rename(path)
    retry,_=store.queue(clip["id"],1,"retry",eid)
    tasks._export(clip,retry,threading.Event())
    assert store.task(clip["id"],retry)["status"]=="succeeded"
    assert store.restore(clip,retry,1)["draft"].composition==comp


def test_baked_mix_protected(job):
    clip,draft,video,voice,song=job
    clip["info"]["bgm"]="already-mixed"
    with pytest.raises(ValueError,match="master campuran"):
        arrange.revise(clip,draft,Composition(voice=voice))
    info=arrange.plan(clip,None,None,Composition(music=song))
    assert info["pieces"][-1].audio=="source"
    assert arrange.plan(clip,None,None,Composition())["pieces"][-1].audio=="master"

def test_final_only_cannot_double_mix(job):
    clip,draft,video,voice,song=job
    clip["info"]["final_mix"]=True
    with pytest.raises(ValueError,match="campuran akhir"):
        arrange.plan(clip,None,None,Composition(music=song))
    info=arrange.plan(clip,None,None,Composition(source=Level(muted=True)))
    assert info["pieces"][0].audio=="master"


def test_gaming_inserts_and_cached_rerender(job,tmp_path):
    clip,draft,video,voice,song=job
    draft.framing=Framing(source_width=320,source_height=180,ratio="9:16",render_height="180",
                           default=View(mode="gaming-split",facecam_roi="0:0:80:60",top_ratio=.4))
    comp=Composition(overlays=[Insert(id="o",asset=video,first=0,stop=60)])
    revised=arrange.revise(clip,draft,comp)
    info=arrange.plan(clip,None,draft.framing,comp)
    assert info["panel_tops"]==[128]
    proxy=media.proxy(clip,tmp_path,lambda _:None,None,draft.framing,comp)
    path=media.program_path(clip,None,draft.framing,comp)
    assert proxy["id"]==path.stem
    assert media.program_key(None,draft.framing,comp)!=media.program_key(None,draft.framing)
    raw=subprocess.check_output(["ffmpeg","-v","error","-ss","1","-i",str(path),"-frames:v","1",
                                 "-f","rawvideo","-pix_fmt","rgb24","-"])
    for row,primary in [(125,2),(131,0)]:
        assert raw[3*(row*180+90)+primary]>230
    assert revised.words==draft.words
    assert color(path,2.3)[2]>220


def test_audio_boundaries_and_music_duck(job,tmp_path):
    import math
    clip,draft,video,voice,song=job
    def samples(name,comp):
        dest=tmp_path/(name+".mp4")
        media.compose(clip,None,dest,False,lambda _:None,composition=comp)
        return pcm(dest)
    comp=Composition(opening=Opening(mode="v2",transition="flash",frames=6,
                     clips=[excerpt("a",0,30),excerpt("b",60,90)]),intro=72)
    sound=samples("clock",comp)
    assert abs(len(sound)-307200)<1600
    for start in (48000,105600):
        # Transition audio is silent, right up to the next source occurrence.
        assert max(sound[start-2400:start-480])>500
        assert max(map(abs,sound[start+800:start+8800]))<65
        assert max(sound[start+10000:start+12000])>500
    assert max(sound[-4000:-1200])>500
    music=Composition(music=song,mode="background",source=Level(volume=200),song=Level(volume=90))
    def amplitude(audio):
        region=audio[48000:96000]
        return abs(sum(sample*complex(math.cos(i*math.pi/30),math.sin(i*math.pi/30))
                       for i,sample in enumerate(region)))
    background=amplitude(samples("background",music))
    music.mode="ducking"
    ducked=amplitude(samples("ducked",music))
    assert background>100000 and 0<ducked<background*.95


def test_edit_independent_hook_reorder_and_restore(job):
    clip,draft,video,voice,song=job
    comp=Composition(opening=Opening(mode="v2",transition="flash",frames=3,
                     clips=[excerpt("a",0,30),excerpt("b",60,90)]))
    one=arrange.revise(clip,draft,comp)
    one.words[0].text="Khusus"
    new=one.composition.model_copy(deep=True)
    new.opening.clips.reverse()
    new.opening.frames=6
    two=arrange.revise(clip,one,new)
    assert [w.text for w in two.words]==["Dua","Khusus","Satu","Dua"]
    assert two.words[1].start==1300
    three=arrange.revise(clip,two,new,link=True)
    assert three.words[1].text=="Satu"
    with pytest.raises(ValueError):
        arrange.revise(clip,draft,Composition(opening=Opening(mode="v1",clips=[excerpt(1,90,150)])))

def test_capture_retains_used_assets_after_cleanup(job,tmp_path):
    from types import SimpleNamespace
    from web.api.editor.capture import Capture

    clip = job[0]
    original = store.clip_dir(clip["id"])/"master.mp4"
    footage, song, voice = (tmp_path/n for n in ("clip.mp4","song.mp3","voice.wav"))
    engine = Capture("generated")
    engine.source(original, [], "json3")
    cfg = SimpleNamespace(no_subs=True, gaya_font_aktif="HORMOZI", use_karaoke_effect=False,
                          use_advanced_text=False, use_advanced_text_on_hook=False, max_kata_per_subtitle=4)
    row = dict(rank=1, status="success")
    item = dict(filepath=str(footage), start_time=1, end_time=2)
    engine.finalize(cfg,row,original,[original],main=original,voice=None,hook=None,bounds=(0,4),spans=[],
                    hook_bounds=(0,1),hook_spans=[],custom_hook=False,voice_segments=[],voice_file=voice,
                    overlays=[item,item,dict(item,start_time=7,end_time=8)],speakers=[],split=False,bgm=song)
    cid = engine.publish(row)["editor_id"]
    engine.finish()
    for scratch in (footage,song,voice):
        scratch.unlink()
    captured = store.get("generated",cid)
    info = captured["info"]
    assert len(info["overlays"]) == 1
    overlay = info["overlays"][0]
    assert (overlay["start"],overlay["end"]) == (1,2)
    assert {a["id"] for a in library.catalog(cid)["assets"] if a["available"]} == {
        info["voice_asset"],info["song_asset"],overlay["asset"]}
    comp = Composition(overlays=[Insert(id="o",asset=overlay["asset"],anchor="source",first=30,stop=60)],
                       music=info["song_asset"],voice=info["voice_asset"])
    revised = arrange.revise(captured,Draft(),comp)
    dest = tmp_path/"after-cleanup.mp4"
    media.compose(captured,None,dest,False,lambda _:None,composition=revised.composition)
    assert color(dest,6)[0]>210 and color(dest,7)[2]>210

def test_retained_source_repeats_after_gap_and_reorder(job, tmp_path):
    clip, _, video, *_ = job
    a, b, again = excerpt("a",0,30), excerpt("b",60,90), excerpt("again",60,90)
    layer = Insert(id="x",asset=video,first=15,stop=75,anchor="source",offset=90)
    assert arrange.placements(layer,[a,b,again],45,135) == [(60,15,0),(75,15,15),(105,15,15)]
    assert arrange.placements(layer,[b,a,again],0,90) == [(0,15,15),(45,15,0),(60,15,15)]
    assert arrange.placements(layer,[excerpt("c",25,70),a,b],0,105) == [(0,45,10),(60,15,0),(75,15,45)]
    dest = tmp_path/"repeat.mp4"
    media.compose(clip,[a,b,again],dest,False,lambda _:None,composition=Composition(overlays=[layer]))
    assert color(dest,0.2)[2] > 210
    # Sample outside the first and last nine fade frames.
    assert all(color(dest,t)[0] > 210 for t in (0.85,1.1,2.1))


def test_crossing_manual_caption_survives_audio_and_link(job):
    clip, *_ = job
    comp = Composition(opening=Opening(mode="v1",clips=[excerpt("h",0,30)]),intro=30)
    draft = Draft(composition=comp,words=[Word(start=850,end=1320,text="Tetap")])
    change = comp.model_copy(deep=True)
    change.source.volume = 50
    assert arrange.revise(clip,draft,change).words == draft.words
    linked = arrange.revise(clip,draft,change,link=True)
    assert [(w.start,w.end) for w in linked.words] == [(850,1000),(1000,1320)]
    assert len({w.id for w in linked.words}) == 2


def test_speech_clock_link_preserves_short_words(job):
    clip, *_ = job
    draft = Draft(cuts=[excerpt("a",0,30),excerpt("b",0,30)],
                  words=[Word(start=t+d,end=t+e,text=text) for t,values in
                         [(0,("Ini","kata")),(1000,("In","kt"))]
                         for (d,e),text in zip([(0,12),(12,80)],values)])
    result = arrange.revise(clip,draft,Composition(),link=True)
    assert [w.text for w in result.words] == ["Ini","kata","Ini","kata"]
    assert draft.words[-1].text == "kt"


@pytest.mark.parametrize("fx",["flash","glitch"])
def test_flash_caption_keeps_manual_text_out_of_transition(job,fx):
    clip, *_ = job
    comp = Composition(opening=Opening(mode="v1",clips=[excerpt("a",0,30)],transition=fx,frames=6),intro=36)
    info = arrange.plan(clip,None,None,comp)
    draft = Draft(composition=comp,words=[Word(start=900,end=1300,text="Lintas"),
                                         Word(start=1500,end=1900,text="Utama")])
    rows = [row for row in compile_ass(draft,info).splitlines() if row.startswith("Dialogue: 0")]
    assert [row.split(",")[1:3] for row in rows][:2] == [["0:00:00.90","0:00:01.00"],["0:00:01.20","0:00:01.50"]]
    assert draft.words[0].end == 1300
