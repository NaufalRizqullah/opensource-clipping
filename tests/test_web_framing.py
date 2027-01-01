"""Offline framing fixtures. Compare decoded pixels, clocks and elementary audio streams."""
import json
import shutil
import subprocess
import threading

import pytest

from clipping import gaming_split
from clipping.render_layout_core import ASPECT_RATIOS, dimensions
from web.api.editor import detection, media, render, store, tasks, timeline
from web.api.editor.captions import Cut, Draft, Word, compile_ass
from web.api.editor.framing import Framing, View, oriented

PART = Cut(id="main", first=0, stop=30)


def recipe(mode="center", ratio="9:16", size=(320,180), height="source", **kwargs):
    return Framing(source_width=size[0], source_height=size[1], ratio=ratio, render_height=height,
                   default=View(mode=mode, **kwargs))


@pytest.mark.parametrize("size", [(1920,1080), (720,1280)])
@pytest.mark.parametrize("ratio", ASPECT_RATIOS)
def test_dimension_and_center(size, ratio):
    meta = dict(width=size[0], height=size[1])
    output, layouts = recipe(ratio=ratio,size=size).resolve(meta,[PART])
    assert output == dimensions(ratio, size[1], ties_up=True)
    assert not any(n%2 for n in output)
    box = layouts["main"].game
    gaming_split.check_bounds(box, size)
    assert abs(2*box.x+box.width-size[0]) <= 1 and abs(2*box.y+box.height-size[1]) <= 1


@pytest.mark.parametrize("kw", [
    dict(mode="manual", crop="0:0:99:99"), dict(mode="manual", crop="0:0:9:16"),
    dict(mode="manual", crop="0:21:90:160"), dict(mode="manual", crop="0:0:90:160",detected="2:5:50:30"),
    dict(mode="gaming-split", ratio="1:1"), dict(mode="gaming-split", facecam_roi="0:0:321:60"),
    dict(mode="gaming-split",facecam_roi="auto", detected="0:0:330:20"),
    dict(mode="gaming-split",facecam_roi="2:4:1:2"),dict(mode="gaming-split",top_ratio=0),
    dict(mode="gaming-split",top_ratio=1),dict(mode="gaming-split",game_crop="4:5"),
    dict(mode="gaming-split",split_screen=True),dict(mode="gaming-split",camera_switch=True),
    dict(mode="gaming-split",auto_facecam_height="true"),dict(mode="center",facecam_roi="2:4:10:20"),
    dict(height="9999"),dict(size=(180,320)),dict(mode="gaming-split",facecam_roi="1:2:3:4",detected="1:2:3:4")
])
def test_reject_inconsistent_requests(kw):
    with pytest.raises(ValueError):
        recipe(**kw).resolve(dict(width=320,height=180),[PART])


def test_detection_stability_and_no_download(monkeypatch):
    monkeypatch.delenv("OSC_EDITOR_DETECTOR",raising=False)
    monkeypatch.setattr(detection,"_classifier",lambda:pytest.fail("unexpected detector"))
    assert not detection.available()
    with pytest.raises(ValueError,match="lokal"):
        detection.detect({},None,None,PART,False)
    boxes = [[(10,30,20,18)]]*7
    assert detection.choose(boxes,(320,180),True)
    assert detection.choose(boxes,(320,180),False) == boxes[0][0]
    assert not detection.choose([[]]*4,(320,180),True)
    assert not detection.choose([[(0,0,20,18),(290,0,20,18)]]*8,(320,180),True)
    auto = recipe("gaming-split",detected="0:0:30:60")
    locked = Framing.model_validate_json(auto.model_dump_json())
    assert locked.default.facecam_roi == "auto" and locked.default.detected == "0:0:30:60"
    assert locked.resolve(dict(width=320,height=180),[PART])[1]["main"].camera_target.width < 180


@pytest.fixture
def clip(tmp_path,monkeypatch):
    if not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg required")
    monkeypatch.setenv("OSC_EDITOR_ROOT",str(tmp_path/"editor"))
    store.initialize()
    cid, generation = store.uid(), store.uid()
    folder = store.clip_dir(cid)
    folder.mkdir()
    source = store.root()/"sources"/generation/"source.media"
    source.parent.mkdir()
    # Red camera at the far right edge. Left green, middle blue. Master audio is different.
    visual = ("color=blue:s=320x180:d=2:r=30,drawbox=0:0:100:180:lime:t=fill,"
              "drawbox=220:0:100:180:red:t=fill")
    for path, freq in [(source,440),(folder/"master.mp4",880)]:
        subprocess.run(["ffmpeg","-v","error","-f","lavfi","-i",visual,"-f","lavfi","-i",
                        f"sine=f={freq}:r=48000:d=2","-c:v","libx264","-c:a","aac","-f","mp4",str(path)],check=True)
    info = render.probe(folder/"master.mp4")
    info.update(source_hash=render.fingerprint(source),source_media=render.probe(source),
                parts=[dict(id="hook",kind="hook",start=0,end=1000,offset=0,caption=True),
                       dict(id="main",kind="main",start=0,end=1000,offset=1000)])
    draft = Draft(words=[Word(text="Awal",start=0,end=800),Word(text="Ulang",start=1000,end=1800)])
    store.publish(cid,"test",generation,1,info,draft)
    return store.get("test",cid)


def audio(path):
    return subprocess.check_output(["ffmpeg","-v","error","-i",str(path),"-map","0:a","-c","copy","-f","adts","-"])


def colors(path, time, width, height):
    raw = subprocess.check_output(["ffmpeg","-v","error","-ss",str(time),"-i",str(path),"-vf",
        f"scale={width}:{height}","-frames:v","1","-f","rawvideo","-pix_fmt","rgb24","-"])
    return [raw[pos:pos+3].index(max(raw[pos:pos+3])) for pos in range(width//2*3,len(raw),width*3)]


@pytest.mark.parametrize("crop,auto,detected",[("1:1",False,False),("3:4",True,False),("3:4",False,True)])
def test_gaming_hook_and_preview_export(clip,tmp_path,crop,auto,detected):
    roi = "240:0:80:60"
    config = recipe("gaming-split",facecam_roi="auto" if detected else roi,detected=roi if detected else None,
                    game_crop=crop,auto_facecam_height=auto,top_ratio=.3,height="540")
    info = timeline.program_info(clip,None,config)
    plan = gaming_split.plan((320,180),(540,960),(240,0,80,60),.3,crop,fit_camera=detected,auto_height=auto)
    assert info["panel_tops"] == [plan.top]*2
    draft = Draft.model_validate(clip["draft"])
    draft.framing = config
    assert compile_ass(draft,info).count(f"pos(270,{plan.top})") == 2
    still = tmp_path/"still.png"
    draft.style.enabled = False
    still.write_bytes(media.still(clip,None,info,compile_ass(draft,info),200))
    assert abs(colors(still,0,540,960).index(2)-plan.top) <= 2
    draft.style.enabled = True
    draft.style.position = "custom"
    assert compile_ass(draft,info).count("pos(270,720)") == 2
    proxy = media.proxy(clip,tmp_path,lambda _:None,None,config)
    assert proxy["layouts"]["main"]["top"] == plan.top
    full = tmp_path/"full.mp4"
    media.compose(clip,None,full,False,lambda _:None,config)
    assert audio(full) == audio(store.clip_dir(clip["id"])/"master.mp4")
    assert render.probe(full)["duration"] == 2000
    for path in [full,media.program_path(clip,None,config)]:
        for t in (.2,1.2):
            rows = colors(path,t,540,960)
            assert abs(rows.index(2)-plan.top) <= 2 and rows[plan.top//2] == 0 and rows[-1] == 2


def test_manual_after_trim_and_copy(clip,tmp_path,monkeypatch):
    monkeypatch.setattr(detection,"_classifier",lambda:pytest.fail("manual detector"))
    draft = Draft.model_validate(clip["draft"])
    draft.framing = recipe("manual",crop="230:20:90:160")
    draft.framing.overrides["main"] = View(mode="manual",crop="0:0:90:160")
    cuts = [Cut(id=str(i),first=2,stop=14) for i in range(5)]
    updated = timeline.retime(clip,draft,cuts,{"0":"main","4":"main"})
    assert set(updated.framing.overrides) == {"0","4"}
    assert media.program_key(cuts) != media.program_key(cuts,updated.framing)
    untouched = tmp_path/"before.mp4"
    media.compose(clip,cuts,untouched,False,lambda _:None)
    for ratio in ASPECT_RATIOS:
        framing = updated.framing if ratio=="9:16" else recipe(ratio=ratio)
        dest = tmp_path/(ratio.replace(":","-")+".mp4")
        media.compose(clip,cuts,dest,False,lambda _:None,framing)
        meta = render.probe(dest)
        assert (meta["width"],meta["height"]) == dimensions(ratio,180,ties_up=True)
        assert abs(meta["duration"]-3000)<=34
        assert audio(dest) == audio(untouched)
        if ratio == "9:16":
            assert [colors(dest,t,90,160)[60] for t in [1.1,1.6,2.8]] == [1,0,1]


def test_saved_frame_fallback_and_thumbnail(clip,tmp_path):
    draft = Draft.model_validate(clip["draft"])
    draft.framing = recipe("gaming-split")
    info = timeline.program_info(clip,None,draft.framing)
    assert not info["seam"] and "pos(90,243)" in compile_ass(draft,info)
    store.save(clip,0,draft)
    eid,_ = store.queue(clip["id"],1,"framing")
    tasks._export(clip,eid,threading.Event())
    assert store.task(clip["id"],eid)["status"] == "succeeded"
    version = store.clip_dir(clip["id"])/"versions"/eid
    assert (version/"thumbnail.jpg").stat().st_size > 0
    assert json.loads((version/"recipe.json").read_text())["framing"]["default"]["facecam_roi"] == "auto"
    assert store.restore(clip,eid,1)["draft"].framing == draft.framing
    clip["info"]["overlays"] = [{"hash":"absent"}]
    assert timeline.program_info(clip,None) == clip["info"]
    with pytest.raises(ValueError,match="Overlay"):
        timeline.program_info(clip,None,draft.framing)


def test_rotated_coordinates(clip,tmp_path):
    src = timeline.source(clip)[0]
    rotated = tmp_path/"rotated.mp4"
    subprocess.run(["ffmpeg","-v","error","-i",str(src),"-metadata:s:v:0","rotate=90","-c","copy",str(rotated)],check=True)
    rotated.replace(src)
    clip["info"]["source_hash"] = render.fingerprint(src)
    assert oriented(timeline.source(clip)[1]) == (180,320)
    dest = tmp_path/"rotated-result.mp4"
    media.compose(clip,None,dest,False,lambda _:None,recipe("manual","1:1",(180,320),crop="0:0:96:96"))
    assert render.probe(dest)["rotation"] == 0
    assert colors(dest,.2,96,96)[40] == 0

@pytest.mark.parametrize("previous",["split","camera_switch"])
def test_original_composition_and_per_cut_seam(clip,previous,tmp_path):
    clip["info"][previous] = True
    frame = recipe("original",ratio="9:16")
    frame.overrides["other"] = View(mode="gaming-split",facecam_roi="0:0:80:40",top_ratio=.5)
    sequence = [PART,Cut(id="other",first=0,stop=15)]
    info = timeline.program_info(clip,sequence,frame)
    assert info["panel_tops"] == [0,0,160]
    assert info["layouts"]["main"] is None
    assert info["layouts"]["other"].top == 160
    output = tmp_path/"mixed.mp4"
    media.compose(clip,sequence,output,False,lambda _:None,frame)
    assert colors(output,2.2,180,320)[70] == 1
    assert colors(output,1.2,180,320)[160] == 2
    assert render.probe(output)["duration"] == 2500
    with pytest.raises(ValueError):
        timeline.program_info(clip,[Cut(id="unknown",first=30,stop=40)],frame)


def test_missing_and_foreign_views(clip):
    frame = recipe()
    frame.overrides["unknown"] = View()
    with pytest.raises(ValueError,match="tidak ditemukan"):
        timeline.program_info(clip,None,frame)
    timeline.source(clip)[0].write_bytes(b"replaced")
    with pytest.raises(ValueError,match="hilang"):
        timeline.program_info(clip,None,recipe())
    assert timeline.program_info(clip,None) == clip["info"]
