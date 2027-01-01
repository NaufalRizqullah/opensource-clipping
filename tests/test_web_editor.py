"""Offline editor invariants. FFmpeg integration cases run inside the Docker test image."""
import shutil
import subprocess
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from clipping import hook_core
from web.api.editor import render, store
from web.api.editor.captions import Draft, Style, Word, compile_ass, fonts, parse_srt
from web.api.editor.capture import Capture, project, timeline, transcript

media_test = pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="needs ffmpeg")
INFO = dict(width=360, height=640, duration=5000, audio=None)
SRT = "1\r\n00:00:01,000 --> 00:00:03,000\r\nCoba ini!\r\n\r\n2\r\n00:00:04,000 --> 00:00:05,000\r\nTes"


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setenv("OSC_EDITOR_ROOT", str(tmp_path / "editor"))
    store.initialize()
    return store.uid()


def test_srt_source_trim_unicode_and_injection():
    words = parse_srt("\ufeff"+SRT, 1500, 3000)
    assert [(w.text,w.start,w.end) for w in words] == [("Coba",0,500), ("ini!",500,1500)]
    assert all(w.estimated for w in words)
    words[0].text = "hèlo\n" + r"{\pos(0,0)}\N"
    output = compile_ass(Draft(words=words), dict(INFO,seam=284))
    assert r"\pos(180,284)" in output and r"{\pos(0,0)}" not in output and "hèlo\\N" in output
    assert "\nDialogue:" not in compile_ass(Draft(style=Style(enabled=False),words=words), INFO)
    assert "\nDialogue:" not in compile_ass(Draft(), INFO)
    assert parse_srt(SRT.replace("Coba ini!", "Coba\nini!"), 0, 5000)[0].text == "Coba\n"
    with pytest.raises(ValueError):
        parse_srt("malformed", 0, 3000)
    with pytest.raises(ValueError):
        Draft(words=words[::-1]).validate_time(2000)
    with pytest.raises(ValueError):
        Draft(words=[words[1]]).validate_time(1000)


def test_long_words_wrap_without_changing_text_or_timing():
    token = Word(text="Terpanjang"*8, start=1500, end=2400)
    ass = compile_ass(Draft(words=[token]), INFO)
    assert r"\N" in ass and token.text == "Terpanjang"*8
    assert "0:00:01.50,0:00:02.40" in ass


@pytest.mark.parametrize("preset", ["HORMOZI","DEFAULT","STORYTELLER","CINEMATIC"])
def test_ass_deterministic_uses_all_presets(preset):
    assert preset in fonts()
    style = Style(preset=preset, words_per_group=15, karaoke=False, x=40, y=50, position="custom")
    draft = Draft(style=style, words=parse_srt(SRT,0,5000))
    ass = compile_ass(draft,INFO)
    assert ass.count("Dialogue:") == 2
    assert ass == compile_ass(Draft.model_validate_json(draft.model_dump_json()),INFO)
    assert r"\pos(144,320)" in ass
    style.words_per_group = 1
    assert compile_ass(draft,INFO).count("Dialogue:") == 3


def test_generation_scope_conflicts_retry_and_stale_export(db):
    clip = db
    draft = Draft(words=parse_srt(SRT,0,5000))
    store.publish(clip,"a",store.uid(),1,INFO,draft)
    store.publish(store.uid(),"a",store.uid(),1,INFO,draft)
    assert len(store.generations("a")) == 2
    with pytest.raises(HTTPException) as err:
        store.get("b",clip)
    assert err.value.status_code == 404
    item = store.get("a",clip)
    eid, fresh = store.queue(clip,0,"abc")
    assert fresh and store.queue(clip,0,"abc") == (eid,False)
    assert store.job_busy("a")
    with pytest.raises(HTTPException):
        store.queue(clip,0,"duplicate")
    for version in range(200):
        draft.words[0].text = "Ubah" + str(version)
        store.save(item,version,draft)
    with pytest.raises(HTTPException) as conflict:
        store.save(item,1,draft)
    assert conflict.value.status_code == 409
    store.initialize()
    assert store.task(clip,eid)["status"] == "interrupted"
    retry, fresh = store.queue(clip,0,"retry",eid)
    assert fresh and store.task(clip,retry)["snapshot"] == store.task(clip,eid)["snapshot"]
    store.update_task(retry,"succeeded",100)
    current = store.get("a",clip)
    assert current["active"] is None and current["version"] == 200
    assert current["draft"]["words"][0]["text"] == "Ubah199"
    assert store.restore(current,retry,200)["draft"].words[0].text == "Coba"
    assert not store.job_busy("a")


def test_hook_trim_voice_and_repeat_do_not_share_word_ids():
    source = transcript([dict(start=10,end=14,text="Satu dua tiga empat")])
    voice = transcript([dict(start=0,end=1,text="Halo")])
    config = dict(main="m",hook="h",voice="v",bounds=(10,14),spans=[(0,30),(90,120)],
                  hook_bounds=(10,11),custom_hook=False)
    program = timeline(["h","g","v","m"],[1000,200,1000,2000],hook_spans=[],**config)
    words = project(program,4200,source,voice)
    assert [(w.text,w.start,w.end) for w in words] == [
        ("Satu",0,1000), ("Halo",1200,2200), ("Satu",2200,3200), ("empat",3200,4200)]
    assert len({w.id for w in words}) == 4
    spans = [hook_core.PlaybackSpan(0,10,11,1,6)]
    program = timeline(["h","m"],[1200,2000],hook_spans=spans,**config)
    assert [p["kind"] for p in program] == ["hook_v2","flash","main","main"]
    assert project(program,3200,source,[])[0].start == 1200


def sample(path, audio=False):
    args = ["ffmpeg","-v","error","-y","-f","lavfi","-i","color=c=blue:s=360x640:d=2:r=30"]
    if audio:
        args += ["-f","lavfi","-i","sine=frequency=400:duration=2","-c:a","aac"]
    subprocess.run([*args,"-c:v","libx264","-pix_fmt","yuv420p",str(path)],check=True)


@media_test
@pytest.mark.parametrize("hidden",[True,False])
def test_capture_and_export_real_media(tmp_path,db,hidden):
    from web.api.editor.tasks import _export
    from threading import Event
    render.check_tools()
    source = tmp_path / "video.mp4"
    sample(source,audio=not hidden)
    initial = tmp_path / "initial.mp4"
    shutil.copyfile(source,initial)
    main = tmp_path / "main.ts"
    subprocess.run(["ffmpeg","-v","error","-i",str(source),"-c","copy",str(main)],check=True)
    engine = Capture("job")
    engine.source(source,[dict(start=0,end=2,text="Halo Dunia")],"json3")
    cfg = SimpleNamespace(no_subs=hidden,gaya_font_aktif="HORMOZI",use_karaoke_effect=True,
                          use_advanced_text=True,use_advanced_text_on_hook=False,max_kata_per_subtitle=4)
    row = dict(rank=1,status="success",effective_top_ratio=.4,typography_plan=[{"kata_utama":"Halo"}])
    engine.finalize(cfg,row,initial,[main],main=main,voice=None,hook=None,bounds=(0,2),spans=[],
                    hook_bounds=(0,1),hook_spans=[],custom_hook=False,voice_segments=[],
                    overlays=[],speakers=[],split=False,bgm=None)
    clip_id = engine.publish(row)["editor_id"]
    engine.finish()
    folder = store.clip_dir(clip_id)
    item = store.get("job",clip_id)
    assert item["info"]["seam"] == 256
    assert len(item["draft"]["words"]) == 2
    assert render.fingerprint(source) == render.fingerprint(folder/"master.mp4")
    original = render.fingerprint(initial)
    neighbor = store.uid()
    other = store.clip_dir(neighbor)
    other.mkdir()
    shutil.copyfile(source,other/"original.mp4")
    store.publish(neighbor,"job",item["generation"],2,item["info"],Draft())
    neighbor_hash = render.fingerprint(other/"original.mp4")
    assert original == render.fingerprint(folder/"original.mp4")
    assert (original == render.fingerprint(source)) == hidden
    previous = None
    for i in range(2):
        draft = Draft.model_validate(item["draft"])
        draft.style.enabled = True
        draft.words[1].text = "Klip" + str(i)
        store.save(item,i,draft)
        eid,_ = store.queue(clip_id,i+1,store.uid())
        _export(item,eid,Event())
        assert store.task(clip_id,eid)["status"] == "succeeded"
        result = folder / (eid+".mp4")
        assert render.probe(result)["audio"] == (None if hidden else "aac")
        assert original == render.fingerprint(folder/"original.mp4")
        assert neighbor_hash == render.fingerprint(other/"original.mp4")
        assert store.get("job",neighbor)["version"] == 0
        assert render.fingerprint(result) != previous
        previous = render.fingerprint(result)
        expected = compile_ass(draft, item["info"])
        assert expected == (folder/"versions"/eid/"captions.ass").read_text()
        assert render.preview(folder/"master.mp4",expected,1500).startswith(b"\x89PNG")
    eid,_ = store.queue(clip_id,2,store.uid())
    event = Event()
    event.set()
    _export(item,eid,event)
    assert store.task(clip_id,eid)["status"] == "cancelled"
    assert not (folder / (eid+".mp4")).exists()


@media_test
@pytest.mark.parametrize("v2", [False, True])
def test_web_generation_capture_with_gaming_hook_and_smart_trim(tmp_path, db, monkeypatch, v2):
    for module in ("cv2", "mediapipe.tasks.python.vision", "yt_dlp", "PIL", "requests"):
        pytest.importorskip(module)
    from clipping import studio
    from web.api import config_adapter
    engine = studio._core
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config_adapter, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(engine, "buat_thumbnail", lambda *args: None)
    monkeypatch.setattr(engine, "siapkan_glitch_video", lambda *args, **kwargs: None)
    monkeypatch.setattr(engine, "buat_file_ass", lambda *args, **kwargs: pytest.fail("double burn"))
    monkeypatch.setattr(engine, "siapkan_font_tipografi", lambda *args: pytest.fail("external font"))
    source = tmp_path / "uploads" / "stream.mp4"
    source.parent.mkdir()
    subprocess.run(["ffmpeg","-v","error","-f","lavfi","-i","color=blue:s=1280x720:r=30:d=2",
                    "-f","lavfi","-i","sine=f=440:r=48000:d=2","-c:v","libx264","-threads","1",
                    "-preset","ultrafast","-c:a","aac",str(source)],check=True)
    opts = dict(layout="gaming-split",facecam_roi="24:240:320:180",top_ratio=0.4,game_crop="1:1",
                render_height="360",use_auto_bgm=False,use_broll=False,use_hook_glitch=True,
                video_sharpen=True,hook_v2=v2,upload_filename=source.name)
    cfg = config_adapter.build_config_from_payload(opts,"test")
    clip = dict(start_time=0.25,end_time=1.65,hook_start_time=0.25,hook_end_time=0.75,
                keep_segments=[dict(start_time=0.25,end_time=0.75),dict(start_time=1.15,end_time=1.65)])
    if v2:
        clip["hook_v2"] = {"items":[dict(start_time=t,end_time=t+0.5) for t in (1.0,0.25)]}
    dialogue = [dict(start=.25,end=1.65,words=[dict(start=.25,end=.75,word="awal"),
                dict(start=.8,end=1.1,word="hilang"),dict(start=1.15,end=1.65,word="akhir")])]
    capture = cfg.editor_capture = Capture("test")
    capture.source(source,dialogue,"whisper")
    encoder = {"name":"CPU","args":["-c:v","libx264","-threads","1","-preset","ultrafast"]}
    row = engine.proses_klip(1,clip,"9:16",None,dialogue,cfg,encoder)
    assert row["status"] == "success", row.get("error")
    item = store.get("test",capture.publish(row)["editor_id"])
    capture.finish()
    assert item["info"]["seam"] > 0
    assert [w["text"] for w in item["draft"]["words"]] == (["awal","akhir"] if v2 else ["awal","awal","akhir"])
    assert item["info"]["parts"][-1]["kind"] == "main"
    assert item["info"]["audio"] == "aac"
    assert item["info"]["parts"][0]["kind"] == ("hook_v2" if v2 else "hook")

    # Hook and main footage share one camera plan. Flashes keep their rendered frames.
    from web.api.editor import media, timeline as edl
    from web.api.editor.framing import Framing, View
    assert item["info"]["layout"]["requested_roi"] == "24:240:320:180"
    recipe = Framing(source_width=1280, source_height=720, ratio="9:16", render_height="360",
                     default=View(mode="gaming-split",facecam_roi="0:0:360:144",auto_facecam_height=True))
    output = tmp_path/"reframed.mp4"
    media.compose(item,None,output,False,lambda _:None,recipe)
    revised = edl.program_info(item,None,recipe)
    assert revised["panel_tops"][0] == revised["panel_tops"][-1] == 144
    render.verify(output,item["info"]["duration"],revised)
