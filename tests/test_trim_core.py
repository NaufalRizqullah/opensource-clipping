"""Shared Studio and Starwish timing, with no model or service calls."""

import json
from pathlib import Path
import runpy
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from clipping import trim_core as trim


@pytest.fixture(autouse=True)
def agent(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "extension/agent/starwish/opensource-clipping"))


def test_fractional_source_range_round_trips_between_worker_studio_and_replay(tmp_path, monkeypatch):
    import reuse
    import workspace_job as job
    from caption_timing import Cue

    start, end = 192.297, 231.998
    gaps = [[30, 45], [101, 139]]
    monkeypatch.setattr(job, "probe", lambda path: {"streams": [{"codec_type": "audio"}]})
    monkeypatch.setattr(job, "pause_candidates", lambda *args: [{"gap": pair} for pair in gaps])
    def worker(command, **kw):
        Path(command[2]).write_text(json.dumps(gaps))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(job, "run_worker", worker)
    cuts, saved = job.plan_trim("source.mp4", start, end, [Cue(0, 1, "awal")], tmp_path)
    assert cuts == gaps
    assert saved["keep_segments"][0] == {"start_time": start, "end_time": 193.297}
    assert saved["keep_segments"][-1]["end_time"] == end
    frames = trim.frame_count(end - start)
    studio = trim.segment_frames(saved["keep_segments"], start, end)
    assert studio == [(0, 30), (45, 101), (139, frames)]
    assert reuse._cuts(saved, start, end) == trim.removed_spans(studio, frames) == [tuple(g) for g in gaps]
    assert trim.removed_seconds(cuts) == pytest.approx(53 / 30)


def test_studio_can_remove_outer_edges_but_saved_pause_edits_keep_them():
    segments = [{"start_time": 11, "end_time": 13}, {"start_time": 14, "end_time": 16}]
    spans = trim.segment_frames(segments, 10, 17)
    assert trim.removed_spans(spans, 210) == [(0, 30), (90, 120), (180, 210)]
    with pytest.raises(ValueError):
        trim.segment_frames(segments, 10, 17, internal_only=True)


@pytest.mark.parametrize("bad", [
    [], [(0, 2), (1, 4)], [(0, 1), (1.01, 4)], [(0, 3), (2, 2.5), (3.5, 4)],
    [(0, 1), (2, 2.001), (3, 4)], [(0, float("nan")), (2, 4)], [(False, 4)], [(0, 5)],
])
def test_replay_rejects_invalid_source_and_frame_intervals(bad):
    from reuse import _cuts, RenderError

    saved = {"silence_trim": True, "keep_segments": [{"start_time": a, "end_time": b} for a, b in bad]}
    with pytest.raises(RenderError, match="keep_segments"):
        _cuts(saved, 0, 4)


def test_cue_and_word_edges_collapse_at_the_same_position_without_leaking_deleted_text():
    from caption_timing import Cue, Word

    words = (Word(.5, 1.25, "halo"), Word(1.25, 1.75, " hapus"), Word(1.75, 3, " dunia"))
    cues = [Cue(.5, 3, "halo hapus dunia", words), Cue(1.2, 1.9, "hilang")]
    cuts = [(30, 60)]
    edited, = trim.retime_cues(cues, cuts)
    assert edited == Cue(.5, 2, "halo dunia", (Word(.5, 1, "halo"), Word(1, 2, " dunia")))
    original, = trim.retime_cues(cues, cuts, before_video_trim=True)
    assert original == Cue(.5, 3, "halo dunia", (words[0], words[2]))
    assert cues[0].text == "halo hapus dunia"
    studio = [{"start": .5, "end": 3, "words": [
        {"start": w.start, "end": w.end, "word": w.text.strip()} for w in words]}]
    retained = [w["word"] for start, end in ((0, 1), (2, 3))
                for line in trim.segment_dialogue(studio, start, end) for w in line["words"]]
    assert " ".join(retained) == edited.text


def test_seek_and_caption_clock_agree_at_multiple_splices_and_after_hook():
    cuts = [(30, 60), (90, 105)]
    assert trim.source_time(1, cuts) == 2
    assert trim.source_time(2, cuts) == 3.5
    assert trim.source_time(2.75, cuts) == 4.25
    assert trim.frame_count(192.3 - 192) == 9
    from caption_timing import Cue
    intro = 102
    cues = [Cue(0, 1, "hook"), Cue(6.9, 7.4, "setelah jeda")]
    initial, last = trim.retime_cues(cues, [(intro+a, intro+b) for a, b in cuts])
    assert initial == cues[0]
    assert (last.start, last.end) == pytest.approx((5.4, 5.9))


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
@pytest.mark.parametrize("narrated", [False, True])
def test_studio_two_cuts_share_the_starwish_clock_with_hook(tmp_path, monkeypatch, narrated):
    for name in ("mediapipe.tasks.python.vision", "cv2", "PIL", "requests", "yt_dlp"):
        pytest.importorskip(name)
    process = runpy.run_path(str(Path(trim.__file__).parent / "studio" / "core.py"))["proses_klip"]
    monkeypatch.chdir(tmp_path)

    def ffmpeg(*args):
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", *args], check=True, timeout=20)

    def crop(source, output, start, end, *args, **kwargs):
        # Keep the real Studio assembler, replacing only the face crop and font/cover work.
        ffmpeg("-ss", str(start), "-to", str(end), "-i", source, "-an", "-c:v", "mpeg4", output)

    monkeypatch.setitem(process.__globals__, "buat_video_hybrid", crop)
    monkeypatch.setitem(process.__globals__, "siapkan_font_tipografi", lambda *args: None)
    covers = []
    monkeypatch.setitem(process.__globals__, "buat_thumbnail",
                        lambda path, out, title, cfg, seconds: covers.append((path, seconds)))
    ffmpeg("-f", "lavfi", "-i", "color=navy:s=160x90:r=30", "-f", "lavfi", "-i", "sine=frequency=440",
           "-vf", "drawbox=color=red:t=fill:enable='between(n,60,74)+between(n,120,134)'",
           "-t", "7", "-c:v", "mpeg4", "-c:a", "aac", "source.mp4")
    cfg = SimpleNamespace(file_video_asli="source.mp4", outputs_dir=str(tmp_path), font_dir=str(tmp_path),
                          durasi_hook=3, hook_v2=True, use_hook_glitch=False, use_broll=False, no_subs=True,
                          video_sharpen=False, use_auto_bgm=False, render_output_height=90)
    clip = dict(start_time=1, end_time=6,
                keep_segments=trim.source_segments(1, 6, trim.kept_spans(0, 150, [(30, 45), (90, 105)])),
                hook_v2={"items": [dict(start_time=a, end_time=a+1) for a in (5, 1, 3)]})
    if narrated:
        ffmpeg("-f", "lavfi", "-i", "sine=f=880:r=24000:d=0.513", "voice.wav")
        clip["voiceover"] = {"audio_path": "voice.wav", "segments": []}
    result = process(1, clip, "16:9", None, [], cfg, {"name": "CPU", "args": ["-c:v", "libx264"]})
    assert result["status"] == "success", result.get("error")
    # 120 retained frames. The midpoint is 30 frames into segment two,
    # independent of the length of the hook and optional voice-over.
    assert covers == [("m_seg_silent_1_1.mp4", 1.0)]
    output = Path(result["video_path"])
    video, audio = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-of", "json", "-show_entries", "stream=start_time,nb_frames,duration",
        str(output)]))["streams"]
    # Studio reserves the 0.5 s tail even after the audio waveform has ended.
    frames = 222 + (31 if narrated else 0)
    assert int(video["nb_frames"]) == frames
    assert float(video["duration"]) == pytest.approx(frames / 30, abs=.001)
    ends = [float(s["start_time"]) + float(s["duration"]) for s in (video, audio)]
    assert abs(ends[0] - ends[1]) < 1 / trim.FPS
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(output), "-an", "-vf", "scale=8:8",
                                   "-fps_mode", "passthrough", "-pix_fmt", "gray", "-f", "rawvideo", "-"])
    if narrated:
        np = pytest.importorskip("numpy")
        pcm = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(output), "-vn",
                                       "-ar", "48000", "-ac", "1", "-f", "f32le", "-"])
        samples = np.frombuffer(pcm, "<f4")
        def tone(t):
            start = round(t * 48000)
            return 5 * np.argmax(abs(np.fft.rfft(samples[start:start + 9600])))
        assert tone(3.5) == 880 and tone(4.6) == 440
        assert max(abs(samples[4 * 48000:round(4.3 * 48000)])) < .001
        raw = raw[:102 * 64] + raw[133 * 64:]
    # Navy frames are dark. No red from the removed material should remain.
    assert [i for i in range(222) if min(raw[64*i:64*(i+1)]) > 50] == [
        *range(30, 34), *range(64, 68), *range(98, 102)]
