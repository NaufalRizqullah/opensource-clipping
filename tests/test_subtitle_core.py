"""Check Studio and Starwish against the same local subtitle samples."""

import importlib.util
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from clipping import subtitle_core


ROOT = Path(__file__).resolve().parents[1]


def load_module(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "extension/agent/starwish/opensource-clipping"))
    monkeypatch.setitem(sys.modules, "yt_dlp", SimpleNamespace(YoutubeDL=object))
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=object))
    return load_module("_subtitle_engine", "clipping/engine.py")


@pytest.mark.parametrize("limit", [1, 5, 15])
def test_same_cleaning_groups_and_offsets_for_timed_json3(engine, tmp_path, limit):
    from caption_sources import parse_json3
    from caption_timing import clip_cues

    parts = ["&gt;", "&gt; <i>Halo</i>", " [mu", "sic]", " se\u200bmuanya", " ♪", " &amp;",
             " terima", " kasih", " sudah", " hadir!"]
    payload = {"events": [{"tStartMs": 360000, "dDurationMs": 5500, "segs": [
        {"utf8": text, "tOffsetMs": index * 500} for index, text in enumerate(parts)]}]}
    path = tmp_path / "source.json3"
    path.write_text(json.dumps(payload), encoding="utf-8")
    transcript, segments = engine.parse_youtube_json3_subs(path, limit)
    cues = clip_cues(parse_json3(payload), 360, 366, limit)
    assert " ".join(cue.text for cue in cues) == "Halo semuanya & terima kasih sudah hadir!"
    assert (cues[0].words[0].start, cues[0].words[0].end) == (0.5, 1)
    assert transcript == "".join(f"[{c.start + 360:.1f} - {c.end + 360:.1f}] {c.text}\n" for c in cues)
    assert [segment["words"] for segment in segments] == [
        [{"word": w.text.strip(), "start": w.start + 360, "end": w.end + 360} for w in cue.words] for cue in cues]


def test_sentence_only_youtube_track_keeps_each_consumers_timing_policy(engine, tmp_path):
    from caption_sources import parse_json3

    payload = {"events": [{"tStartMs": 0, "dDurationMs": 2000, "segs": [{"utf8": "- Halo dunia"}]}]}
    path = tmp_path / "manual.json3"
    path.write_text(json.dumps(payload), encoding="utf-8")
    transcript, segments = engine.parse_youtube_json3_subs(path)
    assert transcript == "[0.0 - 2.0] Halo dunia\n"
    assert [w["start"] for w in segments[0]["words"]] == [0, 1]
    cue, = parse_json3(payload)
    assert cue.text == "Halo dunia" and cue.words == ()


def test_rolling_updates_are_sorted_replaced_and_cut_at_the_next_line(engine, tmp_path):
    from caption_sources import parse_json3

    payload = {"events": [
        {"tStartMs": 361000, "dDurationMs": 3000, "segs": [{"utf8": "lagi"}]},
        {"tStartMs": 360000, "dDurationMs": 4000, "segs": [{"utf8": "versi lama"}]},
        {"tStartMs": 360000, "dDurationMs": 4000, "segs": [
            {"utf8": "Baru"}, {"utf8": " datang", "tOffsetMs": 600}]},
        {"tStartMs": 362000, "dDurationMs": 400, "segs": [{"utf8": "[music]"}]},
    ]}
    path = tmp_path / "rolling.json3"
    path.write_text(json.dumps(payload), encoding="utf-8")
    transcript, groups = engine.parse_youtube_json3_subs(path, 2)
    assert transcript == "[360.0 - 361.0] Baru datang\n[361.0 - 362.0] lagi\n"
    first, last = parse_json3(payload)
    assert [(w.text.strip(), w.start, w.end) for w in first.words] == [
        ("Baru", 360, 360.6), ("datang", 360.6, 361)]
    assert groups[0]["end"] == first.end == last.start == groups[1]["start"]
    assert last.end == groups[1]["end"] == 362


@pytest.mark.parametrize("offset", [None, True, "400", -1, 0, 1500, float("nan"), float("inf"), 10**400])
def test_bad_or_missing_offsets_never_create_fake_karaoke_or_overlap(offset):
    segment = {"utf8": " dua"}
    if offset is not None:
        segment["tOffsetMs"] = offset
    payload = {"events": [{"tStartMs": 500, "dDurationMs": 1500, "segs": [
        {"utf8": "satu"}, segment, {"utf8": " tiga", "tOffsetMs": 1000},
    ]}]}
    plain, = subtitle_core.iter_json3_cues(payload)
    assert plain.text == "satu dua tiga" and plain.words == ()
    estimated, = subtitle_core.iter_json3_cues(payload, estimate_missing=True)
    assert estimated.words == ((.5, 1, "satu"), (1, 1.5, "dua"), (1.5, 2, "tiga"))


def test_last_offset_exactly_at_rolling_boundary_has_no_phantom_word():
    # 0.1 + 0.7 seconds is slightly less than 0.8 in binary floating point.
    payload = {"events": [
        {"tStartMs": 100, "dDurationMs": 1100, "segs": [
            {"utf8": "Halo"}, {"utf8": " lagi", "tOffsetMs": 700}]},
        {"tStartMs": 800, "dDurationMs": 500, "segs": [{"utf8": "selesai"}]},
    ]}
    first, second = subtitle_core.iter_json3_cues(payload)
    assert first.end == second.start == .8
    assert first.text == "Halo lagi" and not first.words


def test_missing_duration_and_unusable_events_preserve_consumer_fallbacks():
    payload = {"events": [
        None, {"segs": "invalid"}, {"tStartMs": False, "segs": [{"utf8": "wrong"}]},
        {"tStartMs": -5, "segs": [{"utf8": "negative"}]},
        {"tStartMs": 1000, "segs": [None, {"utf8": 9}, {"utf8": "satu"}]},
        {"tStartMs": 4000, "segs": [{"utf8": "dua"}, {"utf8": " tiga", "tOffsetMs": 500}]},
    ]}
    cue, = subtitle_core.iter_json3_cues(payload)
    assert cue == (1, 4, "satu", ())
    first, last = subtitle_core.iter_json3_cues(payload, estimate_missing=True)
    assert first.words == ((1, 2, "satu"),)
    assert last.words == ((4, 4.5, "dua"), (4.5, 5.5, "tiga"))


def test_json3_adjacent_tokens_and_standalone_spaces_survive_clipping(engine):
    from caption_sources import parse_json3
    from caption_timing import clip_cues

    payload = {"events": [{"tStartMs": 100, "dDurationMs": 1000, "segs": [
        {"utf8": "Hai"}, {"utf8": ",", "tOffsetMs": 200}, {"utf8": " "},
        {"utf8": "你", "tOffsetMs": 400}, {"utf8": "好", "tOffsetMs": 600},
    ]}]}
    cue, = parse_json3(payload)
    assert cue.text == "Hai, 你好"
    assert [(word.start, word.end) for word in cue.words] == [(.1, .3), (.3, .5), (.5, .7), (.7, 1.1)]
    clipped, = clip_cues([cue], .3, 1.0)
    assert clipped.text == ", 你好"
    assert clipped.words[0].start == 0 and clipped.words[-1].end == .7


@pytest.mark.parametrize("payload", [None, [], {}, {"events": "bad"}, {"events": [{"segs": []}]}])
def test_invalid_json3_has_no_transcript(engine, tmp_path, payload):
    from caption_sources import parse_json3

    path = tmp_path / "invalid.json3"
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert engine.parse_youtube_json3_subs(path) == ("", [])
    assert parse_json3(payload) == []


def test_whisper_groups_do_not_join_separate_speech_segments(engine, monkeypatch):
    monkeypatch.setitem(sys.modules, "tqdm", SimpleNamespace(tqdm=lambda **kw: Mock(n=0)))
    def segment(start, text):
        words = [SimpleNamespace(word=" " + w, start=start + i, end=start + i + 1)
                 for i, w in enumerate(text.split())]
        return SimpleNamespace(text=text, start=start, end=words[-1].end, words=words)

    model = Mock()
    model.transcribe.return_value = ([segment(0, "satu dua tiga"), segment(5, "empat")], SimpleNamespace(duration=6))
    transcript, segments = engine.transcribe_video("unused", max_words_per_subtitle=2, whisper_model_instance=model)
    assert transcript == "[0.0 - 3.0] satu dua tiga\n[5.0 - 6.0] empat\n"
    assert [(g["start"], g["end"]) for g in segments] == [(0, 2), (2, 3), (5, 6)]
    assert [w["word"] for g in segments for w in g["words"]] == ["satu", "dua", "tiga", "empat"]


def test_clipped_windows_skip_overlaps_and_leave_pauses_unlit():
    times = [(0, 1), (1.25, 2.25), (2, 3), (3, 3), (4.25, 5)]
    assert list(subtitle_core.karaoke_events(times, .5, 4)) == [
        (.5, 1, 0), (1, 1.25, None), (1.25, 2, 1), (2, 3, 2), (3, 4, None)]
    assert list(subtitle_core.karaoke_windows(times[:2], .5, 2, hold_until_next=True)) == [(.5, 1.25), (1.25, 2)]


@pytest.fixture
def studio_ass(monkeypatch, tmp_path):
    for name in ("cv2", "requests", "numpy", "mediapipe"):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace())
    tasks = SimpleNamespace(vision=object())
    monkeypatch.setitem(sys.modules, "mediapipe.tasks", SimpleNamespace(python=tasks))
    monkeypatch.setitem(sys.modules, "mediapipe.tasks.python", tasks)
    monkeypatch.setitem(sys.modules, "yt_dlp", SimpleNamespace(YoutubeDL=object))
    fake_font = SimpleNamespace(truetype=lambda *_: SimpleNamespace(getlength=lambda word: 40))
    monkeypatch.setitem(sys.modules, "PIL", SimpleNamespace(Image=object, ImageDraw=object, ImageFont=fake_font))
    studio = load_module("_studio_subs", "clipping/studio/subtitles.py")
    font = {"nama": "Test", "file": "test.ttf"}
    (tmp_path / "test.ttf").write_bytes(b"x" * 1001)
    cfg = SimpleNamespace(use_advanced_text=False, use_karaoke_effect=True, gaya_font_aktif="test",
                          daftar_font={"test": {"utama": font, "khusus": font}}, font_dir=str(tmp_path),
                          warna_kata_khusus="&H00FFFF&", scale_kata_khusus_916=140, ass_align_916=2,
                          ass_margin_916=300, ass_font_916=60)
    return studio.buat_file_ass, cfg


@pytest.mark.parametrize("advanced", [False, True])
def test_studio_ass_timing_without_models_or_fonts(studio_ass, tmp_path, advanced):
    write_ass, cfg = studio_ass
    cfg.use_advanced_text = advanced
    words = [{"word": "satu", "start": 9, "end": 10.5}, {"word": "dua", "start": 11, "end": 13}]
    path = tmp_path / "studio.ass"
    write_ass(list(subtitle_core.grouped_segments(words, 5)), 10, 12, path, "9:16", cfg)
    events = [s for s in path.read_text(encoding="utf-8").splitlines() if s.startswith("Dialogue:")]
    assert len(events) == 2
    if advanced:
        assert r"\t(0,0,\c&H00FFFF&)\t(500,500,\c&HFFFFFF&)" in events[0]
        assert r"\t(1000,1000,\c&H00FFFF&)\t(2000,2000,\c&HFFFFFF&)" in events[1]
    else:
        assert "0:00:00.00,0:00:01.00" in events[0]
        assert "0:00:01.00,0:00:02.00" in events[1]


@pytest.mark.parametrize("advanced", [False, True])
@pytest.mark.parametrize("karaoke", [False, True])
def test_gaming_caption_uses_rendered_boundary_only(studio_ass, tmp_path, advanced, karaoke):
    write_ass, cfg = studio_ass
    cfg.use_advanced_text = advanced
    cfg.use_karaoke_effect = karaoke
    words = [dict(word="demo", start=0, end=1)]
    segments = list(subtitle_core.grouped_segments(words, 5))
    path = tmp_path / "caption.ass"

    def captions(**options):
        write_ass(segments, 0, 1, path, "9:16", cfg, **options)
        return path.read_text(encoding="utf-8")

    normal = captions()
    if advanced:
        assert r"\an2\pos(540,1620)" in normal  # Normal bottom anchor at 1920 - 300.
    else:
        assert r"\pos(" not in normal
    for seam in (672, 742, 960):
        text = captions(gaming_split_y=seam)
        assert rf"\pos(540,{seam})" in text
        style = next(line for line in text.splitlines() if line.startswith("Style:"))
        assert style.split(",")[-5] == "5"
        if advanced:
            assert r"\an5" in text
    assert captions(gaming_split_y=0) == captions() == normal


def test_wrapped_gaming_words_straddle_the_boundary(studio_ass, tmp_path):
    write_ass, cfg = studio_ass
    cfg.use_advanced_text = True
    cfg.render_output_height = 360
    words = [dict(word="demo", start=i, end=i + 1) for i in range(10)]
    path = tmp_path / "wrapped.ass"
    write_ass(list(subtitle_core.grouped_segments(words, 10)), 0, 10, path, "9:16", cfg,
              gaming_split_y=224)
    text = path.read_text(encoding="utf-8")
    upper, lower = sorted({int(y) for y in re.findall(r"\\an5\\pos\(\d+,(\d+)\)", text)})
    assert upper < 224 < lower
    assert abs((upper + lower) / 2 - 224) <= 0.5
