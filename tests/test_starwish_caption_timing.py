from pathlib import Path
import struct
import sys
from types import SimpleNamespace
import wave

import pytest


@pytest.fixture
def timing(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "extension/agent/starwish/opensource-clipping"))
    import caption_timing

    return caption_timing


@pytest.mark.parametrize("limit,sizes", [(1, [1] * 16), (5, [5, 5, 5, 1]), (15, [15, 1])])
def test_timed_word_limit_applies_to_hook_main_and_srt(timing, tmp_path, limit, sizes):
    from clip_ranges import hook_timeline

    words = tuple(timing.Word(i / 4, (i + 1) / 4, f" w{i}") for i in range(16))
    source = [timing.Cue(0, 4, "".join(w.text for w in words), words), timing.Cue(4, 5, "keep this phrase")]
    local = timing.clip_cues(source, 0, 5, limit)
    if limit == 5:
        assert local == timing.clip_cues(source, 0, 5)
    timeline = hook_timeline([{"start": 0, "end": 4}], 5, flash_frames=4)
    result = timing.prepend_hook_cues(local, timeline, limit)
    assert [len(c.words) for c in result] == [*sizes, *sizes, 0]
    assert result[len(sizes)].start == pytest.approx(4 + 4 / 30)
    assert result[-1].text == "keep this phrase"
    assert [w.text.strip() for c in result for w in c.words] == [f"w{i}" for i in range(16)] * 2
    for mode in ("karaoke", "plain", "off"):
        srt = tmp_path / f"{mode}.srt"
        counts = timing.write_captions(result, srt, tmp_path / f"{mode}.ass", subtitle_mode=mode)
        assert counts == (len(result), len(result) - 1)
        assert [b.splitlines()[2] for b in srt.read_text().strip().split("\n\n")] == [c.text for c in result]


def test_hook_rebases_intersecting_words_and_shifts_the_full_original(timing):
    from clip_ranges import hook_timeline
    cue = timing.Cue(1, 4, "a b c", (timing.Word(1, 2, "a"), timing.Word(2, 3, " b"),
                                     timing.Word(3, 4, " c")))
    intro, main = timing.prepend_hook_cues([cue], hook_timeline([{"start": 2.5, "end": 3.5}], 4))
    assert (intro.start, intro.end, intro.text) == (0, 1, "b c")
    assert intro.words == (timing.Word(0, 0.5, "b"), timing.Word(0.5, 1, " c"))
    assert (main.start, main.end, main.text) == (2, 5, "a b c")
    assert [w.start for w in main.words] == [2, 3, 4]
    assert cue.start == 1


@pytest.mark.parametrize(("style", "normal", "accent"), [
    ("DEFAULT", "Montserrat Black", "Montserrat Medium"), ("STORYTELLER", "Inter", "Lora"),
    ("HORMOZI", "Montserrat", "Anton"), ("CINEMATIC", "Roboto", "Bebas Neue"),
])
def test_presets_share_srt_and_render_safe_thumbnail_title(timing, tmp_path, style, normal, accent):
    cues = [timing.Cue(0, 1, "word", (timing.Word(0.2, 0.8, "word"),))]
    srt, ass = tmp_path / "clip.srt", tmp_path / "clip.ass"
    timing.write_captions(cues, srt, ass)
    baseline = srt.read_bytes()
    timing.write_captions(cues, srt, ass, style)
    assert srt.read_bytes() == baseline
    styled = ass.read_text(encoding="utf-8")
    assert "WrapStyle: 1\n" in styled
    assert (f"Style: Default,{normal},60,&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,"
            "0,0,0,0,100,100,0,0,1,3,2.5,2,40,40,300,1\n") in styled
    assert r"{\1c&H00FFFF&}word{\r}" in styled
    assert r"\fn" not in styled and r"\fs" not in styled
    cover = tmp_path / "cover.ass"
    timing.write_thumbnail_title(cover, r"A {\pos(0,0)} title", style)
    text = cover.read_text(encoding="utf-8")
    assert f"Style: Default,{accent}," in text and r"{\pos" not in text and "title" in text
    title_style = next(line for line in text.splitlines() if line.startswith("Style:"))
    assert title_style.split(",")[7] == ("-1" if style == "STORYTELLER" else "0")


def test_job_and_range_presets_include_studio_and_keep_classic(timing):
    from clipping.config import DAFTAR_FONT
    from clip_ranges import normalize_ranges
    import yaml

    agent = Path(timing.__file__).with_name("agent.yaml")
    properties = yaml.safe_load(agent.read_text(encoding="utf-8"))["inputs"]["params"]["properties"]
    expected = {"CLASSIC", *DAFTAR_FONT}
    assert properties["font_style"]["default"] == "CLASSIC"
    assert set(properties["font_style"]["enum"]) == set(timing.FONT_STYLES) == expected
    range_style = properties["ranges"]["items"]["properties"]["font_style"]
    assert set(range_style["enum"]) == expected
    for style in expected:
        interval = {"start": 1, "end": 3, "font_style": style}
        assert normalize_ranges([interval]) == [interval]
    with pytest.raises(ValueError, match="font_style"):
        timing.validate_font_style("unknown")


def test_subtitle_modes_share_srt_and_plain_uses_one_styled_event_per_cue(timing, tmp_path):
    cues = [
        timing.Cue(0, 2, "hello {world}", (timing.Word(0.2, 0.8, "hello"), timing.Word(1.2, 2, " {world}"))),
        timing.Cue(3, 4, "cue without word times"),
        timing.Cue(4.133333333333331, 4.133333333333335, "berarti",
                   (timing.Word(4.133333333333331, 4.133333333333335, "berarti"),)),
    ]
    for mode in ("karaoke", "plain", "off"):
        srt = tmp_path / f"{mode}.srt"
        counts = timing.write_captions(cues, srt, tmp_path / f"{mode}.ass", "HORMOZI", subtitle_mode=mode)
        assert counts == (2, 1)
        assert len(srt.read_text(encoding="utf-8").strip().split("\n\n")) == counts[0]
    assert len({p.read_bytes() for p in tmp_path.glob("*.srt")}) == 1
    assert not (tmp_path / "off.ass").exists()
    karaoke = (tmp_path / "karaoke.ass").read_text(encoding="utf-8")
    plain = (tmp_path / "plain.ass").read_text(encoding="utf-8")
    assert "Style: Default,Montserrat," in plain
    assert plain.count("Dialogue:") == 2 and r"{\1c" not in plain
    assert "0:00:00.00,0:00:02.00,Default,,0,0,0,,hello ｛world｝" in plain
    assert karaoke.count(r"{\1c") == 2
    assert "0:00:03.00,0:00:04.00,Default,,0,0,0,,cue without word times" in karaoke


@pytest.mark.parametrize("ratio,default_size,low_size", [
    ("9:16", (1080, 1920), (480, 854)), ("16:9", (1920, 1080), (854, 480)),
    ("1:1", (1080, 1080), (480, 480)), ("3:4", (1080, 1440), (480, 640)),
    ("4:5", (1080, 1350), (480, 600)),
])
def test_export_dimensions(timing, ratio, default_size, low_size):
    assert timing.render_dimensions(ratio) == default_size
    assert timing.render_dimensions(ratio, 480) == low_size
    for short_edge in (360, 720, 1440, 2160):
        size = timing.render_dimensions(ratio, short_edge)
        assert min(size) == short_edge and all(side % 2 == 0 for side in size)


def test_source_export_uses_actual_short_edge_and_requested_ratio(timing):
    assert timing.render_dimensions("9:16", "source", source_size=(3840, 2160)) == (2160, 3840)
    assert timing.render_dimensions("16:9", "source", source_size=(1440, 2560)) == (2560, 1440)
    assert timing.render_dimensions("1:1", "source", source_size=(960, 541)) == (540, 540)
    with pytest.raises(ValueError, match="source"):
        timing.render_dimensions("9:16", "source")


@pytest.mark.parametrize("ratio,width,height", [
    ("9:16", 720, 1280), ("16:9", 1280, 720), ("1:1", 720, 720),
    ("3:4", 720, 960), ("4:5", 720, 900),
])
def test_ratio_sizes_ass_and_cover_without_changing_srt(timing, tmp_path, ratio, width, height):
    cue = timing.Cue(0.5, 2, "Ready")
    srt, ass, cover = (tmp_path / name for name in ("clip.srt", "clip.ass", "cover.ass"))
    timing.write_captions([cue], srt, ass, "HORMOZI")
    baseline = srt.read_bytes()
    timing.write_captions([cue], srt, ass, "HORMOZI", ratio)
    timing.write_thumbnail_title(cover, "Crisis Request for Help", "HORMOZI", ratio)
    assert srt.read_bytes() == baseline
    for path in (ass, cover):
        assert f"PlayResX: {width}\nPlayResY: {height}\n" in path.read_text(encoding="utf-8")
    if ratio == "16:9":
        header = ass.read_text(encoding="utf-8")
        assert "Style: Default,Montserrat,53," in header and ",2,26,26,46,1\n" in header


@pytest.mark.parametrize("rate,frames", [(16000, (-32768, -16384, 0, 16384, 32767)), (16000, ()), (8000, (0,))])
def test_whisper_consumes_normalized_pcm_without_reopening_media(timing, monkeypatch, tmp_path, rate, frames):
    np = pytest.importorskip("numpy")
    from caption_sources import WhisperTranscriber

    wav_path = tmp_path / "asr.wav"
    with wave.open(str(wav_path), "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(struct.pack(f"<{len(frames)}h", *frames))

    def transcribe(samples, **options):
        assert isinstance(samples, np.ndarray) and samples.dtype == np.float32
        np.testing.assert_array_equal(samples, [-1, -0.5, 0, 0.5, 32767 / 32768])
        assert options == dict(language=None, task="transcribe", word_timestamps=True, vad_filter=True, beam_size=3)
        return [SimpleNamespace(text=" Hello", start=0, end=0.4, words=[])], SimpleNamespace(language="en")

    worker = WhisperTranscriber()
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=None))
    if rate != 16000:
        with pytest.raises(ValueError, match="16 kHz"):
            worker.transcribe(wav_path)
    elif not frames:
        assert worker.transcribe(wav_path) == ([], None)
    else:
        worker.model = SimpleNamespace(transcribe=transcribe)
        assert worker.transcribe(wav_path) == ([timing.Cue(0, 0.4, "Hello")], "en")


@pytest.mark.parametrize("device,precision", [("cuda", "float16"), ("cpu", "int8")])
def test_whisper_medium_auto_uses_available_device(timing, monkeypatch, tmp_path, device, precision):
    pytest.importorskip("numpy")
    from caption_sources import WhisperTranscriber

    loads = []
    def load_model(path, **options):
        loads.append((path, options))
        return SimpleNamespace(model=SimpleNamespace(device=device, compute_type=precision),
                               transcribe=lambda *args, **kw: ([], SimpleNamespace(language="en")))

    monkeypatch.setitem(sys.modules, "ctranslate2", SimpleNamespace(get_cuda_device_count=lambda: int(device == "cuda")))
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=load_model))
    wav_path = tmp_path / "asr.wav"
    with wave.open(str(wav_path), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(struct.pack("<h", 100))

    worker = WhisperTranscriber()
    assert worker.source == "none"
    worker.transcribe(wav_path)
    worker.transcribe(wav_path)
    assert loads == [("/opt/whisper-medium", dict(device="auto", compute_type=precision,
                                                 cpu_threads=2, local_files_only=True))]
    assert worker.source == f"whisper_{device}"


def test_youtube_markup_split_across_fragments_keeps_word_times(timing, tmp_path):
    from caption_sources import parse_json3

    fragments = [("&gt;", 0), ("&gt; Go", 300), (" [mus", 800), ("ic]", 1100), (" now!", 2400)]
    cue, = parse_json3({"events": [{"tStartMs": 360000, "dDurationMs": 3000,
        "segs": [{"utf8": text, "tOffsetMs": offset} for text, offset in fragments]}]})
    assert cue.text == "Go now!"
    assert [(w.text.strip(), w.start, w.end) for w in cue.words] == [
        ("Go", 360.3, 360.8), ("now!", 362.4, 363.0)]
    srt, ass = tmp_path / "clip.srt", tmp_path / "clip.ass"
    timing.write_captions(timing.clip_cues([cue], 360, 363), srt, ass)
    assert srt.read_text() == "1\n00:00:00,300 --> 00:00:03,000\nGo now!\n\n"
    assert "[mus" not in ass.read_text(encoding="utf-8")


def test_youtube_manual_dialogue_and_annotation_only_transitions(timing):
    from caption_sources import parse_json3

    entries = [
        (0, "&lt;i&gt;[screaming] Ah, [ __ ] Ah. Turn around.&lt;/i&gt;"),
        (1000, "[music] ♪"),
        (2000, ">> GET IN THE CAR.\n- I paid 2 > 1."),
        (3000, "[ __ ]"),
    ]
    cues = parse_json3({"events": [{"tStartMs": ms, "dDurationMs": 2000, "segs": [{"utf8": text}]}
                                    for ms, text in entries]})
    assert cues == [timing.Cue(0, 1, "Ah, Ah. Turn around."), timing.Cue(2, 3, "GET IN THE CAR. I paid 2 > 1.")]


def test_absolute_word_timings_clip_and_rebase_at_minute_six(timing):
    W, C = timing.Word, timing.Cue
    text = "Before partial, hello after"
    words = (W(359, 359.5, "Before"), W(359.8, 360.5, " partial"),
             W(360.5, 360.6, ","), W(360.8, 362.5, " hello"), W(362.5, 363, " after"))
    cue, = timing.clip_cues([C(359, 363, text, words)], 360, 362)
    assert cue.text == "partial, hello"
    assert (cue.start, cue.end) == (0.0, 2.0)
    assert cue.words[0] == W(0.0, 0.5, "partial")
    assert cue.words[-1].start == pytest.approx(0.8)
    assert cue.words[-1].end == 2.0
    assert timing.clip_cues([C(360, 361, "old"), C(362, 363, "later")], 361, 362) == []


def test_actual_pause_in_word_timing_has_plain_text(timing, tmp_path):
    W, C = timing.Word, timing.Cue
    cues = timing.clip_cues([C(100, 103, "one two", (W(100, 101, "one"), W(102, 103, " two")))], 100, 103)
    srt, ass = tmp_path / "sub.srt", tmp_path / "sub.ass"
    timing.write_captions(cues, srt, ass)
    assert srt.read_text(encoding="utf-8") == "1\n00:00:00,000 --> 00:00:03,000\none two\n\n"
    lines = [line for line in ass.read_text(encoding="utf-8").splitlines() if line.startswith("Dialogue:")]
    assert len(lines) == 3
    assert "0:00:00.00,0:00:01.00" in lines[0]
    assert r"{\1c&H00FFFF&}one{\r}" in lines[0]
    assert "0:00:01.00,0:00:02.00" in lines[1] and lines[1].endswith(",,one two")
    assert "0:00:02.00,0:00:03.00" in lines[2]
    assert r"{\1c&H00FFFF&} two{\r}" in lines[2]


def test_replayed_words_untimed_duplicates_and_spacing(timing):
    W, C = timing.Word, timing.Cue
    repeat = C(1, 2, "こんにちは", (W(1, 1.5, "こん"), W(1.5, 2, "にちは")))
    cues = [repeat, repeat, C(3, 5, "hello"), C(4, 6, "hello"), C(5, 7, "hello world")]
    assert [(cue.start, cue.end, cue.text) for cue in timing.clip_cues(cues, 0, 7)] == [
        (1, 2, "こんにちは"), (3, 5, "hello"), (5, 7, "hello world")]


def test_no_ass_injection_or_guessed_word_timestamps(timing, tmp_path):
    phrase = r"Keep {\pos(2,3)} <i>text</i>\N"
    cue, = timing.clip_cues([timing.Cue(0.5, 2, phrase)], 1, 3)
    assert (cue.start, cue.end, cue.words) == (0, 1, ())
    srt, ass = tmp_path / "sub.srt", tmp_path / "sub.ass"
    timing.write_captions([cue], srt, ass)
    line, = [line for line in ass.read_text(encoding="utf-8").splitlines() if line.startswith("Dialogue:")]
    assert r"\pos" not in line and r"\N" not in line and r"\1c" not in line
    assert "&lt;i&gt;text&lt;/i&gt;" in srt.read_text(encoding="utf-8")
    timing.write_captions([], srt, ass)
    assert not srt.read_bytes()
    assert "Dialogue:" not in ass.read_text(encoding="utf-8")
