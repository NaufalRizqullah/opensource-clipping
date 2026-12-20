"""Kinetic typography affects only the burned-in captions."""

import json
from pathlib import Path
import re

import pytest


AGENT = Path(__file__).resolve().parents[1] / "extension/agent/starwish/opensource-clipping"
POP = dict(kata_utama="rsud", style="khusus", scale_level=2, animasi="bounce_pop")
RISE = dict(kata_utama="UGD", style="utama", scale_level=1, animasi="stagger_up")


@pytest.fixture(autouse=True)
def agent(monkeypatch):
    monkeypatch.syspath_prepend(str(AGENT))
    import kinetic

    # CI doesn't have the font files downloaded by the agent workspace.
    monkeypatch.setattr(kinetic, "_width", lambda name, text, size: len(text) * size / 2)


@pytest.fixture
def timed():
    from caption_timing import Cue, Word

    return Cue(0, 1.5, "RSUD itu UGD?", (Word(0, .4, "RSUD"), Word(.5, .8, " itu"), Word(.8, 1.5, " UGD?")))


@pytest.mark.parametrize("main,hook", [(True, True), (True, False), (False, True), (False, False)])
def test_plain_uses_separate_intro_and_main_timing(tmp_path, timed, main, hook):
    from caption_timing import Cue, shift_cue, write_captions

    cues = [timed, shift_cue(timed, 2), Cue(4, 5, "No word timings")]
    srt, ass = tmp_path / "clip.srt", tmp_path / "clip.ass"
    write_captions(cues, srt, ass, "HORMOZI", subtitle_mode="plain")
    reference = srt.read_bytes(), ass.read_bytes()
    counts = write_captions(cues, srt, ass, "HORMOZI", subtitle_mode="plain",
                            advanced_text=main, advanced_text_hook=hook, hook_duration=2,
                            typography_plan=[POP, RISE])
    assert counts == (3, 2) and srt.read_bytes() == reference[0]
    if not main and not hook:
        assert ass.read_bytes() == reference[1]
    text = ass.read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if line.startswith("Dialogue:")]
    assert lines[-1].endswith(",,No word timings")
    for offset, enabled in ((0, hook), (2, main)):
        events = [line for line in lines if line.startswith(f"Dialogue: 0,0:00:0{offset}.")]
        if enabled:
            assert len(events) == 3
            assert r"\fnAnton" in events[0] and r"\t(0,80," in events[0] and r"\t(80,150," in events[0]
            assert f"0:00:0{offset}.50" in events[1] and events[1].endswith("}itu")
            assert r"\fnMontserrat" in events[2] and r"\move(" in events[2]
            assert events[2].endswith("}UGD?")
        else:
            assert len(events) == 1 and events[0].endswith(",,RSUD itu UGD?")


def test_karaoke_stays_visible_and_only_highlights_active_word(tmp_path, timed):
    from caption_timing import write_captions

    ass = tmp_path / "clip.ass"
    write_captions([timed], tmp_path / "clip.srt", ass, "STORYTELLER",
                   advanced_text=True, typography_plan=[POP, RISE])
    text = ass.read_text(encoding="utf-8")
    assert r"\move(" not in text and r"\t(" not in text
    assert r"\fnLora\b1" in text and r"\fnInter\b0" in text
    active = [line.split(",")[1:3] for line in text.splitlines() if r"\1c&H00FFFF&" in line]
    assert active == [["0:00:00.00", "0:00:00.40"], ["0:00:00.50", "0:00:00.80"],
                      ["0:00:00.80", "0:00:01.50"]]


@pytest.mark.parametrize("advanced", [False, True])
def test_karaoke_windows_match_through_overlap_and_pause(tmp_path, advanced):
    from caption_timing import Cue, Word, write_captions

    cue = Cue(0, 3, "satu dua tiga", (Word(0, 1.2, "satu"), Word(1, 1.5, " dua"), Word(2.0, 3, " tiga")))
    ass = tmp_path / "clip.ass"
    write_captions([cue], tmp_path / "clip.srt", ass, "HORMOZI", advanced_text=advanced)
    active = [line.split(",")[1:3] for line in ass.read_text(encoding="utf-8").splitlines()
              if line.startswith("Dialogue:") and r"\1c&H00FFFF&" in line]
    assert sorted(active) == [["0:00:00.00", "0:00:01.00"], ["0:00:01.00", "0:00:01.50"],
                              ["0:00:02.00", "0:00:03.00"]]


def test_long_word_fits_at_bounce_peak_and_escapes_ass(tmp_path):
    from caption_timing import Cue, Word, write_captions

    text = "A" * 48
    cue = Cue(0, 2, text, (Word(0, 1, text), Word(1, 2, r" {\p1}")))
    ass = tmp_path / "clip.ass"
    write_captions([cue], tmp_path / "clip.srt", ass, "CINEMATIC", subtitle_mode="plain",
                   advanced_text=True, typography_plan=[dict(POP, kata_utama=text)])
    track = ass.read_text(encoding="utf-8")
    assert r"\p1" not in track and "｛＼p1｝" in track
    peak = int(re.search(r"\\t\(0,80,\\fscx(\d+)", track)[1])
    assert peak / 100 * 48 * 30 <= 640


@pytest.mark.parametrize("bad", [
    {"advanced_text": 1}, {"advanced_text_hook": "true"}, {"typography_plan": None},
    {"typography_plan": [POP, dict(POP, kata_utama="RSUD")]},
    {"typography_plan": [dict(POP, scale_level=True)]}, {"typography_plan": [dict(POP, scale_level=4)]},
    {"typography_plan": [dict(POP, kata_utama="two words")]}, {"typography_plan": [dict(POP, style=r"\p1")]},
    {"typography_plan": [dict(POP, animasi="flash")]}, {"typography_plan": [dict(POP, extra=True)]},
    {"typography_plan": [dict(POP, kata_utama=str(i)) for i in range(7)]},
])
def test_harness_rejects_invalid_plans_before_workspace(bad):
    import harness
    with pytest.raises(ValueError):
        harness.requested_video(bad)


def test_qwen_can_only_return_actual_timed_keywords(timed):
    import kinetic

    words = kinetic.candidates([timed, timed])
    assert words == ["RSUD", "UGD"]
    assert [p["kata_utama"] for p in kinetic.local_plan(words)] == words

    class Model:
        def complete(self, messages, schema, budget):
            assert budget == 512
            fields = schema["properties"]["clips"]["items"]["properties"]
            assert fields["typography_plan"]["items"]["properties"]["kata_utama"]["enum"] == words
            return {"typography_plan": [RISE, RISE, dict(POP, kata_utama="unspoken")]}

    assert kinetic.choose_plan({"words": words, "dialogue": timed.text}, Model()) == [RISE]


@pytest.mark.parametrize("response,expected", [
    ("invalid", None), ("[]", None), (json.dumps([dict(POP, kata_utama="unknown")]), None),
    (json.dumps([RISE]), [RISE]),
])
def test_workspace_checks_the_worker_result(tmp_path, monkeypatch, timed, response, expected):
    import workspace_job

    def complete(command, *, input, **kwargs):
        assert command[-1] == "typography"
        assert json.loads(input) == {"words": ["RSUD", "UGD"], "dialogue": timed.text}
        Path(command[-2]).write_text(response, encoding="utf-8")

    monkeypatch.setattr(workspace_job.subprocess, "run", complete)
    assert workspace_job.plan_typography([timed], tmp_path) == expected


def test_fresh_job_uses_selector_for_each_enabled_clip(tmp_path, monkeypatch, timed):
    import workspace_job

    source = tmp_path / "input"
    source.mkdir()
    (source / "source.mp4").touch()
    monkeypatch.setattr(workspace_job, "prepare_transcript", lambda *a: ([timed], "id", "whisper_cpu"))

    def capture(source, stage, start, end, **settings):
        assert settings["plan_selector"] is workspace_job.plan_typography
        assert settings["advanced_text"] and not settings["advanced_text_hook"]
        assert settings["captions"] == [timed]
        return {"index": settings["index"]}

    monkeypatch.setattr(workspace_job, "render_interval", capture)
    workspace_job.process(source, tmp_path / "out", None, ranges=[{"start": 0, "end": 2}], advanced_text=True)
    assert json.loads((tmp_path / "out/metadata.json").read_text())["index"] == 1


@pytest.mark.parametrize("mode,hook,plan,expected", [
    ("off", True, None, 0), ("plain", False, None, 0), ("plain", True, [], 0), ("plain", True, None, 1),
])
def test_selector_runs_only_for_enabled_sections(tmp_path, monkeypatch, timed, mode, hook, plan, expected):
    import render

    source = tmp_path / "source.mp4"
    source.touch()
    monkeypatch.setattr(render, "probe", lambda _: {"streams": [{"index": 0, "codec_type": "video", "duration": "4"}]})
    calls = []

    def select(cues, stage):
        calls.append(cues)
        return [POP]

    def intercept(*args, **kwargs):
        raise render.RenderError("Intercepted encode")

    monkeypatch.setattr(render, "run_media", intercept)
    with pytest.raises(render.RenderError, match="Intercepted encode"):
        render.render_interval(source, tmp_path, 0, 4, captions=[timed], subtitle_mode=mode,
                               hook={"start": 0, "end": 1.5} if hook else None, advanced_text_hook=True,
                               typography_plan=plan, plan_selector=select)
    assert len(calls) == expected
    if expected:
        assert calls == [[timed]]
    assert (tmp_path / "clip.srt").is_file()
    assert (tmp_path / "clip.ass").exists() == (mode != "off")
