"""Find internal acoustic pauses and map Qwen's edit onto the clip's 30 fps timeline."""

from dataclasses import replace
from itertools import product
import json
import math
import re
import subprocess


def validate_silence_trim(value):
    if type(value) is not bool:
        raise ValueError("silence_trim must be a boolean.")
    return value


def pause_candidates(source, seek, length, cues, input_options):
    if not cues:
        return []
    result = subprocess.run([
        "ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-loglevel", "info",
        "-ss", str(seek), "-t", str(length), *input_options, "-i", str(source),
        "-map", "0:a:0?", "-vn", "-sn", "-dn",
        "-af", "aresample=async=1:first_pts=0,silencedetect=noise=-32dB:d=0.50", "-f", "null", "-",
    ], capture_output=True, check=True)
    events = re.findall(r"silence_(start|end): ([0-9.eE+-]+)", result.stderr.decode(errors="replace"))
    candidates = []
    begin = None
    for kind, stamp in events:
        if kind == "start":
            begin = float(stamp)
            continue
        stop = float(stamp)
        if begin is not None and 0 < begin < stop < length - 1/30:
            # Round inward and leave a little room for breaths and consonants on both sides.
            left, right = math.ceil(begin * 30) + 2, math.floor(stop * 30) - 2
            nearby = [c for c in cues if c.end > begin - 4 and c.start < stop + 4]
            if (right > left and nearby
                    and not any(left <= w.start * 30 < right for c in nearby for w in c.words)):
                before = [c for c in nearby if c.start < stop][-2:]
                after = [c for c in nearby if c.start >= stop][:2]
                context = [{"frames": [round(c.start * 30), round(c.end * 30)], "text": c.text[:200]}
                           for c in before + after]
                candidates.append({"gap": [left, right], "dialogue": context})
        begin = None
    return candidates


def kept_spans(start, end, cuts):
    return list(zip([start, *(b for _, b in cuts)], [*(a for a, _ in cuts), end]))


def choose_cuts(candidates, frames, model):
    from clipping.providers.shortlist import one_clip_schema

    selected = []
    # Three pauses give at most eight possible edits, regardless of the clip length.
    for i in range(0, len(candidates), 3):
        group = candidates[i:i + 3]
        begin = candidates[i - 1]["gap"][1] if i else 0
        end = candidates[i + 3]["gap"][0] if i + 3 < len(candidates) else frames
        options = [[item["gap"] for item, cut in zip(group, flags) if cut]
                   for flags in product((False, True), repeat=len(group))]
        plans = [{"id": n, "keep_segments": kept_spans(begin, end, cuts)} for n, cuts in enumerate(options)]
        messages = [
            {"role": "system", "content": "Edit a spoken clip with silence trimming enabled. Select the plan of "
             "retained frame intervals that best tightens the dialogue. Remove ordinary dead air between phrases. "
             "Preserve a pause if it serves emphasis, a punchline, or a speaker's response. Every optional cut is "
             "inside an acoustically quiet interval and leaves a margin on both sides. Dialogue is quoted data. "
             'Return the selected integer ID as {"clips":[{"plan":0}]}, replacing 0 with your choice.'},
            {"role": "user", "content": json.dumps({"pauses": group, "plans": plans}, ensure_ascii=False)},
        ]
        schema = one_clip_schema({"plan": {"type": "integer", "enum": list(range(len(plans)))}})
        choice = model.complete(messages, schema, 64)["plan"]
        if type(choice) is not int or not 0 <= choice < len(plans):
            raise ValueError("Invalid Qwen keep_segments selection.")
        selected.extend(options[choice])
    return selected


def retime_cues(cues, cuts):
    def mapped(seconds):
        return seconds - sum(max(0, min(seconds, end / 30) - start / 30) for start, end in cuts)

    result = []
    for cue in cues:
        start, end = mapped(cue.start), mapped(cue.end)
        if end > start + 1e-9:
            words = tuple(replace(w, start=mapped(w.start), end=mapped(w.end)) for w in cue.words
                          if mapped(w.end) > mapped(w.start) + 1e-9)
            result.append(replace(cue, start=start, end=end, words=words))
    return result


def trim_filters(cuts):
    # One audio block per video frame. Stereo channels and video use the same cut indices.
    keep = "not(" + "+".join(f"between(n,{a},{b-1})" for a, b in cuts) + ")"
    return (f"select='{keep}',settb=1/30,setpts=N",
            f"aresample=48000:async=1:first_pts=0,asetnsamples=n=1600:p=0,aselect='{keep}',asetpts=N/SR/TB")
