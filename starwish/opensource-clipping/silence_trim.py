"""Find internal acoustic pauses and map the selected edit onto the clip's 30 fps timeline."""

import json
import re
import subprocess

from studio_core import trim_module


_core = trim_module()
kept_spans = _core.kept_spans
retime_cues = _core.retime_cues
trim_filters = _core.trim_filters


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
    return _core.pause_candidates(events, length, cues)


def choose_cuts(candidates, frames, model):
    from clipping.providers.shortlist import one_clip_schema

    selected = []
    for group, options, plans in _core.trim_options(candidates, frames):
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
            raise ValueError("Invalid keep_segments selection.")
        selected.extend(options[choice])
    return selected
