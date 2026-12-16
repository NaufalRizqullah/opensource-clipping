"""Narration settings and intro timing for Studio and isolated renderers."""

import math
from typing import NamedTuple


FPS = 30
AUDIO_RATE = 48000
LANGUAGES = ("id", "en")
STYLES = {
    "summary": {
        "id": "Beri konteks singkat dan menarik dengan satu detail dari percakapan.",
        "en": "Introduce the actual topic with one concrete detail.",
    },
    "analysis": {
        "id": "Soroti detail yang mengejutkan atau jelaskan kenapa momen ini penting.",
        "en": "Point out a specific contrast or surprising detail in the dialogue.",
    },
    "reaction": {
        "id": "Berikan reaksi spontan dengan pertanyaan singkat tentang percakapan ini.",
        "en": "React conversationally with a short question about the dialogue.",
    },
    "lesson": {
        "id": "Tarik satu pelajaran yang didukung oleh ucapan pembicara.",
        "en": "Highlight one takeaway explicitly supported by the speakers.",
    },
}


def style_instruction(style, language):
    """Keep the Studio fallback for older configurations."""
    return STYLES.get(style, STYLES["analysis"])["en" if language == "en" else "id"]


def dialogue_text(lines, *, limit=None):
    """Join retained dialogue. A bounded prompt keeps both ends of the clip."""
    text = " ".join(line.strip() for line in lines if line and line.strip())
    if limit and len(text) > limit:
        separator = " … "
        head = (limit - len(separator)) // 2
        return text[:head] + separator + text[-(limit - len(separator) - head):]
    return text


def studio_dialogue(segments, intervals):
    """Use absolute word timestamps for JSON3/Whisper and text for untimed lines."""
    def retained(item):
        return any(float(item["end"]) > start and float(item["start"]) < end
                   for start, end in intervals)

    lines = []
    for segment in segments:
        if not retained(segment):
            continue
        words = segment.get("words") or []
        if words and all("start" in w and "end" in w for w in words):
            lines.extend(w["word"] for w in words if retained(w))
        else:
            lines.append(segment.get("text") or " ".join(w["word"] for w in words))
    return dialogue_text(lines)


def duration_frames(seconds, *, tail_frames):
    """Round up once so the last syllable and the requested tail both fit."""
    if not math.isfinite(seconds) or seconds <= 0 or type(tail_frames) is not int or tail_frames < 0:
        raise ValueError("Invalid voiceover duration.")
    return max(1, math.ceil(seconds * FPS - 1e-8)) + tail_frames


def studio_frames(seconds, segments):
    """Studio keeps half a second after speech and a five-second last resort."""
    if seconds is None:
        if not segments:
            return 5 * FPS
        seconds = float(segments[-1]["end"])
    return duration_frames(seconds, tail_frames=FPS // 2)


class Phrase(NamedTuple):
    first: int
    stop: int


def phrase_timing(counts, sample_rate):
    """Position speech in WAV samples. Round the full intro, never each phrase."""
    spans = []
    cursor = 0
    for count in counts:
        if count <= 0:
            raise ValueError("Empty voiceover phrase.")
        first = cursor + samples_for_frames(4, sample_rate)
        cursor = first + count
        spans.append(Phrase(first, cursor))
    if not spans:
        raise ValueError("No voiceover phrases.")
    return spans, duration_frames(cursor / sample_rate, tail_frames=7)


def samples_for_frames(frames, rate=AUDIO_RATE):
    if type(frames) is not int or frames < 0 or rate <= 0 or rate % FPS:
        raise ValueError("Invalid voiceover frame count or audio rate.")
    return frames * (rate // FPS)


def narration_filter(frames):
    """Prepare exactly one frame-aligned stereo track, including any trailing silence."""
    return (f"aresample={AUDIO_RATE},aformat=channel_layouts=stereo,apad,"
            f"atrim=end_sample={samples_for_frames(frames)},asetpts=N/SR/TB")
