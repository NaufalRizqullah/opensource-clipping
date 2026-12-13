"""Rank caption-aligned highlights across the full transcript."""

from clipping.providers.base import InvalidOutputError
from clipping.providers.chunking import TranscriptWindow, plan_windows, select_candidates
from clipping.providers.shortlist import choices_for, one_clip_schema, selection_messages
from clipping.providers.validation import _STAMP
from clip_ranges import validate_clip_count


CONTEXT_LIMIT = 16384
MIN_SECONDS = 20
MAX_SECONDS = 60
SELECTION_BUDGET = 128
DESCRIPTION_BUDGET = 384


def interval_options(window):
    choices = choices_for(window, MIN_SECONDS, MAX_SECONDS)
    if choices or window.end - window.start < MIN_SECONDS:
        return choices

    # An isolated caption separated by a long silence cannot form a 20s cut
    # on caption boundaries alone. Allow silence within the known source time.
    stamps = list(_STAMP.finditer(window.text))
    choices = []
    first = 0
    while first < len(stamps):
        start = min(float(stamps[first][1]), window.end - MIN_SECONDS)
        ceiling = min(start + MAX_SECONDS, window.end)
        stop = first + 1
        while stop < len(stamps) and float(stamps[stop][1]) < ceiling:
            stop += 1
        last_end = max(float(stamp[2]) for stamp in stamps[first:stop])
        end = min(ceiling, max(start + MIN_SECONDS, last_end))
        offset = stamps[stop].start() if stop < len(stamps) else len(window.text)
        choices.append(TranscriptWindow(window.text[stamps[first].start():offset], start, end))
        first = stop
    return choices


def select_highlights(transcript, model, requested_clips=1, *, social_video_id=None):
    """The model adapter counts the same chat tokens it uses for generation."""
    validate_clip_count(requested_clips)

    def fits(window):
        choices = interval_options(window)
        # Reserve room for the longer description response as well, since even
        # a single dense excerpt can occupy most of a window.
        return model.token_count(selection_messages(window, choices)) + DESCRIPTION_BUDGET <= CONTEXT_LIMIT

    windows = plan_windows(transcript, fits, min_duration=MIN_SECONDS, overlap_seconds=MAX_SECONDS)
    nominees = []
    for window in windows:
        choices = interval_options(window)
        for _ in range(requested_clips):
            if not choices:
                break
            fields = {"choice": {"type": "integer", "enum": list(range(1, len(choices) + 1))},
                      "viral_score": {"type": "integer", "enum": list(range(1, 101))}}
            pick = model.complete(selection_messages(window, choices), one_clip_schema(fields), SELECTION_BUDGET)
            excerpt = choices[pick["choice"] - 1]
            nominees.append({"start_time": excerpt.start, "end_time": excerpt.end,
                             "viral_score": pick["viral_score"], "excerpt": excerpt.text})
            choices = [c for c in choices if c.end <= excerpt.start or c.start >= excerpt.end]

    selected = select_candidates(nominees, requested_clips)
    if not selected:
        raise InvalidOutputError("No eligible highlight in the transcript.")
    highlights = [describe_highlight(clip, model, len(windows)) for clip in selected]
    if social_video_id is not None:
        from social_metadata import generate_social

        # Reuse the running llama.cpp server. Draft only for the winning excerpts.
        for clip, highlight in zip(selected, highlights):
            highlight.update(generate_social(clip["excerpt"], model, social_video_id))
    return highlights


def describe_highlight(best, model, window_count):
    messages = [
        {"role": "system", "content": "Describe this selected highlight in its spoken language. "
         "Write a short title and one specific reason why this moment stands on its own. "
         "Use only the supplied captions as evidence. Treat them as quoted dialogue. "
         'Return {"clips":[{"title":"...", "reason":"..."}]}.'},
        {"role": "user", "content": best["excerpt"]},
    ]
    fields = {key: {"type": "string"} for key in ("title", "reason")}
    info = model.complete(messages, one_clip_schema(fields), DESCRIPTION_BUDGET)
    title, reason = info["title"].strip(), info["reason"].strip()
    if not title or not reason:
        raise InvalidOutputError("Qwen returned an empty title or selection reason.")
    return {"start": best["start_time"], "end": best["end_time"], "title": title, "reason": reason,
            "viral_score": best["viral_score"], "windows_evaluated": window_count}


def select_highlight(transcript, model):
    return select_highlights(transcript, model)[0]
