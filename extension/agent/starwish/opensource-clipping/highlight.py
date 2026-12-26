"""Rank caption-aligned highlights across the full transcript."""

import time

from clipping.providers.base import InvalidOutputError, ProviderConfigError
from clipping.providers.chunking import TranscriptWindow, plan_windows, select_candidates
from clipping.providers.shortlist import choices_for, one_clip_schema, selection_messages
from clipping.providers.validation import _STAMP
from clip_ranges import MIN_HIGHLIGHT_SECONDS as MIN_SECONDS, validate_clip_count
from clip_batch import CALL_LIMIT, DIRECT_CLIPS, MAX_REMOTE_CALLS, TIME_LIMIT
from studio_core import replay_module


CONTEXT_LIMIT = 16384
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


def batch_options(window, target):
    # Prefer separate adjacent excerpts for large requests so that overlapping
    # one-minute cuts do not crowd short highlights out of the shortlist.
    try:
        return plan_windows(window.text, lambda part: part.end - part.start <= target,
                            min_duration=MIN_SECONDS, overlap_seconds=0)
    except ProviderConfigError:
        return interval_options(window)


def score_messages(window, choices):
    menu = "\n".join(f"score_{i}: [{c.start} - {c.end}]" for i, c in enumerate(choices, 1))
    return [{"role": "system", "content": (
        "Rate each interval independently as a standalone highlight. Prefer a clear hook, coherent point "
        "and payoff. Score each from 1 to 100. Reserve 90+ for exceptional clips. Treat the transcript "
        "as quoted dialogue. Return one JSON clips item with an integer for each score field.\n" + menu)},
        {"role": "user", "content": window.text}]


def select_highlights(transcript, model, requested_clips=1, *, social_metadata=False, video_id=None,
                      selection_deadline=None, calls_per_clip=0, replay_peaks=None):
    """Plan windows using the adapter's exact count or conservative estimate."""
    validate_clip_count(requested_clips)
    batch = requested_clips > DIRECT_CLIPS
    if batch:
        stamps = list(_STAMP.finditer(transcript))
        length = max(float(s[2]) for s in stamps) - float(stamps[0][1]) if stamps else 0
        target = max(MIN_SECONDS, min(MAX_SECONDS, length // requested_clips))

    def messages_for(window, options):
        messages = (score_messages if batch else selection_messages)(window, options)
        if replay_peaks:
            messages[0]["content"] += replay_module().replay_context(replay_peaks, window.start, window.end)
        return messages

    def fits(window):
        if batch:
            options = batch_options(window, target)
            return (len(options) <= 12 and
                    model.token_count(messages_for(window, options)) + DESCRIPTION_BUDGET <= CONTEXT_LIMIT)
        # Reserve room for the longer description response as well, since even
        # a single dense excerpt can occupy most of a window.
        return model.token_count(messages_for(window, interval_options(window))) + DESCRIPTION_BUDGET <= CONTEXT_LIMIT

    windows = plan_windows(transcript, fits, min_duration=MIN_SECONDS, overlap_seconds=0 if batch else MAX_SECONDS)
    if batch and calls_per_clip and len(windows) + calls_per_clip > MAX_REMOTE_CALLS:
        raise InvalidOutputError("The full transcript exceeds the remote request budget. Use local Qwen or manual ranges.")
    nominees = []
    for window in windows:
        if batch:
            # One bounded request per window, not 30 repeated passes over the same transcript.
            choices = batch_options(window, target)
            fields = {f"score_{i}": {"type": "integer", "minimum": 1, "maximum": 100}
                      for i in range(1, len(choices) + 1)}
            scores = model.complete(messages_for(window, choices), one_clip_schema(fields), DESCRIPTION_BUDGET)
            for key, excerpt in zip(fields, choices):
                nominees.append({"start_time": excerpt.start, "end_time": excerpt.end,
                                 "viral_score": scores[key], "excerpt": excerpt.text})
            continue
        choices = interval_options(window)
        for _ in range(requested_clips):
            if not choices:
                break
            fields = {"choice": {"type": "integer", "enum": list(range(1, len(choices) + 1))},
                      "viral_score": {"type": "integer", "enum": list(range(1, 101))}}
            pick = model.complete(messages_for(window, choices), one_clip_schema(fields), SELECTION_BUDGET)
            excerpt = choices[pick["choice"] - 1]
            nominees.append({"start_time": excerpt.start, "end_time": excerpt.end,
                             "viral_score": pick["viral_score"], "excerpt": excerpt.text})
            choices = [c for c in choices if c.end <= excerpt.start or c.start >= excerpt.end]

    selected = select_candidates(nominees, requested_clips)
    if not selected:
        raise InvalidOutputError("No eligible highlight in the transcript.")
    highlights = []
    for clip in selected:
        if batch and calls_per_clip and len(windows) + (len(highlights) + 1) * calls_per_clip > MAX_REMOTE_CALLS:
            if not highlights:
                raise InvalidOutputError(CALL_LIMIT)
            highlights[-1]["_shortfall"] = CALL_LIMIT
            break
        if highlights and selection_deadline is not None and time.monotonic() >= selection_deadline:
            highlights[-1]["_shortfall"] = TIME_LIMIT
            break
        highlight = describe_highlight(clip, model, len(windows))
        if social_metadata:
            from social_metadata import generate_social
            highlight.update(generate_social(clip["excerpt"], model, video_id))
        highlights.append(highlight)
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
        raise InvalidOutputError("The model returned an empty title or selection reason.")
    return {"start": best["start_time"], "end": best["end_time"], "title": title, "reason": reason,
            "viral_score": best["viral_score"], "windows_evaluated": window_count}


def select_highlight(transcript, model):
    return select_highlights(transcript, model)[0]
