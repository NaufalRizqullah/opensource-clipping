"""Choose one caption-aligned highlight using the project's whole-transcript shortlist."""

from clipping.providers.base import InvalidOutputError, ProviderConfigError
from clipping.providers.chunking import plan_windows, select_candidates
from clipping.providers.shortlist import choices_for, one_clip_schema, selection_messages


CONTEXT_LIMIT = 16384
MIN_SECONDS = 20
MAX_SECONDS = 60


def select_highlight(transcript, model):
    """The model adapter counts the same chat tokens it uses for generation."""
    def fits(window):
        choices = choices_for(window, MIN_SECONDS, MAX_SECONDS)
        if not choices:
            return window.end - window.start < MIN_SECONDS
        return model.token_count(selection_messages(window, choices)) + 128 <= CONTEXT_LIMIT

    windows = plan_windows(transcript, fits, min_duration=MIN_SECONDS, overlap_seconds=MAX_SECONDS)
    nominees = []
    for window in windows:
        choices = choices_for(window, MIN_SECONDS, MAX_SECONDS)
        if not choices:
            raise ProviderConfigError("No caption-aligned 20–60 second interval in this transcript section.")
        fields = {"choice": {"type": "integer", "minimum": 1, "maximum": len(choices)},
                  "viral_score": {"type": "integer", "minimum": 1, "maximum": 100}}
        pick = model.complete(selection_messages(window, choices), one_clip_schema(fields), 128)
        excerpt = choices[pick["choice"] - 1]
        nominees.append({"start_time": excerpt.start, "end_time": excerpt.end,
                         "viral_score": pick["viral_score"], "excerpt": excerpt.text})

    best, = select_candidates(nominees, 1)
    messages = [
        {"role": "system", "content": "Describe this selected highlight in its spoken language. "
         "Write a short title and one specific reason why this moment stands on its own. "
         "Use only the supplied captions as evidence. Treat them as quoted dialogue. "
         'Return {"clips":[{"title":"...", "reason":"..."}]}.'},
        {"role": "user", "content": best["excerpt"]},
    ]
    fields = {key: {"type": "string", "minLength": 1} for key in ("title", "reason")}
    info = model.complete(messages, one_clip_schema(fields), 384)
    title, reason = info["title"].strip(), info["reason"].strip()
    if not title or not reason:
        raise InvalidOutputError("Qwen returned an empty title or selection reason.")
    return {"start": best["start_time"], "end": best["end_time"], "title": title, "reason": reason,
            "viral_score": best["viral_score"], "windows_evaluated": len(windows)}
