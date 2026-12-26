"""Optional YouTube replay hints for highlight selection. No network or SDK imports."""

import math


MAX_PEAKS = 8


def _number(value):
    # Bound the size of both timestamps and prompt text, even for malformed metadata.
    return type(value) in (float, int) and 0 <= value < 1e9


def _markers(data):
    """Read the player's label windows, which yt-dlp omits from its heatmap."""
    updates = data["frameworkUpdates"]["entityBatchUpdate"]["mutations"]
    for update in updates:
        entity = update.get("payload", {}).get("macroMarkersListEntity", {})
        group = entity.get("markersList", {})
        if group.get("markerType") != "MARKER_TYPE_HEATMAP":
            continue
        for item in group.get("markersDecoration", {}).get("timedMarkerDecorations", []):
            start = item.get("visibleTimeRangeStartMillis")
            peak = item.get("decorationTimeMillis")
            end = item.get("visibleTimeRangeEndMillis")
            if all(_number(t) for t in (start, peak, end)) and start <= peak < end:
                yield peak / 1000, (start / 1000, end / 1000)


def extract_with_replay(ydl, url, *, download=False):
    """Use the existing extraction. Observe labels only on this downloader instance.

    The private hook is optional. Versions without it still return the public
    heatmap. Never retry or suppress a failure from the download itself.
    """
    markers = {}
    try:
        extractor = ydl.get_info_extractor("Youtube")
        original = extractor._extract_heatmap

        def capture(*args, **kwargs):
            result = original(*args, **kwargs)
            try:
                markers.update(_markers(args[0] if args else kwargs.get("data")))
            except (AttributeError, KeyError, TypeError, ValueError):
                pass  # The player response can change independently of yt-dlp.
            return result

        extractor._extract_heatmap = capture
    except (AttributeError, ImportError, KeyError, TypeError):
        extractor = None
    try:
        info = ydl.extract_info(url, download=download)
    finally:
        if extractor is not None:
            extractor._extract_heatmap = original
    return info, replay_peaks(info, markers)


def replay_peaks(info, markers=None):
    """Prioritize labeled ranges, then distinct above-average local maxima."""
    if not isinstance(info, dict) or not isinstance(info.get("heatmap"), list):
        return []
    duration = info.get("duration")
    limit = duration if _number(duration) and duration else math.inf
    bins = []
    for row in info["heatmap"]:
        if not isinstance(row, dict):
            continue
        start, end, score = (row.get(key) for key in ("start_time", "end_time", "value"))
        if all(_number(v) for v in (start, end, score)) and start < min(end, limit) and score <= 1:
            bins.append((start, min(end, limit), score))
    if not bins:
        return []
    bins.sort()
    mean = math.fsum(row[2] for row in bins) / len(bins)
    candidates = []
    for i, (start, end, score) in enumerate(bins):
        if score <= 0:
            continue
        label = (markers or {}).get(start)
        if label:
            start, end = label[0], min(label[1], limit)
        elif ((len(bins) > 1 and score <= mean)
              or (i and bins[i - 1][2] >= score)
              or (i + 1 < len(bins) and bins[i + 1][2] > score)):
            continue
        candidates.append(dict(start=start, end=end, score=score, marked=bool(label)))

    # The first bin often spikes just because playback starts at zero.
    candidates.sort(key=lambda p: (not p["marked"], p["start"] == 0, -p["score"]))
    selected = []
    for peak in candidates:
        if not any(peak["start"] < p["end"] and p["start"] < peak["end"] for p in selected):
            selected.append(peak)
            if len(selected) == MAX_PEAKS:
                break
    return selected


def configured_peaks(cfg):
    """Honor opt-out also when a provider is invoked directly with a prefilled config."""
    if not getattr(cfg, "use_replay_heatmap", True) or getattr(cfg, "source_platform", "youtube") != "youtube":
        return []
    return getattr(cfg, "replay_peaks", [])


def replay_context(peaks, start=0, end=math.inf):
    """Keep numeric hints separate from transcript cues and inside the active window."""
    if not isinstance(peaks, list):
        return ""
    ranges = []
    for peak in peaks[:MAX_PEAKS]:
        if (not isinstance(peak, dict) or not all(_number(peak.get(k)) for k in ("start", "end", "score"))
                or not 0 < peak["score"] <= 1):
            continue
        left, right = max(start, peak["start"]), min(end, peak["end"])
        if right <= left:
            continue
        label = " Most replayed" if peak.get("marked") is True else ""
        ranges.append(f'{left:.2f}-{right:.2f}s ({peak["score"]:.3f}{label})')
    if not ranges:
        return ""
    return (
        "\nYouTube replay heatmap (absolute seconds, relative intensity 0-1). "
        "Consider these moments alongside the full transcript, especially Most replayed. "
        "Use dialogue to find the setup and payoff. Choose clip boundaries and viral scores independently. "
        "Do not invent events or exclude other highlights.\n"
        + ", ".join(ranges) + "\n"
    )
