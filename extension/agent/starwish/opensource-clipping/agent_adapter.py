"""Map Starwish workspace jobs onto the dependency-free clipping contracts."""

import json
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from clip_batch import ARCHIVE_NAME, CALL_LIMIT, DIRECT_CLIPS, DISK_LIMIT, FILE_LIMIT, TIME_LIMIT
from studio_core import ROOT


if ROOT == Path(__file__).resolve().parent:
    # An isolated workspace gets this exact module via prepare_core + SHA-256.
    import contracts
else:
    from clipping import contracts


def request_for(source, count, *, ratio="9:16", subtitle_mode="karaoke", bgm_mode="off",
                hook=False, broll=False, video_scale_algo="auto"):
    """The harness has already acquired one MP4. Never send credentials or remote URLs."""
    # Starwish's native "auto" keeps FFmpeg's own scaler. Only forward explicit
    # overrides to the shared contract and leave the renderer settings intact.
    scale = {} if video_scale_algo == "auto" else {"video_scale_algo": video_scale_algo}
    return contracts.ClipRequest(
        source=str(source), source_platform="local", max_clips=count, aspect_ratio=ratio,
        subtitles=subtitle_mode != "off", use_karaoke_effect=subtitle_mode == "karaoke",
        use_hook_glitch=bool(hook), use_broll=bool(broll), use_auto_bgm=bgm_mode != "off", **scale,
    )


def _valid_name(name, suffix):
    return (isinstance(name, str) and name.endswith(suffix)
            and not any(c in name for c in ("/", "\\", ":", "\x00")))


def _artifact(root, name, suffix):
    if not _valid_name(name, suffix):
        raise ValueError("Invalid output filename.")
    path = root / name
    if path.is_symlink() or not path.is_file() or not path.stat().st_size:
        raise ValueError("Missing Starwish output.")
    return path


def _clips(root, rows, archive):
    clips = []
    for rank, row in enumerate(rows, 1):
        packed = rank > DIRECT_CLIPS
        if packed != ("archive" in row) or (packed and row["archive"] != ARCHIVE_NAME):
            raise ValueError("Invalid Starwish delivery order.")
        artifacts = {"archive": str(root / ARCHIVE_NAME)} if packed else {}
        for key, suffix in (("video", ".mp4"), ("thumbnail", ".jpg"), ("subtitle", ".srt")):
            if key == "subtitle" and not row.get(key):
                continue
            name = row[key]
            if packed:
                if not _valid_name(name, suffix) or archive.getinfo(name).file_size <= 0:
                    raise ValueError("Invalid archived output.")
                artifacts[key + "_member"] = name
            else:
                artifacts[key] = str(_artifact(root, name, suffix))
        clips.append(contracts.Clip(
            rank=rank, title=row.get("title") or row.get("thumbnail_title") or f"Highlight {rank}",
            start_time=row["start_seconds"], end_time=row["end_seconds"],
            duration_seconds=row["duration_seconds"], artifacts=artifacts,
        ))
    return clips


def read_result(output_dir, job_id):
    """Read the native manifest after delivery. Never unpack the archive or rewrite saved edits."""
    root = Path(output_dir).resolve()
    try:
        path = _artifact(root, "metadata.json", ".json")
        manifest = json.loads(path.read_text(encoding="utf-8"))
        rows = manifest["clips"]
        if not isinstance(rows, list) or not rows or manifest.get("returned_clips", len(rows)) != len(rows):
            raise ValueError("Invalid clip count.")
        if len(rows) > DIRECT_CLIPS:
            if manifest["clips_archive"] != ARCHIVE_NAME:
                raise ValueError("Unexpected clip archive.")
            with ZipFile(_artifact(root, ARCHIVE_NAME, ".zip")) as archive:
                clips = _clips(root, rows, archive)
        else:
            clips = _clips(root, rows, None)
        reason = manifest.get("shortfall_reason")
        partial = reason in (TIME_LIMIT, DISK_LIMIT, FILE_LIMIT, CALL_LIMIT)
        return contracts.ClipResult(
            job_id=job_id, core_version=contracts.__version__, status="partial" if partial else "completed",
            clips=clips, failures=[], manifest_path=str(path),
            metrics={"requested_clips": manifest.get("requested_clips", len(rows)), "returned_clips": len(rows)},
            warnings=[reason] if reason else [],
        )
    except (KeyError, TypeError, ValueError, OSError, BadZipFile, AttributeError):
        raise contracts.ClipError("INVALID_OUTPUT", "finalize", "Invalid Starwish delivery.") from None
