"""Assemble the manual-only Starwish agent in a new directory for a private dev run."""

import argparse
from pathlib import Path

import yaml


if __package__:
    from .prepare_core import SOURCE, check_package, stage_package
else:
    from prepare_core import SOURCE, check_package, stage_package


PACKAGE_FILES = (
    "LICENSE", "harness.py", "youtube_download.py", "public_download.py", "video_sources.py",
    "workspace_job.py", "agent_adapter.py", "media_parts.py", "ai_settings.py", "clip_batch.py",
    "caption_sources.py", "caption_timing.py", "clip_ranges.py", "render.py", "framing.py", "watermark.py", "bgm.py",
    "bgm_tracks.sha256", "voiceover.py", "voiceover.sha256",
    "dynamic_split.py", "speaker_focus.py", "studio_core.py", "clipping_core.sha256",
    "silence_trim.py", "hook_v2.py", "broll_placement.py", "reuse.py",
    "social_metadata.py", "kinetic.py", "video_effects.py", "video_quality.py", "install_render.sh", "fixtures/color-bars.mp4",
    "install_check.sh", "requirements-cuda.txt", "requirements-workspace.txt",
    "requirements-public.txt", "requirements-youtube.txt",
)
INSTALL = """\
set -eu
sh install_render.sh
sh install_check.sh /opt/whisper-medium/model.bin
"""


def build_manual(destination: Path):
    manifest = yaml.safe_load((SOURCE / "agent.yaml").read_text(encoding="utf-8"))
    manifest["description"] = "Render one to three intervals from MP4, YouTube, Google Drive, TikTok or Instagram."
    manifest["harness"]["run"] = "python3 harness.py --manual"
    manifest["private"].remove("provider_api.py")
    manifest["workspace"]["install"] = INSTALL
    params = manifest["inputs"]["params"]
    del params["properties"]["ai_provider"]
    # The harness requires explicit ranges except when replaying saved decisions.
    params["anyOf"] = [{"required": ["ranges"]},
                       {"required": ["reuse"], "properties": {"reuse": {"const": True}}}]
    del params["properties"]["clips"]
    del params["properties"]["use_replay_heatmap"]
    del params["properties"]["social_metadata"]
    params["properties"]["silence_trim"] = {"type": "boolean", "enum": [False], "default": False}
    params["properties"]["hook_v2"] = {"type": "boolean", "enum": [False], "default": False}
    params["properties"].pop("hook_v2_items")
    voice = params["properties"]["voiceover"]
    voice["properties"]["mode"]["enum"] = ["off", "manual"]
    voice["description"] = "Supply a script for local speech after the hook, or replay the saved script."
    params["properties"]["broll"]["properties"]["placement"]["enum"] = ["center"]
    mood = params["properties"]["bgm_mood"]
    mood["enum"].remove("auto")
    mood["description"] = "Choose a Studio music category instead of a specific track on new jobs."
    ranges = params["properties"]["ranges"]
    ranges["description"] = "One to three explicit source intervals in output order."
    ranges["items"]["properties"]["title"]["description"] = "Title to print on this clip's thumbnail."
    manifest["outputs"]["description"] = "Each range produces an MP4 and a JPEG in the selected ratio. Speech cues produce a clip-relative SRT."
    manifest["tests"] = [case for case in manifest["tests"] if "ranges" in case.get("params", {})]
    stage_package(destination, PACKAGE_FILES, generated=("agent.yaml", "prompt.md"))
    (destination / "agent.yaml").write_text(
        yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True), encoding="utf-8", newline="\n",
    )
    (destination / "prompt.md").write_text(
        "Use one MP4 or a public YouTube, Google Drive, TikTok or Instagram link. "
        "Render the supplied ranges in request order. Apply the supplied titles, subtitle presets, subtitle_mode "
        "and words_per_sub (1–15 timed words per cue, default 5). "
        "Provide an SRT for each clip with captions, including when subtitle_mode is off. "
        "Only use advanced_text for the main clip and advanced_text_hook for intros when enabled. "
        "Use a supplied typography_plan, saved plan or local keyword selection. "
        "Use video_sharpen and edge_glow only when enabled. Use smooth glow unless a different mode is supplied. "
        "Use CPU unless video_encoder requests nvenc. Fall back to CPU if unavailable or for lossless CRF 0. "
        "Apply video_crf and video_preset on CPU, and video_bitrate and video_scale_algo to all clips. "
        "Overlay watermark.text or the single attached PNG named in watermark.image on each MP4. "
        "Use watermark.padding in pixels for either type and watermark.font_size in pixels for text only. "
        "Preserve the PNG alpha channel and keep watermarks off thumbnails. "
        "Keep music off by default. For background or ducking use bgm_track or a fixed bgm_mood, and bgm_volume_percent. "
        "Match the pre-music dialogue level unless bgm_normalize is false. "
        "For 9:16 speaker_focus use auto=true to match voices to lip motion or use supplied source-timed turns. "
        "Keep the visual layout on gaps, overlapping speakers or unknown sides. "
        "Use local speech for a supplied or saved voiceover script only. Leave it off by default. "
        "For reuse, replay metadata.json and transcript.json with the source MP4 and any applied B-roll. "
        "On new jobs subtitle_source defaults to auto (prefer YouTube, then Whisper). "
        "Use youtube to require YouTube captions or whisper to transcribe the audio directly. "
        "Honor whisper_model and whisper_device only for transcription, default medium and auto. "
        "Apply the named B-roll MP4 in the middle of each main clip when requested.\n",
        encoding="utf-8", newline="\n",
    )
    check_package(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="A new path outside the agent source tree")
    build_manual(parser.parse_args().destination)


if __name__ == "__main__":
    main()
