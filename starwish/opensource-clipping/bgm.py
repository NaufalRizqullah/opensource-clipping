"""Music settings for Starwish and the shared Studio FFmpeg mix."""

from pathlib import Path
import runpy


BGM_MODES = ("off", "background", "ducking")
BGM_TRACK = "alex-morgan-background-music-545525.mp3"
BGM_VOLUME = 0.25


def validate_bgm_mode(mode):
    if mode not in BGM_MODES:
        raise ValueError("bgm_mode must be off, background or ducking.")
    return mode


def music_input_and_filter(mode, has_audio, seconds):
    """Use the same MP3 and filter from the checkout or the verified workspace install."""
    agent_dir = Path(__file__).resolve().parent
    root = agent_dir if (agent_dir / "clipping").is_dir() else agent_dir.parents[1]
    track = root / "assets" / "bgm" / "chill" / BGM_TRACK
    if has_audio:
        studio = runpy.run_path(str(root / "clipping" / "studio" / "audio_bgm.py"))
        # Pad a short or delayed audio track so the music follows the video timeline.
        dialogue = f"[0:a:0]aresample=async=1:first_pts=0,apad=whole_dur={seconds:.6f}[dialogue];"
        graph = dialogue + studio["build_bgm_filter"](mode, BGM_VOLUME, "[dialogue]", "[1:a:0]")
    else:
        graph = f"[1:a:0]aformat=sample_rates=48000:channel_layouts=stereo,volume={BGM_VOLUME}[a_out]"
    return ["-stream_loop", "-1", "-protocol_whitelist", "file", "-f", "mp3", "-i", str(track),
            "-filter_complex", graph]
