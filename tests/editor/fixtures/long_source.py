"""Stream a synthetic hour through the production waveform reader in a disposable Linux container."""
import json
import os
from pathlib import Path
import resource
import subprocess
import tempfile

from web.api.editor import media, render, store


def exercise():
    with tempfile.TemporaryDirectory() as temp:
        os.environ["OSC_EDITOR_ROOT"] = temp
        store.initialize()
        generation = store.uid()
        folder = Path(temp) / "sources" / generation
        folder.mkdir()
        source = folder / "source.media"
        subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=s=96x64:r=1:d=3600",
            "-f", "lavfi", "-i", "sine=frequency=320:sample_rate=8000:duration=3600",
            "-c:v", "libx264", "-threads", "1", "-c:a", "aac", "-b:a", "16k", "-f", "mp4", str(source)
        ], check=True)
        clip = {"generation":generation,"info":{"source_hash":render.fingerprint(source)}}
        before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        overview = media.peak_window(clip,folder,lambda _:None,0,3600000,900)
        detail = media.peak_window(clip,folder,lambda _:None,3000000,3006000,900)
        assert len(overview["peaks"]) <= 3602 and len(detail["peaks"]) == 1200
        assert detail["step"] == 10 and overview["step"] > 10
        print(json.dumps(dict(duration_s=3600, overview_pairs=len(overview["peaks"])//2,
                              visible_pairs=len(detail["peaks"])//2, baseline_kib=before,
                              python_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))


if __name__ == "__main__":
    exercise()
