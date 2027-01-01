"""Local dashboard capabilities. Never probe a provider or a remote model."""
import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

from clipping.config import DAFTAR_FONT
from . import captions, detection, library, store


@lru_cache(maxsize=1)
def ffmpeg_version():
    try:
        line = subprocess.check_output(["ffmpeg", "-version"], text=True, timeout=3).splitlines()[0]
        return line.split()[2]
    except (OSError, subprocess.SubprocessError, IndexError):
        return None


def auto_available():
    return all(os.getenv(key) and (Path(os.environ[key]) / filename).is_file()
               for key, filename in (("OSC_WHISPER_DIR", "model.bin"),
                                     ("OSC_RANKER_DIR", "model_quint8_avx2.onnx")))


def status(started):
    presets = captions.fonts() if started else {}
    active = started and bool(presets)
    free = shutil.disk_usage(store.root()).free if started else None
    detector = active and detection.available()
    tracks = sum(1 for _ in library.tracks()) if active else 0
    issues = []

    def issue(code, message):
        issues.append({"code": code, "message": message})

    if not started:
        issue("library_only", "Editor dinonaktifkan. Pustaka dan unduhan asli tetap tersedia.")
    else:
        for name in DAFTAR_FONT.keys() - presets.keys():
            issue("font_unavailable", f"Font {name} hilang atau berubah. Pilih preset lain atau muat ulang image.")
        if os.getenv("OSC_EDITOR_DETECTOR") == "opencv" and not detector:
            issue("detector_unavailable", "Model deteksi tidak lolos pemeriksaan. Pilih kamera manual.")
        if free < 32 * 1024**2:
            issue("disk_full", "Ruang editor hampir habis. Kosongkan ruang Docker sebelum ekspor.")
    features = dict.fromkeys(("import_srt", "frame_preview", "recut", "reframe", "composition"), active)
    auto = active and auto_available()
    features.update(detector=detector, generation=auto, link_import=auto and os.getenv("OSC_LINK_IMPORT") == "1")
    return dict(ready=active, offline=True, mode="editor" if active else "library",
                release=os.getenv("OSC_EDITOR_RELEASE", "dev"), schema_version=1,
                capabilities=features, fonts=presets, issues=issues, free_bytes=free,
                font_sha256=captions.font_hashes() if started else {},
                model_sha256=detection.MODEL_SHA256 if detector else None,
                music_tracks=tracks, ffmpeg=ffmpeg_version() if started else None)
