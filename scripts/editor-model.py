"""Build-time only. A pinned multilingual CPU model for offline transcription."""
import hashlib
import pathlib
import shutil
import urllib.request

BASE = "https://huggingface.co/Systran/faster-whisper-base/resolve/ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66/"
root = pathlib.Path("/opt/whisper")
root.mkdir(exist_ok=True)
for name in ("config.json", "tokenizer.json", "vocabulary.txt", "model.bin"):
    print("Downloading", name, flush=True)
    with urllib.request.urlopen(BASE + name, timeout=180) as src, (root/name).open("wb") as dst:
        shutil.copyfileobj(src, dst)
with (root/"model.bin").open("rb") as f:
    if hashlib.file_digest(f, "sha256").hexdigest() != "d01c3014881c9c6f3133c182f3d2887eb6ca1c789a7538c5c007196857a0a6a9":
        raise RuntimeError("Whisper model checksum mismatch")
