"""Read a YouTube caption track or transcribe local audio in the Starwish workspace."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
import wave
from urllib.parse import parse_qs, urlsplit

from studio_core import subtitle_module


# The YouTube tool creates these records without importing the render workspace.
@dataclass(frozen=True)
class Word:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class Cue:
    start: float
    end: float
    text: str
    words: tuple[Word, ...] = ()


DEFAULT_WHISPER_MODEL = "medium"
DEFAULT_WHISPER_DEVICE = "auto"
# Systran/faster-whisper-* revision, snapshot bytes and model.bin SHA-256.
# Only medium is baked into the workspace. Optional weights live in the job's temp directory.
_WHISPER_DOWNLOADS = {
    "base": ("ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66", 147882941,
             "d01c3014881c9c6f3133c182f3d2887eb6ca1c789a7538c5c007196857a0a6a9"),
    "small": ("536b0662742c02347bc0e980a01041f333bce120", 486212372,
              "3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671"),
    "large-v3": ("edaa852ec7e145841d8ffdb056a99866b5f0a478", 3090835702,
                 "69f74147e3334731bc3a76048724833325d2ec74642fb52620eda87352e3d4f1"),
}


def validate_whisper(model, device):
    if model not in (DEFAULT_WHISPER_MODEL, *_WHISPER_DOWNLOADS):
        raise ValueError("whisper_model must be base, small, medium or large-v3.")
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError("whisper_device must be auto, cpu or cuda.")


def validate_subtitle_source(source, youtube):
    if source not in ("auto", "youtube", "whisper"):
        raise ValueError("subtitle_source must be auto, youtube or whisper.")
    if source == "youtube" and not youtube:
        raise ValueError("subtitle_source=youtube requires a YouTube URL. Use auto or whisper for other sources.")


def _model_path(name, stage):
    if name == DEFAULT_WHISPER_MODEL:
        return "/opt/whisper-medium"
    revision, size, expected = _WHISPER_DOWNLOADS[name]
    if shutil.disk_usage(stage).free < size:
        raise ValueError(f"Insufficient workspace disk for Whisper {name}. Choose the installed medium model.")
    from huggingface_hub import snapshot_download

    files = ["config.json", "tokenizer.json", "model.bin"]
    files += ["preprocessor_config.json", "vocabulary.json"] if name == "large-v3" else ["vocabulary.txt"]
    try:
        folder = Path(snapshot_download(
            repo_id=f"Systran/faster-whisper-{name}", revision=revision, allow_patterns=files,
            cache_dir=str(stage / "whisper-cache"), token=False, max_workers=2,
        ))
    except Exception:
        # Hub exceptions can contain temporary signed URLs.
        raise ValueError(f"Could not download Whisper {name}. Retry or choose the installed medium model.") from None
    if not all((folder / file).is_file() for file in files):
        raise ValueError(f"Incomplete Whisper {name} download.")
    digest = hashlib.sha256()
    with (folder / "model.bin").open("rb") as weights:
        for block in iter(lambda: weights.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"Whisper {name} failed SHA-256 verification.")
    return str(folder)


def parse_json3(payload):
    """Keep the tool's serializable cue format and use only source word timings."""
    return [
        Cue(cue.start, cue.end, cue.text, tuple(Word(*word) for word in cue.words))
        for cue in subtitle_module().iter_json3_cues(payload)
    ]


def _tracks(info, preferred_language):
    auto = info.get("automatic_captions") or {}
    original = info.get("language") or next((k[:-5] for k in auto if k.endswith("-orig")), None)
    languages = [lang.lower() for lang in (preferred_language, original, "en") if lang]
    candidates = []
    for source, tracks in (("youtube_manual", info.get("subtitles") or {}), ("youtube_auto", auto)):
        for key, formats in tracks.items():
            language = key.removesuffix("-orig")
            if key == "live_chat":
                continue
            lang = language.lower()
            rank = min((i * 2 + int(lang != tag) for i, tag in enumerate(languages)
                        if lang.split("-")[0] == tag.split("-")[0]), default=2 * len(languages))
            for fmt in formats:
                url = fmt.get("url")
                if fmt.get("ext") == "json3" and url and "tlang" not in parse_qs(urlsplit(url).query):
                    candidates.append((rank, source != "youtube_manual", language, source, url))
    # Preserve the extractor's client/format preference within a language.
    return sorted(candidates, key=lambda item: item[:2])


def read_youtube_track(ydl, info, preferred_language=None):
    """Read the best usable caption track in the same authenticated download session."""
    from yt_dlp.networking.exceptions import RequestError

    seen = set()
    for _, _, language, source, url in _tracks(info, preferred_language):
        if url in seen:
            continue
        seen.add(url)
        try:
            with ydl.urlopen(url) as response:
                cues = parse_json3(json.load(response))
        except (ValueError, OSError, RequestError):
            continue
        if cues:
            return cues, language, source
    return [], None, "none"


class WhisperTranscriber:
    def __init__(self, model_name=DEFAULT_WHISPER_MODEL, device=DEFAULT_WHISPER_DEVICE):
        validate_whisper(model_name, device)
        self.model_name = model_name
        self.device = device
        self._model_dir = None
        self.model = None
        self.source = "none"
        self.runtime = {}

    def transcribe(self, path, language=None):
        """Transcribe the mono 16 kHz PCM16 WAV produced by transcribe_audio."""
        import numpy as np
        from faster_whisper import WhisperModel

        language = language.lower().split("-")[0] if language else None
        with wave.open(str(path), "rb") as wav:
            if (wav.getnchannels(), wav.getframerate(), wav.getsampwidth(), wav.getcomptype()) != (1, 16000, 2, "NONE"):
                raise ValueError("Whisper expects mono 16 kHz PCM16 WAV audio.")
            samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32)
        if not samples.size:
            return [], language
        samples /= 32768.0
        if self.model is None:
            from clipping.config import whisper_runtime_compute_type

            if self.device == "cuda":
                from ctranslate2 import get_cuda_device_count
                if not get_cuda_device_count():
                    raise ValueError("whisper_device=cuda requires a GPU. Choose auto or cpu for this workspace.")
            precision = whisper_runtime_compute_type(self.device, "float16")
            # Qwen can take the GPU between two gaps in the same YouTube track.
            if self._model_dir is None:
                self._model_dir = _model_path(self.model_name, Path(path).parent)
            self.model = WhisperModel(self._model_dir, device=self.device, compute_type=precision,
                                      cpu_threads=2, local_files_only=True)
            backend = self.model.model
            self.source = f"whisper_{backend.device}"
            self.runtime = {"whisper_model": self.model_name, "whisper_device": backend.device,
                            "whisper_compute_type": backend.compute_type}
            print(f"Whisper {self.model_name}: {backend.device}, {backend.compute_type}", flush=True)
        segments, info = self.model.transcribe(samples, language=language, task="transcribe",
                                               word_timestamps=True, vad_filter=True, beam_size=3)
        cues = []
        for segment in segments:
            text = segment.text.strip()
            if not text or segment.end <= segment.start:
                continue
            words = tuple(Word(w.start, w.end, w.word) for w in segment.words or ()
                          if w.word.strip() and w.end > w.start)
            cues.append(Cue(segment.start, segment.end, text, words))
        return cues, info.language
