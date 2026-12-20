"""Lightweight public types for a single clipping job. No media or SDK imports."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path, PureWindowsPath
import re
from typing import Literal, Mapping
from urllib.parse import urlsplit


__version__ = "1.18.0.dev1"
SCHEMA_VERSION = 1


class ClipError(Exception):
    """Stable public diagnostic. Never use the original exception as the message."""

    def __init__(self, code: str, stage: str, message: str, *, retryable: bool = False,
                 partial_result: ClipResult | None = None):
        super().__init__(message)
        self.code = code
        self.stage = stage
        self.message = message
        self.retryable = retryable
        self.partial_result = partial_result

    def to_dict(self) -> dict:
        return {
            "code": self.code, "stage": self.stage, "message": self.message,
            "retryable": self.retryable,
            "partial_result": self.partial_result.to_dict() if self.partial_result else None,
        }


@dataclass(frozen=True)
class ClipRequest:
    """Serializable media options only. Provider access belongs to ExecutionContext."""

    source: str
    source_platform: str = "youtube"
    max_clips: int = 7
    aspect_ratio: str = "9:16"
    subtitles: bool = True
    use_dlp_subs: bool = False
    use_hook_glitch: bool = True
    use_auto_bgm: bool = True
    use_broll: bool = True
    use_karaoke_effect: bool = True
    video_scale_algo: str = "lanczos"
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self):
        if type(self.schema_version) is not int or self.schema_version != SCHEMA_VERSION:
            raise ClipError("INVALID_REQUEST", "configure", "Versi skema tidak didukung.")
        if type(self.max_clips) is not int or self.max_clips < 1:
            raise ClipError("INVALID_REQUEST", "configure", "max_clips harus bilangan bulat positif.")
        if self.source_platform not in ("youtube", "instagram", "tiktok", "gdrive", "local"):
            raise ClipError("INVALID_REQUEST", "configure", "source_platform tidak didukung.")
        if self.aspect_ratio not in ("9:16", "16:9", "1:1", "3:4", "4:5"):
            raise ClipError("INVALID_REQUEST", "configure", "aspect_ratio tidak didukung.")
        if self.video_scale_algo not in ("lanczos", "bicubic", "bilinear", "area"):
            raise ClipError("INVALID_REQUEST", "configure", "video_scale_algo tidak didukung.")
        for name in ("subtitles", "use_dlp_subs", "use_hook_glitch", "use_auto_bgm",
                     "use_broll", "use_karaoke_effect"):
            if type(getattr(self, name)) is not bool:
                raise ClipError("INVALID_REQUEST", "configure", f"{name} harus boolean.")
        if self.use_dlp_subs and self.source_platform != "youtube":
            raise ClipError("INVALID_REQUEST", "configure", "use_dlp_subs khusus YouTube.")
        if not isinstance(self.source, str) or not self.source.strip() or "\x00" in self.source:
            raise ClipError("INVALID_SOURCE", "configure", "Sumber video harus diisi.")
        if self.source_platform == "local":
            if Path(self.source).suffix.lower() != ".mp4":
                raise ClipError("INVALID_SOURCE", "configure", "File lokal harus berupa MP4.")
        else:
            try:
                url = urlsplit(self.source)
                if (url.scheme not in ("http", "https") or not url.hostname
                        or url.username is not None or url.port == 0
                        or any(c.isspace() for c in self.source)):
                    raise ValueError
            except ValueError:
                raise ClipError("INVALID_SOURCE", "configure", "URL video tidak valid.") from None

    @classmethod
    def from_dict(cls, data: dict) -> ClipRequest:
        if not isinstance(data, dict) or "source" not in data:
            raise ClipError("INVALID_REQUEST", "configure", "Permintaan membutuhkan source.")
        if data.keys() - {f.name for f in fields(cls)}:
            raise ClipError("INVALID_REQUEST", "configure", "Ada opsi permintaan yang tidak didukung.")
        return cls(**data)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True, kw_only=True)
class ExecutionContext:
    """Trusted, process-local settings. work_dir is the parent of job directories."""

    job_id: str
    work_dir: str | Path
    ai_provider: str = "gemini"
    environ: Mapping[str, str] | None = field(default=None, repr=False)
    use_cached_analysis: bool = False
    whisper_device: str = "auto"
    whisper_model: str = "medium"
    whisper_compute_type: str = "float16"
    whisper_model_instance: object | None = field(default=None, repr=False)
    # Trusted, process-local seams for channel adapters. These are deliberately
    # absent from ClipRequest so secrets and channel-only flags never serialize.
    config_override: object | None = field(default=None, repr=False)
    prepared_source: str | Path | None = field(default=None, repr=False)
    source_url: str | None = field(default=None, repr=False)
    yt_cookies: object | None = field(default=None, repr=False)
    probe_provider: bool | None = None
    # A channel adapter may run the shared preflight itself before the runner.
    validate_config: bool = True

    def __post_init__(self):
        if (not isinstance(self.job_id, str)
                or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}", self.job_id)
                or PureWindowsPath(self.job_id).is_reserved()):
            raise ClipError("INVALID_CONTEXT", "configure", "ID job tidak valid.")
        if not isinstance(self.work_dir, (str, Path)) or not str(self.work_dir).strip():
            raise ClipError("INVALID_CONTEXT", "configure", "Folder kerja harus diisi.")
        if self.ai_provider not in ("gemini", "nvidia", "litellm", "vllm"):
            raise ClipError("INVALID_CONTEXT", "configure", "Provider tidak didukung.")
        if self.whisper_device not in ("cpu", "cuda", "auto"):
            raise ClipError("INVALID_CONTEXT", "configure", "Perangkat Whisper tidak didukung.")
        if type(self.use_cached_analysis) is not bool:
            raise ClipError("INVALID_CONTEXT", "configure", "use_cached_analysis harus boolean.")
        if self.environ is not None and (not isinstance(self.environ, Mapping)
                or not all(isinstance(v, str) for v in self.environ.values())):
            raise ClipError("INVALID_CONTEXT", "configure", "Konfigurasi environment tidak valid.")
        if self.probe_provider is not None and type(self.probe_provider) is not bool:
            raise ClipError("INVALID_CONTEXT", "configure", "probe_provider harus boolean.")
        if type(self.validate_config) is not bool:
            raise ClipError("INVALID_CONTEXT", "configure", "validate_config harus boolean.")
        if self.source_url is not None and not isinstance(self.source_url, str):
            raise ClipError("INVALID_CONTEXT", "configure", "source_url tidak valid.")

    @property
    def job_dir(self) -> Path:
        return Path(self.work_dir).resolve() / self.job_id

    @property
    def outputs_dir(self) -> Path:
        return self.job_dir / "outputs"


@dataclass(frozen=True)
class ClipProgress:
    stage: str
    message: str
    percent: float | None = None
    clip_index: int | None = None
    clip_rank: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Clip:
    rank: int
    title: str
    start_time: float | None
    end_time: float | None
    artifacts: dict[str, str]
    duration_seconds: float | None = None  # Measured output duration only.


@dataclass(frozen=True)
class ClipFailure:
    rank: int
    code: str
    message: str


@dataclass(frozen=True)
class ClipResult:
    job_id: str
    core_version: str
    status: Literal["completed", "partial", "cancelled", "failed"]
    clips: list[Clip]
    failures: list[ClipFailure]
    manifest_path: str | None
    metrics: dict[str, float | int]
    warnings: list[str] = field(default_factory=list)
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict:
        return asdict(self)
