"""
web.api.models — Pydantic schemas for request/response validation.
"""

from __future__ import annotations

import enum
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field, field_validator, model_validator

from clipping.contracts import DEFAULT_TOP_RATIO, validate_layout


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class JobStatus(str, enum.Enum):
    QUEUED = "queued"
    DOWNLOADING = "downloading"
    TRANSCRIBING = "transcribing"
    ANALYZING = "analyzing"
    RENDERING = "rendering"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class SourcePlatform(str, enum.Enum):
    YOUTUBE = "youtube"
    TIKTOK = "tiktok"
    INSTAGRAM = "instagram"
    GDRIVE = "gdrive"


class AspectRatio(str, enum.Enum):
    RATIO_9_16 = "9:16"
    RATIO_16_9 = "16:9"
    RATIO_1_1 = "1:1"
    RATIO_3_4 = "3:4"
    RATIO_4_5 = "4:5"


class FontStyle(str, enum.Enum):
    DEFAULT = "DEFAULT"
    STORYTELLER = "STORYTELLER"
    HORMOZI = "HORMOZI"
    CINEMATIC = "CINEMATIC"


class FaceDetector(str, enum.Enum):
    MEDIAPIPE = "mediapipe"
    YOLO = "yolo"


class AIProvider(str, enum.Enum):
    GEMINI = "gemini"
    NVIDIA = "nvidia"
    VLLM = "vllm"
    LITELLM = "litellm"


class WhisperDevice(str, enum.Enum):
    CUDA = "cuda"
    CPU = "cpu"
    AUTO = "auto"


# ---------------------------------------------------------------------------
# Job Creation Request
# ---------------------------------------------------------------------------

class JobCreateRequest(BaseModel):
    """Payload to create a new clipping job."""

    # Source
    url: Optional[str] = Field(None, description="Video URL to process")
    upload_filename: Optional[str] = Field(None, description="Filename of an uploaded video")
    source: SourcePlatform = Field(SourcePlatform.YOUTUBE, description="Source platform")
    reuse_job_id: Optional[str] = Field(
        None, pattern=r"^[a-zA-Z0-9_-]{1,64}$",
        description="Existing Job ID to reuse its downloads and JSON",
    )

    # Main settings
    clips: int = Field(7, ge=1, le=30, description="Number of clips to generate")
    ratio: AspectRatio = Field(AspectRatio.RATIO_9_16, description="Output aspect ratio")
    layout: str = "standard"
    facecam_roi: str = "auto"
    top_ratio: float = Field(DEFAULT_TOP_RATIO, strict=True)
    auto_facecam_height: bool = Field(False, strict=True)
    game_crop: str = "1:1"
    source_height: str = Field("max", description="Source download max height")
    render_height: str = Field("1080", description="Target output height")

    # Content & Hook
    words_per_sub: int = Field(5, ge=1, le=15)
    hook_duration: int = Field(3, ge=1, le=10)
    use_broll: bool = True
    use_hook_glitch: bool = True
    use_auto_bgm: bool = True
    use_karaoke_effect: bool = True
    use_split_screen: bool = False
    use_camera_switch: bool = False
    no_subs: bool = False

    # Hook V2
    hook_v2: bool = False
    hook_v2_items: int = Field(3, ge=2, le=6)
    no_segment_trim: bool = False
    silence_trim: bool = False

    # Subtitle & Typography
    font_style: FontStyle = FontStyle.HORMOZI

    # Whisper
    whisper_model: str = "large-v3"
    whisper_device: WhisperDevice = WhisperDevice.CUDA
    whisper_compute_type: str = "float16"
    use_dlp_subs: bool = False

    # AI
    use_replay_heatmap: bool = Field(True, strict=True)
    ai_provider: AIProvider = AIProvider.GEMINI
    gemini_model: str = "gemini-3-flash-preview"
    vllm_model: Optional[str] = Field(
        None, min_length=1, max_length=256, pattern=r"^[A-Za-z0-9._:/@+-]+$",
        description="Served vLLM model or alias; omitted uses the operator default",
    )
    local_max_tokens: Optional[int] = Field(
        None, strict=True, ge=1, le=131072,
        description="Maximum vLLM output tokens; omitted uses the operator default",
    )
    litellm_model: Optional[str] = Field(
        None, min_length=1, max_length=256, pattern=r"^[A-Za-z0-9._:/@+-]+$",
        description="LiteLLM model with provider prefix (e.g., anthropic/claude-sonnet-4-5)",
    )
    litellm_api_key: Optional[str] = Field(
        None, min_length=1, max_length=1024, exclude=True, repr=False,
        description="API key for LiteLLM provider (not stored, per-job only)",
    )
    litellm_max_tokens: Optional[int] = Field(
        None, strict=True, ge=1, le=131072,
        description="LiteLLM output token limit",
    )
    face_detector: FaceDetector = FaceDetector.MEDIAPIPE
    load_gemini_json: bool = False

    @model_validator(mode="after")
    def check_layout(self):
        validate_layout(self.layout, self.ratio, self.facecam_roi, self.top_ratio, self.game_crop,
                        auto_facecam_height=self.auto_facecam_height,
                        other_camera=self.use_split_screen or self.use_camera_switch)
        return self

    @field_validator("upload_filename")
    @classmethod
    def validate_upload_filename(cls, value: Optional[str]) -> Optional[str]:
        """Only accept the basename returned by the upload endpoint."""
        if value is not None and (
            not value or value in {".", ".."}
            or any(ch in value for ch in '/\\:\x00')
        ):
            raise ValueError("upload_filename must be a filename, not a path")
        return value


# ---------------------------------------------------------------------------
# Job Progress Event
# ---------------------------------------------------------------------------

class JobProgressEvent(BaseModel):
    """Single progress event for SSE streaming."""
    step: str
    step_number: int
    total_steps: int
    message: str
    percent: float = 0.0
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ---------------------------------------------------------------------------
# Clip Detail
# ---------------------------------------------------------------------------

class ClipDetail(BaseModel):
    """Metadata for a single rendered clip."""
    rank: int
    viral_score: Optional[int] = None
    title: Optional[str] = None
    title_en: Optional[str] = None
    filename: str
    duration: Optional[float] = None
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    download_url: str
    thumbnail_url: Optional[str] = None
    metadata: dict = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Job Response
# ---------------------------------------------------------------------------

class JobResponse(BaseModel):
    """Full job detail for API responses."""
    id: str
    status: JobStatus
    created_at: datetime
    updated_at: datetime
    url: Optional[str] = None
    upload_filename: Optional[str] = None
    source: SourcePlatform = SourcePlatform.YOUTUBE
    config: dict = Field(default_factory=dict)
    progress: Optional[JobProgressEvent] = None
    clips: list[ClipDetail] = Field(default_factory=list)
    error: Optional[str] = None
    cancel_requested: bool = False
    log: list[str] = Field(default_factory=list)


class JobListResponse(BaseModel):
    """Paginated job list."""
    jobs: list[JobResponse]
    total: int


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

class SettingsRequest(BaseModel):
    """Settings update payload."""
    google_api_key: Optional[str] = None
    pexels_api_key: Optional[str] = None
    hf_token: Optional[str] = None
    nvidia_api_key: Optional[str] = None
    # Defaults
    default_clips: Optional[int] = None
    default_ratio: Optional[AspectRatio] = None
    default_font_style: Optional[FontStyle] = None
    default_whisper_model: Optional[str] = None
    default_whisper_device: Optional[WhisperDevice] = None
    default_ai_provider: Optional[AIProvider] = None


class SettingsResponse(BaseModel):
    """Current settings (keys are masked)."""
    youtube_cookies_set: bool = False
    youtube_cookies_uploaded: bool = False
    google_api_key_set: bool = False
    pexels_api_key_set: bool = False
    hf_token_set: bool = False
    nvidia_api_key_set: bool = False
    # vLLM endpoint and credentials are configured by the server operator only.
    vllm_api_key_set: bool = False
    vllm_model: str = ""
    local_max_tokens: int = 4096
    default_clips: int = 7
    default_ratio: str = "9:16"
    default_font_style: str = "HORMOZI"
    default_whisper_model: str = "large-v3"
    default_whisper_device: str = "cuda"
    default_ai_provider: str = "gemini"
    gpu_available: bool = False


class SystemHealthResponse(BaseModel):
    """System health check."""
    status: str = "ok"
    version: str
    gpu_available: bool
    ffmpeg_available: bool
    jobs_running: int
    jobs_queued: int
