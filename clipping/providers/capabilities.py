"""Provider-neutral capabilities, model validation and named quota profiles.

Unknown limits are represented by ``None``; unlimited limits by ``math.inf``.
A missing provider/model limit is never replaced by an invented number.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re

from .base import ProviderConfigError, UnsupportedModelError


UNLIMITED = math.inf
PROFILE_DIR = Path(__file__).with_name("profiles")


@dataclass(frozen=True)
class Capabilities:
    provider: str
    model: str
    model_kind: str = "generative"
    context_window: int | float | None = None
    max_output_tokens: int | None = None
    tokenizer: str = "unknown"  # native | unknown
    tokenizer_accuracy: str = "unknown"  # native | conservative | unknown
    structured_output: bool = True
    structured_output_mode: str = "json_schema"
    reasoning: bool = False
    reasoning_reserve_tokens: int = 0
    input_modalities: frozenset[str] = field(default_factory=lambda: frozenset({"text"}))
    output_modalities: frozenset[str] = field(default_factory=lambda: frozenset({"text"}))
    request_byte_limit: int | None = None
    tpm: float | None = None
    rpm: float | None = None
    tpd: float | None = None
    rpd: float | None = None
    request_timeout: float | None = None
    job_timeout: float | None = None
    profile_name: str | None = None
    source: str = "defaults"

    def as_meta(self) -> dict:
        """JSON-safe capability/limit diagnostics (never credentials or text)."""
        def limit(value):
            if value is None:
                return None
            if value == UNLIMITED:
                return "unlimited"
            return value

        return {
            "provider": self.provider,
            "model": self.model,
            "model_kind": self.model_kind,
            "context_window": limit(self.context_window),
            "max_output_tokens": limit(self.max_output_tokens),
            "tokenizer": self.tokenizer,
            "tokenizer_accuracy": self.tokenizer_accuracy,
            "structured_output": self.structured_output,
            "structured_output_mode": self.structured_output_mode,
            "reasoning": self.reasoning,
            "reasoning_reserve_tokens": self.reasoning_reserve_tokens,
            "input_modalities": sorted(self.input_modalities),
            "output_modalities": sorted(self.output_modalities),
            "request_byte_limit": limit(self.request_byte_limit),
            "tpm": limit(self.tpm),
            "rpm": limit(self.rpm),
            "tpd": limit(self.tpd),
            "rpd": limit(self.rpd),
            "request_timeout": self.request_timeout,
            "job_timeout": self.job_timeout,
            "profile": self.profile_name,
        }


_CLASSIFIER_PATTERNS = (
    r"prompt[-_ ]?guard", r"llama[-_ ]?guard", r"llamaguard",
    r"(^|[/_\-])guard([/_\-]|$)", r"moderation", r"(^|[/_\-])classifier([/_\-]|$)",
    r"content[-_ ]?safety", r"safety[-_ ]?(?:classifier|guard|model)",
)
_EMBEDDING_PATTERNS = (
    r"embedding", r"text[-_ ]?embed", r"(^|[/_\-])embed([/_\-]|$)",
    r"(^|[/_\-])bge[-_]", r"(^|[/_\-])gte[-_]", r"(^|[/_\-])e5[-_]",
    r"(^|[/_\-])rerank", r"reranker", r"colbert", r"nomic[-_ ]?embed",
    r"voyage[-_ ]?embed",
)
_NON_GENERATIVE_PATTERNS = (
    r"(^|[/_\-])whisper([/_\-]|$)", r"(^|[/_\-])tts([/_\-]|$)", r"[-_ ]tts([/_\-]|$)",
    r"dall[-_ ]?e", r"stable[-_ ]?diffusion", r"(^|[/_\-])sdxl([/_\-]|$)",
    r"(^|[/_\-])imagen([/_\-]|$)", r"(^|[/_\-])veo[-_]", r"musicgen",
    r"image[-_ ]generation", r"(^|[/_\-])flux[-_]",
)
_REASONING_HINT = re.compile(
    r"(^|[/_\-])(o1|o3|o4)([-_]|$)|deepseek[-_ ]?r1|(^|[/_\-])qwq|thinking|reasoning",
    re.IGNORECASE,
)


def classify_model(provider: str, model: str) -> str:
    """Return the coarse model kind, rejecting non-generative models early."""
    text = str(model or "").strip().lower()
    if not text:
        return "unknown"
    for pattern in _CLASSIFIER_PATTERNS:
        if re.search(pattern, text):
            return "classifier"
    for pattern in _EMBEDDING_PATTERNS:
        if re.search(pattern, text):
            return "embedding"
    for pattern in _NON_GENERATIVE_PATTERNS:
        if re.search(pattern, text):
            return "non_generative"
    return "generative"


def reject_incompatible_model(provider: str, model: str) -> None:
    kind = classify_model(provider, model)
    if kind in {"classifier", "embedding", "non_generative"}:
        label = {
            "classifier": "classifier keamanan/klasifikasi",
            "embedding": "model embedding/reranking",
            "non_generative": "model non-generatif (audio/gambar/video)",
        }[kind]
        raise UnsupportedModelError(
            f"Model '{model}' untuk provider {provider} adalah {label}, bukan model generatif teks. "
            "Pilih model chat/completion generatif yang mendukung output JSON terstruktur."
        )


def _load_profile_data(name: str) -> dict:
    if not isinstance(name, str) or not name.strip():
        raise ProviderConfigError("Nama profil AI tidak valid.")
    raw = name.strip()
    candidates = []
    path = Path(raw)
    if path.suffix == ".json" or path.is_absolute() or "/" in raw or "\\" in raw:
        candidates.append(path)
    else:
        candidates.append(PROFILE_DIR / f"{raw}.json")
        candidates.append(PROFILE_DIR / raw)
    for candidate in candidates:
        try:
            if candidate.is_file():
                data = json.loads(candidate.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    raise ProviderConfigError(f"Profil AI '{name}' harus berupa objek JSON.")
                return data
        except ProviderConfigError:
            raise
        except (OSError, ValueError) as exc:
            raise ProviderConfigError(f"Profil AI '{name}' tidak dapat dibaca: {type(exc).__name__}.") from None
    raise ProviderConfigError(f"Profil AI '{name}' tidak ditemukan di {PROFILE_DIR}.")


def load_profile(name: str | None) -> dict:
    if not name:
        return {}
    data = _load_profile_data(name)
    # Profiles are operator configuration, not prompts; normalize common aliases.
    result = deepcopy(data)
    result.setdefault("name", Path(str(name)).stem)
    return result


def _positive_int_or_inf(value, field_name):
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ProviderConfigError(f"{field_name} harus angka positif, 'unlimited', atau kosong.")
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"unlimited", "inf", "infinite", "none", "null"}:
            return UNLIMITED if normalized in {"unlimited", "inf", "infinite"} else None
        try:
            value = float(normalized) if "." in normalized else int(normalized)
        except ValueError:
            raise ProviderConfigError(f"{field_name} harus angka positif, 'unlimited', atau kosong.") from None
    if isinstance(value, float) and value == math.inf:
        return UNLIMITED
    if isinstance(value, float) and not math.isfinite(value):
        raise ProviderConfigError(f"{field_name} harus angka finite positif atau 'unlimited'.")
    if not isinstance(value, (int, float)) or value <= 0:
        raise ProviderConfigError(f"{field_name} harus angka positif atau 'unlimited'.")
    return int(value) if float(value).is_integer() else value


def parse_limit(value, field_name="limit"):
    """Parse an optional positive numeric limit; preserves None vs unlimited."""
    return _positive_int_or_inf(value, field_name)


def parse_timeout(value, field_name="timeout"):
    """Parse a finite positive timeout in seconds; reject ports/0/'unlimited'."""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ProviderConfigError(f"{field_name} harus angka finite positif (detik).")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ProviderConfigError(f"{field_name} harus angka finite positif (detik).") from None
    if not math.isfinite(number) or number <= 0:
        raise ProviderConfigError(f"{field_name} harus angka finite positif (detik).")
    return number


def _first_known(*values):
    for value in values:
        if value is not None:
            return value
    return None


def _profile_capabilities(profile: dict) -> dict:
    caps = profile.get("capabilities") if isinstance(profile, dict) else None
    return caps if isinstance(caps, dict) else {}


def _from_profile(profile: dict, *keys, default=None):
    current = profile
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def resolve_capabilities(cfg, adapter_tokenizer: bool = False) -> Capabilities:
    provider = str(getattr(cfg, "ai_provider", "gemini") or "gemini")
    profile = getattr(cfg, "ai_profile_values", None)
    profile = profile if isinstance(profile, dict) else {}
    profile_caps = _profile_capabilities(profile)
    profile_name = profile.get("name") or getattr(cfg, "ai_profile", None)

    explicit_model = getattr(cfg, "ai_model", None)
    fallback_models = {
        "vllm": getattr(cfg, "vllm_model", None),
        "litellm": getattr(cfg, "litellm_model", None),
        "gemini": getattr(cfg, "gemini_model", None),
        "nvidia": getattr(cfg, "nvidia_model", None),
    }
    model = _first_known(explicit_model, fallback_models.get(provider))
    if not model:
        raise ProviderConfigError(
            f"Model untuk provider {provider} belum ditentukan. Set --ai-model/AI_MODEL "
            "atau flag model provider terkait."
        )
    model = str(model)
    reject_incompatible_model(provider, model)
    kind = classify_model(provider, model)

    def cfg_or_profile(attr, *profile_keys, default=None):
        value = getattr(cfg, attr, None)
        if value is not None:
            return value
        profile_value = None
        if profile_keys:
            if len(profile_keys) == 1:
                profile_value = _first_known(
                    _from_profile(profile, profile_keys[0]),
                    _from_profile(profile_caps, profile_keys[0]),
                )
            else:
                profile_value = _from_profile(profile, *profile_keys)
        if profile_value is None:
            profile_value = _from_profile(profile_caps, attr.removeprefix("ai_"), default=None)
        return default if profile_value is None else profile_value

    context = parse_limit(cfg_or_profile("ai_context_window", "context_window"), "AI_CONTEXT_WINDOW")
    if provider == "vllm" and getattr(cfg, "vllm_context_limit", None) is not None:
        local_limit = parse_limit(cfg.vllm_context_limit, "VLLM_CONTEXT_LIMIT")
        context = min(context, local_limit) if context is not None else local_limit
    # The top-level profile value is a default, only capabilities define a hard cap.
    max_output = parse_limit(_from_profile(profile_caps, "max_output_tokens"), "max_output_tokens")
    if isinstance(max_output, float) and max_output == UNLIMITED:
        max_output = None
    if max_output is not None:
        max_output = int(max_output)

    request_byte_limit = parse_limit(
        _first_known(
            getattr(cfg, "ai_request_byte_limit", None),
            _from_profile(profile_caps, "request_byte_limit"),
            _from_profile(profile, "request_byte_limit"),
        ),
        "request_byte_limit",
    )
    if request_byte_limit is not None and request_byte_limit != UNLIMITED:
        request_byte_limit = int(request_byte_limit)

    quota_values = {}
    for key in ("tpm", "rpm", "tpd", "rpd"):
        value = getattr(cfg, f"ai_{key}", None)
        if value is None:
            value = _first_known(
                _from_profile(profile, key),
                _from_profile(profile, "quotas", key),
                _from_profile(profile_caps, key),
            )
        quota_values[key] = parse_limit(value, f"AI_{key.upper()}")

    reasoning_override = _first_known(
        _from_profile(profile_caps, "reasoning"),
        _from_profile(profile, "reasoning"),
        getattr(cfg, "ai_reasoning", None),
    )
    reasoning = bool(reasoning_override) if reasoning_override is not None else bool(_REASONING_HINT.search(model.lower()))
    reasoning_reserve = _first_known(
        getattr(cfg, "ai_reasoning_reserve_tokens", None),
        _from_profile(profile_caps, "reasoning_reserve_tokens"),
        _from_profile(profile, "reasoning_reserve_tokens"),
    )
    if reasoning_reserve is None:
        reasoning_reserve = 1024 if reasoning else 0
    elif isinstance(reasoning_reserve, bool) or (
        isinstance(reasoning_reserve, (int, float)) and reasoning_reserve == 0
    ) or str(reasoning_reserve).strip() == "0":
        reasoning_reserve = 0
    else:
        reasoning_limit = parse_limit(reasoning_reserve, "reasoning_reserve_tokens")
        if reasoning_limit == UNLIMITED:
            raise ProviderConfigError("reasoning_reserve_tokens harus angka finite atau 0.")
        reasoning_reserve = int(reasoning_limit or 0)
    reasoning_reserve = int(reasoning_reserve)

    structured_override = _first_known(
        _from_profile(profile_caps, "structured_output"),
        _from_profile(profile_caps, "json_schema"),
        _from_profile(profile, "structured_output"),
    )
    structured = True if structured_override is None else bool(structured_override)
    mode = _first_known(
        _from_profile(profile_caps, "structured_output_mode"),
        _from_profile(profile, "structured_output_mode"),
        "json_schema" if structured else "text",
    )

    modalities = _first_known(
        _from_profile(profile_caps, "input_modalities"),
        _from_profile(profile, "input_modalities"),
    )
    input_modalities = frozenset(modalities) if modalities else frozenset({"text"})
    outputs = _first_known(
        _from_profile(profile_caps, "output_modalities"),
        _from_profile(profile, "output_modalities"),
    )
    output_modalities = frozenset(outputs) if outputs else frozenset({"text"})

    request_timeout = parse_timeout(
        _first_known(
            getattr(cfg, "ai_request_timeout", None),
            _from_profile(profile, "request_timeout"),
            _from_profile(profile_caps, "request_timeout"),
        ),
        "AI_REQUEST_TIMEOUT",
    )
    job_timeout = parse_timeout(
        _first_known(
            getattr(cfg, "ai_job_timeout", None),
            _from_profile(profile, "job_timeout"),
            _from_profile(profile_caps, "job_timeout"),
        ),
        "AI_JOB_TIMEOUT",
    )

    default_provider_timeout = None
    if provider == "vllm" and getattr(cfg, "vllm_timeout", None) is not None:
        default_provider_timeout = float(cfg.vllm_timeout)
    elif provider == "litellm" and getattr(cfg, "litellm_timeout", None) is not None:
        default_provider_timeout = float(cfg.litellm_timeout)
    if request_timeout is None:
        request_timeout = default_provider_timeout
    if provider == "vllm" and job_timeout is None:
        job_timeout = default_provider_timeout

    tokenizer = "native" if adapter_tokenizer else "unknown"
    return Capabilities(
        provider=provider,
        model=model,
        model_kind=kind,
        context_window=context,
        max_output_tokens=max_output,
        tokenizer=tokenizer,
        tokenizer_accuracy="native" if adapter_tokenizer else "unknown",
        structured_output=structured,
        structured_output_mode=str(mode),
        reasoning=reasoning,
        reasoning_reserve_tokens=reasoning_reserve,
        input_modalities=input_modalities,
        output_modalities=output_modalities,
        request_byte_limit=request_byte_limit,
        tpm=quota_values["tpm"],
        rpm=quota_values["rpm"],
        tpd=quota_values["tpd"],
        rpd=quota_values["rpd"],
        request_timeout=request_timeout,
        job_timeout=job_timeout,
        profile_name=profile_name,
        source="explicit" if (context is not None or max_output is not None
                              or request_byte_limit is not None) else "defaults",
    )
