"""Unified AI configuration: precedence, profiles and legacy aliases.

Precedence is explicit CLI > environment > selected profile > defaults.
Legacy provider flags translate into the common settings; conflicts are
reported once instead of silently reinterpreting an operator's choice.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
import warnings

from .base import ModelConflictWarning, ProviderConfigError
from .capabilities import UNLIMITED, load_profile, parse_limit, parse_timeout


DEFAULT_CHUNK_MODE = "auto"
DEFAULT_STRATEGY = "auto"
DEFAULT_MAX_OUTPUT_TOKENS = 2048
DEFAULT_SHORTLIST_MAX_TOKENS = 512
DEFAULT_CHUNK_OVERLAP = 300
DEFAULT_SHORTLIST_CANDIDATES = 3
DEFAULT_SAFETY_MARGIN = 64

CHUNK_MODES = ("off", "auto", "always")
STRATEGIES = ("full", "shortlist", "auto")

_ENV = {
    "provider": "AI_PROVIDER",
    "model": "AI_MODEL",
    "chunk_mode": "AI_CHUNK_MODE",
    "strategy": "AI_STRATEGY",
    "context_window": "AI_CONTEXT_WINDOW",
    "request_budget": "AI_REQUEST_BUDGET",
    "max_output_tokens": "AI_MAX_OUTPUT_TOKENS",
    "shortlist_max_tokens": "AI_SHORTLIST_MAX_TOKENS",
    "chunk_overlap": "AI_CHUNK_OVERLAP",
    "tpm": "AI_TPM",
    "rpm": "AI_RPM",
    "tpd": "AI_TPD",
    "rpd": "AI_RPD",
    "concurrency": "AI_CONCURRENCY",
    "request_timeout": "AI_REQUEST_TIMEOUT",
    "job_timeout": "AI_JOB_TIMEOUT",
    "resume": "AI_RESUME",
    "profile": "AI_PROFILE",
    "shortlist_candidates": "AI_SHORTLIST_CANDIDATES",
    "safety_margin": "AI_SAFETY_MARGIN",
    "request_byte_limit": "AI_REQUEST_BYTE_LIMIT",
}

_PROFILE_KEY = {
    "provider": "provider",
    "model": "model",
    "chunk_mode": "chunk_mode",
    "strategy": "strategy",
    "context_window": "context_window",
    "request_budget": "request_budget",
    "max_output_tokens": "max_output_tokens",
    "shortlist_max_tokens": "shortlist_max_tokens",
    "chunk_overlap": "chunk_overlap",
    "tpm": "tpm",
    "rpm": "rpm",
    "tpd": "tpd",
    "rpd": "rpd",
    "concurrency": "concurrency",
    "request_timeout": "request_timeout",
    "job_timeout": "job_timeout",
    "resume": "resume",
    "shortlist_candidates": "shortlist_candidates",
    "safety_margin": "safety_margin",
    "request_byte_limit": "request_byte_limit",
}

_DEFAULTS = {
    "provider": "gemini",
    "model": None,
    "chunk_mode": DEFAULT_CHUNK_MODE,
    "strategy": DEFAULT_STRATEGY,
    "context_window": None,
    "request_budget": None,
    "max_output_tokens": None,  # provider legacy value, then profile, then 2048
    "shortlist_max_tokens": DEFAULT_SHORTLIST_MAX_TOKENS,
    "chunk_overlap": DEFAULT_CHUNK_OVERLAP,
    "tpm": None, "rpm": None, "tpd": None, "rpd": None,
    "concurrency": 1,
    "request_timeout": None,
    "job_timeout": None,
    "resume": False,
    "profile": None,
    "shortlist_candidates": DEFAULT_SHORTLIST_CANDIDATES,
    "safety_margin": DEFAULT_SAFETY_MARGIN,
    "request_byte_limit": None,
}


@dataclass(frozen=True)
class AiSettings:
    provider: str = "gemini"
    model: str | None = None
    chunk_mode: str = DEFAULT_CHUNK_MODE
    strategy: str = DEFAULT_STRATEGY
    context_window: int | float | None = None
    request_budget: int | None = None
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS
    shortlist_max_tokens: int = DEFAULT_SHORTLIST_MAX_TOKENS
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    tpm: int | float | None = None
    rpm: int | float | None = None
    tpd: int | float | None = None
    rpd: int | float | None = None
    concurrency: int = 1
    request_timeout: float | None = None
    job_timeout: float | None = None
    resume: bool = False
    profile: str | None = None
    profile_values: dict = field(default_factory=dict, compare=False)
    shortlist_candidates: int = DEFAULT_SHORTLIST_CANDIDATES
    safety_margin: int = DEFAULT_SAFETY_MARGIN
    request_byte_limit: int | float | None = None
    explicit: frozenset = frozenset()
    source: str = "defaults"

    def as_meta(self) -> dict:
        """JSON-safe settings for ai_run_meta.json (no secrets, no transcript)."""
        def limit(value):
            if value is None:
                return None
            if value == UNLIMITED:
                return "unlimited"
            return value

        return {
            "provider": self.provider,
            "model": self.model,
            "chunk_mode": self.chunk_mode,
            "strategy": self.strategy,
            "context_window": limit(self.context_window),
            "request_budget": self.request_budget,
            "max_output_tokens": self.max_output_tokens,
            "shortlist_max_tokens": self.shortlist_max_tokens,
            "chunk_overlap": self.chunk_overlap,
            "tpm": limit(self.tpm), "rpm": limit(self.rpm),
            "tpd": limit(self.tpd), "rpd": limit(self.rpd),
            "concurrency": self.concurrency,
            "request_timeout": self.request_timeout,
            "job_timeout": self.job_timeout,
            "resume": self.resume,
            "profile": self.profile,
            "shortlist_candidates": self.shortlist_candidates,
            "safety_margin": self.safety_margin,
            "request_byte_limit": limit(self.request_byte_limit),
            "source": self.source,
        }


def _bool(value):
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off", ""}:
        return False
    raise ProviderConfigError("AI_RESUME harus true atau false.")


def _int(value, name, *, minimum=1):
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ProviderConfigError(f"{name} harus integer minimal {minimum}.")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ProviderConfigError(f"{name} harus integer minimal {minimum}.") from None
    if not number.is_integer() or int(number) < minimum:
        raise ProviderConfigError(f"{name} harus integer minimal {minimum}.")
    return int(number)


def _choice(value, name, choices):
    if value is None:
        return None
    value = str(value).strip().lower()
    if value not in choices:
        raise ProviderConfigError(f"{name} harus salah satu dari: {', '.join(choices)}.")
    return value


def _explicit_fields(cfg) -> set:
    marked = getattr(cfg, "ai_cli_explicit", None)
    if marked is not None:
        return set(marked)
    # Direct namespaces (Python API/tests): a present non-None value is explicit.
    names = set(_ENV)
    return {
        name for name in names
        if getattr(cfg, f"ai_{name}", None) is not None
    }


_LEGACY_MODEL_ATTR = {
    "vllm": "vllm_model", "litellm": "litellm_model",
    "gemini": "gemini_model", "nvidia": "nvidia_model",
}


def _provider_model(cfg, provider):
    explicit = getattr(cfg, "ai_model", None)
    if explicit:
        return explicit
    return {
        "vllm": getattr(cfg, "vllm_model", None),
        "litellm": getattr(cfg, "litellm_model", None),
        "gemini": getattr(cfg, "gemini_model", None),
        "nvidia": getattr(cfg, "nvidia_model", None),
    }.get(provider)


def _legacy_translation(cfg, environ, explicit, resolved=None) -> tuple[dict, dict]:
    """Translate legacy flags/env into common settings and report conflicts."""
    values: dict = {}
    source: dict = {}
    chunk_requested = bool(getattr(cfg, "vllm_chunk_transcript", False))
    shortlist_requested = bool(getattr(cfg, "vllm_shortlist", False))
    if chunk_requested and "chunk_mode" not in explicit:
        values["chunk_mode"] = "always"
        source["chunk_mode"] = "legacy:vllm_chunk_transcript"
    if shortlist_requested and "strategy" not in explicit:
        values["strategy"] = "shortlist"
        source["strategy"] = "legacy:vllm_shortlist"
    if "max_output_tokens" not in explicit:
        provider = (resolved or {}).get("provider") or getattr(cfg, "ai_provider", "gemini")
        legacy_attr = {"vllm": "local_max_tokens", "litellm": "litellm_max_tokens"}.get(provider)
        if legacy_attr is not None:
            legacy_value = getattr(cfg, legacy_attr, None)
            origin = "legacy" if legacy_value is not None else "environment"
            if legacy_value is None:
                legacy_value = environ.get(
                    {"vllm": "VLLM_MAX_TOKENS", "litellm": "LITELLM_MAX_TOKENS"}[provider]
                )
            if legacy_value is not None:
                try:
                    values["max_output_tokens"] = int(legacy_value)
                except (TypeError, ValueError):
                    # Unused or invalid legacy settings are validated by the
                    # provider path that actually needs them.
                    pass
                else:
                    source["max_output_tokens"] = f"{origin}:{legacy_attr}"
    return values, source


def _warn_conflicts(cfg, settings: AiSettings, extra=()) -> list[str]:
    messages = list(extra)
    if getattr(cfg, "vllm_shortlist", False) and settings.strategy != "shortlist":
        messages.append("--vllm-shortlist diabaikan karena --ai-strategy/AI_STRATEGY tidak shortlist.")
    if getattr(cfg, "vllm_chunk_transcript", False) and settings.chunk_mode != "always":
        messages.append("--vllm-chunk-transcript diabaikan karena --ai-chunk-mode/AI_CHUNK_MODE tidak always.")
    if (getattr(cfg, "ai_provider", None) not in (None, settings.provider)
            and "provider" not in settings.explicit):
        messages.append(f"AI_PROVIDER {settings.provider} menimpa ai_provider dari konfigurasi.")
    return messages


def resolve_ai_settings(cfg, *, environ=None, warn=None) -> AiSettings:
    """Resolve unified settings for an already-parsed config namespace."""
    env = os.environ if environ is None else environ
    explicit = _explicit_fields(cfg)

    profile_name = getattr(cfg, "ai_profile", None) or env.get(_ENV["profile"]) or None
    if profile_name and "profile" not in explicit:
        explicit.add("profile")
    profile = load_profile(profile_name) if profile_name else {}

    values = dict(_DEFAULTS)
    source = {name: "default" for name in _DEFAULTS}

    # Environment is above profile and below explicit CLI.
    for name, env_name in _ENV.items():
        raw = env.get(env_name)
        if raw is None or raw == "" or name in explicit:
            continue
        values[name] = raw
        source[name] = "environment"

    for name, key in _PROFILE_KEY.items():
        if name in explicit or source.get(name) == "environment":
            continue
        if key in profile:
            values[name] = profile[key]
            source[name] = "profile"

    for name in _ENV:
        if name in explicit:
            attr = f"ai_{name}"
            if name == "profile":
                values[name] = getattr(cfg, attr, None) or env.get(_ENV[name])
            else:
                values[name] = getattr(cfg, attr, None)
            source[name] = "explicit"

    legacy_values, legacy_source = _legacy_translation(cfg, env, explicit, values)
    legacy_messages = []
    for name, value in legacy_values.items():
        if name in {"chunk_mode", "strategy"}:
            if source.get(name) == "explicit":
                continue  # Explicit unified setting wins; conflict is reported below.
            if source.get(name) in {"environment", "profile"} and values.get(name) != value:
                legacy_messages.append(
                    f"{name} {values.get(name)!r} dari {source[name]} ditimpa oleh "
                    f"{legacy_source[name]} ({value!r})."
                )
            values[name] = value
            source[name] = legacy_source[name]
        elif (source.get(name) in {"default", "profile"}
              or (source.get(name) == "environment" and legacy_source[name].startswith("legacy:"))):
            values[name] = value
            source[name] = legacy_source[name]

    provider_value = values.get("provider") or "gemini"
    provider = str(getattr(provider_value, "value", provider_value)).strip().lower()
    if provider not in {"gemini", "nvidia", "vllm", "litellm"}:
        raise ProviderConfigError("AI provider harus gemini, nvidia, vllm, atau litellm.")
    if profile.get("provider") and profile["provider"] != provider:
        raise ProviderConfigError(
            f"Profil {profile_name} untuk {profile['provider']} tidak sesuai dengan provider {provider}."
        )
    model_messages = []
    legacy_explicit_models = set(getattr(cfg, "ai_legacy_model_explicit", ()) or ())
    provider_model_attr = _LEGACY_MODEL_ATTR.get(provider)
    legacy_model = getattr(cfg, provider_model_attr, None) if provider_model_attr else None
    explicit_model = values.get("model") if "model" in explicit else None
    if explicit_model:
        model = explicit_model
        if (provider in legacy_explicit_models and legacy_model
                and str(legacy_model) != str(explicit_model)):
            model_messages.append(
                f"--{provider}-model {legacy_model} diabaikan karena --ai-model {explicit_model}."
            )
    elif provider in legacy_explicit_models and legacy_model:
        model = legacy_model
        env_model = values.get("model")
        if env_model and str(env_model) != str(model):
            model_messages.append(
                f"{source.get('model', 'konfigurasi')} model {env_model} ditimpa oleh "
                f"--{provider}-model {model}."
            )
    else:
        model = values.get("model") or _provider_model(cfg, provider)
    chunk_mode = _choice(values.get("chunk_mode"), "AI_CHUNK_MODE", CHUNK_MODES) or DEFAULT_CHUNK_MODE
    strategy = _choice(values.get("strategy"), "AI_STRATEGY", STRATEGIES) or DEFAULT_STRATEGY

    max_output = _int(values.get("max_output_tokens"), "AI_MAX_OUTPUT_TOKENS")
    if max_output is None:
        max_output = DEFAULT_MAX_OUTPUT_TOKENS

    settings = AiSettings(
        provider=provider,
        model=str(model) if model else None,
        chunk_mode=chunk_mode,
        strategy=strategy,
        context_window=parse_limit(values.get("context_window"), "AI_CONTEXT_WINDOW"),
        request_budget=_int(values.get("request_budget"), "AI_REQUEST_BUDGET"),
        max_output_tokens=max_output,
        shortlist_max_tokens=_int(values.get("shortlist_max_tokens"), "AI_SHORTLIST_MAX_TOKENS") or DEFAULT_SHORTLIST_MAX_TOKENS,
        chunk_overlap=_int(values.get("chunk_overlap"), "AI_CHUNK_OVERLAP", minimum=0) or 0,
        tpm=parse_limit(values.get("tpm"), "AI_TPM"),
        rpm=parse_limit(values.get("rpm"), "AI_RPM"),
        tpd=parse_limit(values.get("tpd"), "AI_TPD"),
        rpd=parse_limit(values.get("rpd"), "AI_RPD"),
        concurrency=_int(values.get("concurrency"), "AI_CONCURRENCY") or 1,
        request_timeout=parse_timeout(values.get("request_timeout"), "AI_REQUEST_TIMEOUT"),
        job_timeout=parse_timeout(values.get("job_timeout"), "AI_JOB_TIMEOUT"),
        resume=bool(_bool(values.get("resume"))),
        profile=str(profile_name) if profile_name else None,
        profile_values=profile,
        shortlist_candidates=_int(values.get("shortlist_candidates"), "AI_SHORTLIST_CANDIDATES") or DEFAULT_SHORTLIST_CANDIDATES,
        safety_margin=_int(values.get("safety_margin"), "AI_SAFETY_MARGIN", minimum=0) or 0,
        request_byte_limit=parse_limit(values.get("request_byte_limit"), "AI_REQUEST_BYTE_LIMIT"),
        explicit=frozenset(explicit),
        source=source.get("provider", "default"),
    )
    messages = _warn_conflicts(cfg, settings, [*legacy_messages, *model_messages])
    if warn is not None:
        for message in messages:
            warn(message)
    else:
        for message in messages:
            warnings.warn(message, ModelConflictWarning, stacklevel=2)
    return settings


def attach_ai_settings(cfg, *, environ=None, warn=None) -> AiSettings:
    """Resolve and store settings on a config namespace for downstream code."""
    settings = resolve_ai_settings(cfg, environ=environ, warn=warn)
    cfg.ai_settings = settings
    cfg.ai_profile_values = settings.profile_values
    # Unified names stay visible to adapters while legacy attrs keep working.
    for name in (
        "provider", "model", "chunk_mode", "strategy", "context_window",
        "request_budget", "max_output_tokens", "shortlist_max_tokens",
        "chunk_overlap", "tpm", "rpm", "tpd", "rpd", "concurrency",
        "request_timeout", "job_timeout", "resume", "profile",
        "shortlist_candidates", "safety_margin", "request_byte_limit",
    ):
        setattr(cfg, f"ai_{name}", getattr(settings, name))
    return settings
