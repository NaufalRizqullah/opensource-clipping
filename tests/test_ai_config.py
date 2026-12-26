"""Unified AI configuration: precedence, profiles and legacy translation."""

import os
import socket
from types import SimpleNamespace

import pytest

from clipping.config import build_config
from clipping.providers.ai_config import resolve_ai_settings
from clipping.providers.base import ProviderConfigError
from clipping.providers.capabilities import UNLIMITED


@pytest.fixture(autouse=True)
def isolated_cli_environment(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(os, "environ", {"PYTHON_DOTENV_DISABLED": "1"})

    def forbidden(*args, **kwargs):
        pytest.fail("Configuration tests must not access the network")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)


def config(*args, env=None):
    if env:
        os.environ.update(env)
    return build_config(["--url", "https://example.invalid/video", *args])


def test_defaults_are_conservative_and_do_not_invent_limits():
    cfg = config()
    settings = cfg.ai_settings
    assert settings.provider == "gemini"
    assert settings.chunk_mode == "auto" and settings.strategy == "auto"
    assert settings.context_window is None
    assert settings.request_budget is None
    assert settings.max_output_tokens == 2048
    assert settings.tpm is None and settings.tpd is None
    assert settings.concurrency == 1
    assert settings.resume is False


def test_explicit_cli_beats_environment_beats_profile():
    cfg = config(
        "--ai-profile", "groq-gpt-oss-120b",
        "--ai-request-budget", "5000",
        env={"AI_REQUEST_BUDGET": "5500", "AI_CHUNK_MODE": "always"},
    )
    settings = cfg.ai_settings
    assert settings.request_budget == 5000  # explicit CLI
    assert settings.chunk_mode == "always"  # environment over profile
    assert settings.tpm == 8000  # profile
    assert settings.max_output_tokens == 2048  # profile
    assert settings.profile == "groq-gpt-oss-120b"


def test_profile_supplies_provider_model_and_unlimited_quota():
    cfg = config("--ai-profile", "vllm-local")
    assert cfg.ai_settings.provider == "vllm"
    assert cfg.ai_settings.tpm == UNLIMITED
    assert cfg.ai_provider == "vllm"


def test_legacy_flags_translate_to_common_settings():
    cfg = config("--ai-provider", "vllm", "--clips", "1", "--vllm-shortlist")
    settings = cfg.ai_settings
    assert settings.strategy == "shortlist"
    assert settings.chunk_mode == "always"  # shortlist implies chunking
    assert cfg.vllm_shortlist and cfg.vllm_chunk_transcript


def test_conflict_between_legacy_and_explicit_flag_warns(capsys):
    cfg = config("--ai-provider", "vllm", "--vllm-shortlist", "--clips", "1",
                 "--ai-strategy", "full")
    assert cfg.ai_settings.strategy == "full"
    assert "vllm-shortlist" in capsys.readouterr().out


def test_ai_provider_environment_selects_provider_and_its_settings():
    cfg = config(env={"AI_PROVIDER": "vllm", "VLLM_MODEL": "served-alias"})
    assert cfg.ai_provider == "vllm"
    assert cfg.vllm_model == "served-alias"
    assert cfg.ai_settings.model == "served-alias"


def test_unlimited_and_unknown_limits_are_distinct():
    cfg = config("--ai-tpm", "unlimited", "--ai-rpm", "30")
    assert cfg.ai_settings.tpm == UNLIMITED
    assert cfg.ai_settings.rpm == 30
    assert cfg.ai_settings.tpd is None


@pytest.mark.parametrize("args", [
    ("--ai-chunk-mode", "sometimes"),
    ("--ai-strategy", "random"),
    ("--ai-request-budget", "0"),
    ("--ai-concurrency", "0"),
    ("--ai-profile", "does-not-exist"),
])
def test_invalid_settings_fail_clearly(args):
    with pytest.raises((ProviderConfigError, SystemExit)):
        config(*args)


@pytest.mark.parametrize("provider", ["vllm", "litellm", "gemini", "nvidia"])
def test_universal_shortlist_and_legacy_chunk_flag(provider):
    cfg = config("--ai-provider", provider, "--clips", "2", "--ai-strategy", "shortlist",
                 "--vllm-chunk-transcript", "--ai-model", "test-model")
    assert cfg.ai_settings.strategy == "shortlist"
    assert cfg.ai_settings.chunk_mode == "always"


def test_capability_and_profile_output_budgets_are_distinct():
    from clipping.providers.capabilities import resolve_capabilities

    cfg = config("--ai-profile", "vllm-local", "--local-max-tokens", "3072",
                 "--ai-context-window", "99999", "--local-context-limit", "8192")
    assert cfg.ai_settings.max_output_tokens == 3072
    caps = resolve_capabilities(cfg)
    assert caps.context_window == 8192 and caps.max_output_tokens is None


def test_unified_flags_win_over_legacy_alias_and_model():
    cfg = config("--ai-provider", "gemini", "--vllm-chunk-transcript", "--ai-chunk-mode", "off",
                 "--gemini-model", "old-model", "--ai-model", "new-model")
    assert cfg.ai_settings.chunk_mode == "off"
    assert cfg.ai_settings.model == cfg.gemini_model == "new-model"
