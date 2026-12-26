"""LiteLLM provider contract: strict clips schema, repair retries, CLI and voiceover wiring."""

import json
import os
import socket
import sys
from types import ModuleType, SimpleNamespace

import pytest

from clipping.providers.base import ContextOverflowError, InvalidOutputError, ProviderConfigError
from clipping.providers.config import litellm_config_values
from clipping.providers.litellm import LiteLLMProvider
from clipping.providers.schema import build_clips_schema
from clipping.providers.validation import validate_analysis_config


TRANSCRIPT = "[0.00 - 30.00] Opening.\n[30.00 - 120.00] Main discussion."


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch):
    monkeypatch.setattr(os, "environ", {"PYTHON_DOTENV_DISABLED": "1"})

    def forbidden(*args, **kwargs):
        pytest.fail("Provider contract tests must never open a network connection")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)


@pytest.fixture
def schema():
    return build_clips_schema({"education": {}})


@pytest.fixture
def clip():
    return {
        "rank": 1, "viral_score": 85, "start_time": 10, "end_time": 40,
        "hook_start_time": 10, "hook_end_time": 13, "bgm_mood": "chill",
        "typography_plan": [], "broll_list": [], "recommended_visual_broll_hook": [],
        "title_indonesia": "Learning together", "title_inggris": "Learning together",
        "hastag": "#learning", "description_hook": "One key lesson",
        "description_context": "How to learn", "keyword_tags": ["learning"],
        "tiktok_title_id": "Learning", "tiktok_caption_id": "Keep learning",
        "tiktok_caption": "Keep learning", "alasan": "Complete message",
        "klasifikasi_akun": {
            "tipe_akun": "education", "akun_tujuan": "Learning", "confidence": 90,
            "angle_utama": "Education", "alasan": "Relevant", "kata_kunci_pendukung": [],
            "bio_akun": "Learning together", "alternatif_akun": {
                "tipe_akun": "education", "akun_tujuan": "Learning", "alasan": "Relevant",
            },
        },
        "hook_v2": {"enabled": False, "items": [], "transition": {"type": "glitch"}},
        "keep_segments": [{"start_time": 10, "end_time": 40}],
    }


def response(content, *, finish_reason="stop"):
    return SimpleNamespace(
        choices=[SimpleNamespace(finish_reason=finish_reason, message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(prompt_tokens=64, completion_tokens=128, total_tokens=192),
    )


def make_cfg(**overrides):
    values = dict(ai_provider="litellm", litellm_model="anthropic/claude-sonnet-4-5", jumlah_clip=1)
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.fixture
def provider_factory():
    def create(outcomes, **cfg_overrides):
        state = SimpleNamespace(calls=[], remaining=list(outcomes))

        def completion(**kwargs):
            state.calls.append(kwargs)
            outcome = state.remaining.pop(0)
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome

        cfg = make_cfg(**cfg_overrides)
        provider = LiteLLMProvider(cfg, completion=completion)
        return provider, state, cfg

    return create


def generate(provider, schema, requested=1):
    return provider.generate_clips(
        "Instructions.\nTranscript:\n" + TRANSCRIPT, schema,
        transcript=TRANSCRIPT, requested_clips=requested, min_duration=20, max_duration=179,
    )


def test_request_uses_strict_schema_drop_params_and_model(provider_factory, schema, clip):
    provider, state, cfg = provider_factory([response(json.dumps({"clips": [clip]}))])

    assert generate(provider, schema) == [clip]

    call = state.calls[0]
    assert call["model"] == "anthropic/claude-sonnet-4-5"
    assert call["drop_params"] is True
    # Retries belong to the shared orchestrator; the SDK must not stack its own.
    assert call["num_retries"] == 0
    assert call["max_tokens"] == 16384
    assert call["temperature"] == 0.5
    assert call["timeout"] == 900
    fmt = call["response_format"]
    assert fmt["type"] == "json_schema" and fmt["json_schema"]["strict"] is True
    clips_schema = fmt["json_schema"]["schema"]["properties"]["clips"]
    assert clips_schema["maxItems"] == 1 and clips_schema["minItems"] == 1
    assert call["messages"][0]["role"] == "system"
    assert '{"clips"' in call["messages"][0]["content"]
    assert "api_key" not in call  # credentials come from the routed provider's env


def test_fenced_json_is_accepted(provider_factory, schema, clip):
    provider, _, _ = provider_factory([response("```json\n" + json.dumps({"clips": [clip]}) + "\n```")])
    assert generate(provider, schema) == [clip]


def test_job_key_is_scoped_to_completion_without_changing_operator_environment(tmp_path, monkeypatch):
    from web.api import config_adapter

    monkeypatch.setattr(config_adapter, "PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "operator-credential")
    calls = []

    def complete(**kwargs):
        calls.append(kwargs.get("api_key"))
        return response("Text")

    for index, key in enumerate(("job-one", "job-two", None)):
        cfg = config_adapter.build_config_from_payload(
            {"ai_provider": "litellm", "litellm_model": "openai/example", "litellm_api_key": key},
            f"provider-{index}",
        )
        assert LiteLLMProvider(cfg, completion=complete).generate_text("Prompt") == "Text"
        assert os.environ["OPENAI_API_KEY"] == "operator-credential"
        assert not any(name.startswith("litellm_env_") for name in vars(cfg))
    assert calls == ["job-one", "job-two", None]


def test_invalid_output_is_repaired_without_echoing_model_text(provider_factory, schema, clip):
    provider, state, cfg = provider_factory([
        response("SECRET-MODEL-TEXT not json"),
        response(json.dumps({"clips": [clip]})),
    ])

    assert generate(provider, schema) == [clip]

    repair = state.calls[1]["messages"][-1]["content"]
    assert "Fix this problem" in repair
    assert "SECRET-MODEL-TEXT" not in json.dumps(state.calls[1]["messages"])


def test_out_of_range_timestamps_trigger_repair(provider_factory, schema, clip):
    bad = dict(clip, start_time=100, end_time=200, hook_start_time=100, hook_end_time=103,
               keep_segments=[{"start_time": 100, "end_time": 200}])
    provider, state, _ = provider_factory([
        response(json.dumps({"clips": [bad]})),
        response(json.dumps({"clips": [clip]})),
    ])

    assert generate(provider, schema) == [clip]
    assert len(state.calls) == 2


def test_three_invalid_outputs_fail(provider_factory, schema):
    provider, state, cfg = provider_factory([response("nope")] * 3)

    with pytest.raises(InvalidOutputError):
        generate(provider, schema)

    assert len(state.calls) == 3


def test_length_finish_reason_fails_without_futile_retry(provider_factory, schema, clip):
    provider, state, _ = provider_factory([response(json.dumps({"clips": [clip]}), finish_reason="length")])

    with pytest.raises(ContextOverflowError, match="LITELLM_MAX_TOKENS"):
        generate(provider, schema)

    assert len(state.calls) == 1


def test_requested_count_and_short_transcript_are_checked(provider_factory, schema):
    provider, state, _ = provider_factory([])
    with pytest.raises(ProviderConfigError, match="positive integer"):
        generate(provider, schema, requested=0)
    with pytest.raises(ProviderConfigError, match="shorter than"):
        provider.generate_clips("x", schema, transcript="[0.00 - 5.00] a", requested_clips=1)
    assert state.calls == []


def test_voiceover_text_uses_plain_completion(provider_factory):
    provider, state, _ = provider_factory([response("A short script.")])

    assert provider.generate_text("Write a script", max_tokens=1024) == "A short script."

    assert "response_format" not in state.calls[0]
    assert state.calls[0]["max_tokens"] == 1024


class TestConfig:
    def test_model_is_required(self):
        with pytest.raises(ProviderConfigError, match="LITELLM_MODEL"):
            litellm_config_values({}, {})

    def test_env_and_explicit_values(self):
        values = litellm_config_values(
            {"litellm_model": None},
            {"LITELLM_MODEL": "vertex_ai/gemini-2.5-flash", "LITELLM_MAX_TOKENS": "8192", "LITELLM_TIMEOUT": "120"},
        )
        assert values == {"litellm_model": "vertex_ai/gemini-2.5-flash", "litellm_max_tokens": 8192, "litellm_timeout": 120.0}
        assert litellm_config_values({"litellm_model": "openai/gpt-4o-mini"}, {})["litellm_model"] == "openai/gpt-4o-mini"

    @pytest.mark.parametrize("bad", ["0", "-1", "abc"])
    def test_invalid_budget_rejected(self, bad):
        with pytest.raises(ProviderConfigError, match="LITELLM_MAX_TOKENS"):
            litellm_config_values({"litellm_model": "m"}, {"LITELLM_MAX_TOKENS": bad})

    def test_missing_package_is_a_config_error(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "litellm", None)
        with pytest.raises(ProviderConfigError, match=r"pip install -r requirements/litellm\.txt"):
            LiteLLMProvider(make_cfg())


class TestValidation:
    def test_needs_no_cloud_keys_even_with_voiceover(self, monkeypatch):
        monkeypatch.setattr("importlib.util.find_spec", lambda name: object())
        validate_analysis_config(make_cfg(voiceover=True, api_key_gemini="", api_key_nvidia=""))

    def test_missing_model_fails_preflight(self, monkeypatch):
        monkeypatch.setattr("importlib.util.find_spec", lambda name: object())
        with pytest.raises(ProviderConfigError, match="LITELLM_MODEL"):
            validate_analysis_config(make_cfg(litellm_model=None))

    def test_missing_package_fails_preflight(self, monkeypatch):
        monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
        with pytest.raises(ProviderConfigError, match=r"pip install -r requirements/litellm\.txt"):
            validate_analysis_config(make_cfg())


class TestCli:
    @pytest.fixture
    def config(self, monkeypatch):
        for name, symbol in (("yt_dlp", "YoutubeDL"), ("faster_whisper", "WhisperModel")):
            stub = ModuleType(name)
            setattr(stub, symbol, object)
            monkeypatch.setitem(sys.modules, name, stub)
        from clipping import config as module
        return module

    def test_flag_selects_provider_and_model(self, config):
        cfg = config.build_config(["--url", "https://example.com/v", "--ai-provider", "litellm",
                                   "--litellm-model", "bedrock/anthropic.claude-sonnet-4-5"])
        assert cfg.ai_provider == "litellm"
        assert cfg.litellm_model == "bedrock/anthropic.claude-sonnet-4-5"
        assert cfg.litellm_max_tokens == 16384

    def test_model_from_environment(self, config):
        os.environ["LITELLM_MODEL"] = "vertex_ai/gemini-2.5-flash"
        cfg = config.build_config(["--url", "https://example.com/v", "--ai-provider", "litellm"])
        assert cfg.litellm_model == "vertex_ai/gemini-2.5-flash"

    def test_missing_model_is_rejected_at_startup(self, config):
        with pytest.raises(ProviderConfigError, match="LITELLM_MODEL"):
            config.build_config(["--url", "https://example.com/v", "--ai-provider", "litellm"])


def test_voiceover_routes_through_litellm(monkeypatch):
    calls = []

    class FakeProvider:
        @classmethod
        def from_cfg(cls, cfg):
            return cls()

        def generate_text(self, prompt, **kwargs):
            calls.append(kwargs)
            return '"Script from LiteLLM"'

    monkeypatch.setitem(sys.modules, "edge_tts", ModuleType("edge_tts"))
    monkeypatch.setattr("clipping.providers.litellm.LiteLLMProvider", FakeProvider)
    from clipping import voiceover

    script = voiceover.generate_commentary_script("[0.00 - 30.00] content", make_cfg(api_key_gemini=""))

    assert script == "Script from LiteLLM"
    assert calls == [{"temperature": 0.7, "top_p": 0.9, "max_tokens": 1024}]


class TestRealLiteLLM:
    """Real litellm exception types and SDK response objects (offline via mock_response)."""

    @pytest.fixture(autouse=True)
    def litellm(self):
        # Use the bundled model cost map; the default import fetches it over HTTP.
        os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
        return pytest.importorskip("litellm")

    def test_real_sdk_response_is_parsed(self, litellm, schema, clip, monkeypatch):
        real_completion = litellm.completion
        seen = []

        def completion(**kwargs):
            seen.append(kwargs)
            return real_completion(**kwargs, mock_response=json.dumps({"clips": [clip]}))

        monkeypatch.setattr(litellm, "completion", completion)
        provider = LiteLLMProvider(make_cfg())

        assert generate(provider, schema) == [clip]
        assert seen[0]["drop_params"] is True
