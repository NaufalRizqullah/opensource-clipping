"""The same orchestration contract against mocked vLLM, Gemini and LiteLLM adapters."""

import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from clipping.providers.ai_config import AiSettings
from clipping.providers.schema import build_clips_schema

TRANSCRIPT = "[0 - 60] Topik singkat yang lengkap.\n"


def clip(start=10, end=40, score=80):
    return {
        "rank": 1, "viral_score": score, "start_time": start, "end_time": end,
        "hook_start_time": start, "hook_end_time": min(start + 3, end),
        "bgm_mood": "chill", "typography_plan": [], "broll_list": [],
        "recommended_visual_broll_hook": [], "title_indonesia": "Judul",
        "title_inggris": "Title", "hastag": "#tag", "description_hook": "Hook",
        "description_context": "Context", "keyword_tags": ["tag"],
        "tiktok_title_id": "Judul", "tiktok_caption_id": "Caption",
        "tiktok_caption": "Caption", "alasan": "Reason",
        "klasifikasi_akun": {
            "tipe_akun": "education", "akun_tujuan": "Edu", "confidence": 90,
            "angle_utama": "Angle", "alasan": "Reason", "kata_kunci_pendukung": [],
            "bio_akun": "Bio", "alternatif_akun": {
                "tipe_akun": "education", "akun_tujuan": "Edu", "alasan": "Reason",
            },
        },
        "hook_v2": {"enabled": False, "items": [], "transition": {"type": "glitch"}},
        "keep_segments": [{"start_time": start, "end_time": end}],
    }


SCHEMA = build_clips_schema({"education": {}})
PROMPT = "Instruksi analisis.\nTranskrip:\n" + TRANSCRIPT
SETTINGS = dict(
    provider="litellm", model="anthropic/claude-sonnet-4-5", chunk_mode="auto",
    strategy="full", max_output_tokens=256, chunk_overlap=0,
)


def test_vllm_shared_path_uses_orchestrator(tmp_path):
    from clipping.providers.vllm import VllmProvider

    completions = []
    def respond(request):
        if request.url.path.endswith("/v1/models"):
            return httpx.Response(200, json={"data": [{"id": "served-alias", "max_model_len": 128000}]})
        if request.url.path.endswith("/tokenize"):
            body = json.loads(request.content)
            count = sum(len(str(message.get("content", ""))) for message in body["messages"]) // 4 + 20
            return httpx.Response(200, json={"count": count, "max_model_len": 128000})
        completions.append(json.loads(request.content))
        if len(completions) == 1:
            return httpx.Response(200, json={
                "choices": [{"message": {"role": "assistant", "content": "not json"},
                             "finish_reason": "stop"}],
            })
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": json.dumps({"clips": [clip()]})},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        })

    client = httpx.Client(transport=httpx.MockTransport(respond), follow_redirects=False)
    cfg = SimpleNamespace(
        ai_provider="vllm", ai_settings=AiSettings(**{**SETTINGS, "provider": "vllm"}),
        outputs_dir=str(tmp_path), vllm_model="served-alias",
        vllm_base_url="http://inference.test:8001", api_key_vllm="synthetic",
        local_max_tokens=512, vllm_context_limit=128000, vllm_timeout=900,
    )
    try:
        with VllmProvider(cfg, http_client=client, sleep=lambda _: None) as provider:
            result = provider.generate_clips(
                PROMPT, SCHEMA, transcript=TRANSCRIPT, requested_clips=1,
            )
    finally:
        client.close()
    assert len(result) == 1
    assert len(completions) == 2  # invalid JSON repaired once
    assert cfg.ai_run_meta["actual_provider"] == "vllm"
    assert cfg.ai_run_meta["status"] == "completed"
    assert (tmp_path / "ai_checkpoint.json").is_file()


def litellm_response(content, finish_reason="stop"):
    return SimpleNamespace(
        choices=[SimpleNamespace(finish_reason=finish_reason,
                                 message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


def test_litellm_shared_path_uses_orchestrator(tmp_path):
    from clipping.providers.litellm import LiteLLMProvider

    calls = []
    def completion(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return litellm_response("SECRET-MODEL-TEXT")
        return litellm_response(json.dumps({"clips": [clip()]}))

    cfg = SimpleNamespace(
        ai_provider="litellm", ai_settings=AiSettings(**SETTINGS),
        outputs_dir=str(tmp_path), litellm_model="anthropic/claude-sonnet-4-5",
        litellm_max_tokens=16384, litellm_timeout=900,
    )
    result = LiteLLMProvider(cfg, completion=completion).generate_clips(
        PROMPT, SCHEMA, transcript=TRANSCRIPT, requested_clips=1,
    )
    assert len(result) == 1
    assert all(call["num_retries"] == 0 for call in calls)
    repair = calls[1]["messages"][-1]["content"]
    assert "Write the full answer again" in repair
    assert "SECRET-MODEL-TEXT" not in json.dumps(calls[1]["messages"])
    assert cfg.ai_run_meta["actual_provider"] == "litellm"
    assert cfg.ai_run_meta["status"] == "completed"


def test_litellm_shared_path_chunks_within_request_budget(tmp_path, monkeypatch):
    from clipping.providers.litellm import LiteLLMProvider

    source = "\n".join(
        f"[{index * 10}.00 - {index * 10 + 10}.00] Bagian {index} dengan kalimat topik."
        for index in range(120)
    )
    calls = []
    def completion(**kwargs):
        calls.append(kwargs)
        import re
        stamps = re.findall(r"\[(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\]",
                            kwargs["messages"][-1]["content"])
        end = float(stamps[-1][1])
        start = max(float(stamps[0][0]), end - 60)
        return litellm_response(json.dumps({"clips": [clip(start, end)]}))

    cfg = SimpleNamespace(
        ai_provider="litellm", ai_settings=AiSettings(**{**SETTINGS, "request_budget": 2000}),
        outputs_dir=str(tmp_path), litellm_model="anthropic/claude-sonnet-4-5",
        litellm_max_tokens=256, litellm_timeout=900,
    )
    result = LiteLLMProvider(cfg, completion=completion).generate_clips(
        "Instruksi.\nTranskrip:\n" + source, SCHEMA, transcript=source, requested_clips=1,
    )
    assert len(calls) > 1
    assert max(request["total_tokens"] for request in cfg.ai_run_meta["requests"]) <= 2000
    assert len(result) == 1


def test_gemini_shared_path_uses_orchestrator(tmp_path, monkeypatch):
    from clipping.providers.gemini import GeminiProvider
    import google.genai as genai

    calls = []
    class Models:
        def generate_content(self, *, model, contents, config):
            calls.append({"model": model, "contents": contents, "config": config})
            text = "not json" if len(calls) == 1 else json.dumps({"clips": [clip()]})
            return SimpleNamespace(
                text=text, candidates=[SimpleNamespace(finish_reason="STOP")],
                usage_metadata=None,
            )

    class Client:
        def __init__(self, **kwargs):
            self.models = Models()

    monkeypatch.setattr(genai, "Client", Client)
    cfg = SimpleNamespace(
        ai_provider="gemini",
        ai_settings=AiSettings(**{**SETTINGS, "provider": "gemini", "model": "gemini-3-flash-preview"}),
        outputs_dir=str(tmp_path), api_key_gemini="synthetic",
        gemini_model="gemini-3-flash-preview", gemini_fallback_model="gemini-2.5-flash",
        jumlah_clip=1, durasi_hook=5,
    )
    provider = GeminiProvider(cfg, generate_json=lambda **kwargs: None, timeout_ms=1000)
    result = provider.generate_clips_shared(
        PROMPT, SCHEMA, transcript=TRANSCRIPT, requested_clips=1,
    )
    assert len(result) == 1
    assert len(calls) == 2
    assert calls[0]["model"] == "gemini-3-flash-preview"
    assert calls[0]["config"].response_schema["type"] == "OBJECT"
    assert calls[0]["config"].response_schema["properties"]["clips"]["type"] == "ARRAY"
    assert cfg.ai_run_meta["actual_provider"] == "gemini"
    assert cfg.ai_run_meta["status"] == "completed"


def test_nvidia_cli_uses_shared_windows_and_never_falls_back(tmp_path, monkeypatch):
    import openai
    from unittest.mock import MagicMock
    from clipping import engine
    from clipping.config import build_runtime_config
    from clipping.providers.base import ProviderConfigError
    from clipping.providers.validation import validate_analysis_config

    cfg = build_runtime_config(
        base_dir=str(tmp_path), url_list=["https://example.invalid"],
        options={"ai_provider": "nvidia", "vllm_chunk_transcript": True,
                 "ai_strategy": "full", "clips": 1},
        environ={"NVIDIA_API_KEY": "test-key", "GOOGLE_API_KEY": "unused"},
    )
    monkeypatch.setattr(engine, "analyze_with_gemini", lambda *a: pytest.fail("unexpected fallback"))
    client = MagicMock()
    monkeypatch.setattr(openai, "OpenAI", client)
    create = client.return_value.__enter__.return_value.chat.completions.create
    responses = []
    for i in (0, 60):
        item = clip(i, i + 40)
        item["klasifikasi_akun"]["tipe_akun"] = "Life"
        item["klasifikasi_akun"]["alternatif_akun"]["tipe_akun"] = "Business"
        responses.append(litellm_response(json.dumps({"clips": [item]})))
    create.side_effect = responses
    result = engine.analyze_with_ai("[0 - 60] First.\n[60 - 120] Second.", cfg)
    assert len(result) == 1 and create.call_count == 2
    assert cfg.ai_run_meta["actual_provider"] == "nvidia" and not cfg.ai_run_meta["fallback_used"]
    assert create.call_args.kwargs["extra_body"]["nvext"]["guided_json"]["type"] == "object"
    assert client.call_args.kwargs["max_retries"] == 0
    cfg.api_key_nvidia = ""
    with pytest.raises(ProviderConfigError, match="NVIDIA_API_KEY"):
        validate_analysis_config(cfg)
    with pytest.raises(ProviderConfigError, match="NVIDIA_API_KEY"):
        engine.analyze_with_ai("[0 - 60] First.", cfg)


def test_vllm_server_ceiling_is_checked_before_completion(tmp_path):
    from clipping.providers.base import ContextOverflowError, ProviderConfigError
    from clipping.providers.vllm import VllmProvider

    def respond(req):
        if req.url.path.endswith("/v1/models"):
            return httpx.Response(200, json={"data": [{"id": "served", "max_model_len": 8192}]})
        if req.url.path.endswith("/tokenize"):
            return httpx.Response(200, json={"count": 100, "max_model_len": 128})
        pytest.fail("An oversized completion reached the server")

    cfg = SimpleNamespace(
        ai_provider="vllm", ai_settings=AiSettings(provider="vllm", model="served", chunk_mode="off"),
        outputs_dir=str(tmp_path), vllm_model="served", vllm_base_url="http://inference.test:8001",
        api_key_vllm="test", local_max_tokens=512, vllm_context_limit=128000, vllm_timeout=900,
    )
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        with VllmProvider(cfg, http_client=client) as provider:
            with pytest.raises((ProviderConfigError, ContextOverflowError)):
                provider.generate_clips(PROMPT, SCHEMA, transcript=TRANSCRIPT, requested_clips=1)
    assert cfg.ai_run_meta["limits"]["planning_bound"] == 128
