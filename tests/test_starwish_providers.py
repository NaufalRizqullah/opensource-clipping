"""Offline contracts for Starwish model choice, credential isolation and the editing worker."""

from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest
import yaml


AGENT = Path(__file__).resolve().parents[1] / "extension/agent/starwish/opensource-clipping"
MODELS = {"gemini": ["gemini-flash"], "nvidia": ["org/nim"], "vllm": ["studio"],
          "litellm": ["openai/gpt-4o-mini", "anthropic/claude-test", "groq/example",
                      "deepseek/deepseek-chat", "openrouter/deepseek/deepseek-chat"]}
BASE = "https://serve.example.org/v1"
STANDIN = "fake-standin-never-for-the-workspace"


@pytest.fixture(autouse=True)
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(AGENT))
    monkeypatch.delenv("OSC_AI_RELAY", raising=False)


@pytest.fixture
def configured(tmp_path, monkeypatch):
    from extension.agent.starwish.build_providers import build_providers
    import provider_api

    directory = tmp_path / "package"
    build_providers(directory, MODELS, BASE)
    monkeypatch.setattr(provider_api, "ROUTES", directory / "provider_routes.json")
    for key in provider_api.credentials(MODELS, BASE):
        monkeypatch.setenv(key, STANDIN)
    return directory


def request():
    from clipping.providers.shortlist import one_clip_schema

    return {"messages": [{"role": "system", "content": "choose"}, {"role": "user", "content": "dialogue"}],
            "budget": 128, "schema": one_clip_schema({"choice": {"type": "integer"}})}


def test_default_is_local_and_needs_no_ai_key(tmp_path, monkeypatch):
    import ai_settings
    import harness

    manifest = yaml.safe_load((AGENT / "agent.yaml").read_text(encoding="utf-8"))
    assert "credentials" not in manifest["harness"] and "install" not in manifest["harness"]
    assert manifest["inputs"]["params"]["properties"]["ai_provider"]["default"] == "qwen"
    assert ai_settings.provenance() == {"provider": "llama.cpp", "model": "Qwen/Qwen3-4B-GGUF",
                                        "quantization": "Q4_K_M"}
    path = tmp_path / "input.json"
    monkeypatch.setenv("STARWISH_REQUEST_FILE", str(path))
    calls = []
    monkeypatch.setattr(harness, "Workspace", lambda: SimpleNamespace(render=lambda *a, **kw: calls.append(kw)))
    for options in ({}, {"ai_provider": "qwen"}):
        path.write_text(json.dumps({"params": options}))
        harness.main()
    assert calls[0] == calls[1] and calls[0]["provider"] is None
    with pytest.raises(ValueError, match="full agent"):
        harness.main(manual_only=True)
    path.write_text(json.dumps({"params": {"ai_provider": "gemini"}}))
    with pytest.raises(ValueError, match="not enabled"):
        harness.main()
    assert len(calls) == 2


@pytest.mark.parametrize("options", [
    {"ai_provider": "unknown"}, {"ai_provider": None}, {"ai_provider": []},
    {"ai_provider": "litellm", "litellm_api_key": "forbidden"},
    {"ai_provider": "gemini", "gemini_api_key": "forbidden"},
    {"ai_provider": "vllm", "vllm_base_url": BASE},
    {"ai_provider": "vllm", "vllm_model": "bad model"},
    {"ai_provider": "litellm", "litellm_model": "no-prefix"},
    {"ai_provider": "vllm", "litellm_model": "openai/example"},
    {"ai_provider": "litellm", "litellm_max_tokens": True},
    {"ai_provider": "vllm", "local_max_tokens": 0},
    {"ai_provider": "vllm", "local_max_tokens": 131073},
    {"gemini_model": "gemini-flash"}, {"ai_provider": "nvidia", "reuse": True},
])
def test_invalid_settings_rejected_before_media_or_inference(options):
    import harness

    with pytest.raises(ValueError):
        harness.requested_video(options)


def test_provider_build_is_private_and_scoped(configured, tmp_path):
    from extension.agent.starwish.build_providers import build_providers

    manifest = yaml.safe_load((configured / "agent.yaml").read_text(encoding="utf-8"))
    keys = manifest["harness"]["credentials"]
    assert keys["VLLM_API_KEY"] == {"hosts": ["serve.example.org"], "header": "Authorization: Bearer {value}"}
    assert keys["ANTHROPIC_API_KEY"]["header"] == "x-api-key: {value}"
    assert keys["OPENAI_API_KEY"]["hosts"] == ["api.openai.com"]
    assert keys["OPENROUTER_API_KEY"]["hosts"] == ["openrouter.ai"]
    assert keys["DEEPSEEK_API_KEY"]["hosts"] == ["api.deepseek.com"]
    assert keys["NVIDIA_API_KEY"]["hosts"] == ["integrate.api.nvidia.com"]
    assert keys["GEMINI_API_KEY"]["hosts"] == ["generativelanguage.googleapis.com"]
    assert "litellm" in manifest["harness"]["install"]
    assert "provider_routes.json" in manifest["private"] and "provider_api.py" in manifest["private"]
    assert "credentials" not in manifest["workspace"] and "ai_relay.py" in manifest["workspace"]["install"]
    assert all(key not in json.dumps(manifest["tools"]) for key in keys)
    assert STANDIN not in (configured / "provider_routes.json").read_text()
    assert not (configured / ".env").exists()
    for name in ("ai_relay.py", "ai_settings.py", "provider_api.py", "qwen_worker.py", "LICENSE"):
        assert (configured / name).read_bytes() == (AGENT / name).read_bytes()
    target = tmp_path / "gemini"
    build_providers(target, {"gemini": MODELS["gemini"]})
    restricted = yaml.safe_load((target / "agent.yaml").read_text(encoding="utf-8"))
    properties = restricted["inputs"]["params"]["properties"]
    assert properties["ai_provider"]["enum"] == ["qwen", "gemini"]
    assert "litellm_model" not in properties and "install" not in restricted["harness"]
    with pytest.raises(FileExistsError):
        build_providers(target, MODELS, BASE)


@pytest.mark.parametrize("base", [None, "http://localhost", "https://host.org/other", "https://user@host.org",
                                  "https://host.org?token=sensitive", "https://host.org:1234"])
def test_no_userinfo_query_or_unapproved_route(base):
    from provider_api import credentials

    with pytest.raises(ValueError):
        credentials({"vllm": ["model"]}, base)
    with pytest.raises(ValueError):
        credentials({"litellm": ["unapproved/model"]}, None)


def test_unavailable_model_or_missing_key_does_not_fallback(configured, monkeypatch):
    from provider_api import Provider

    with pytest.raises(ValueError, match="not enabled"):
        Provider({"ai_provider": "litellm", "litellm_model": "openai/other"})
    monkeypatch.delenv("VLLM_API_KEY")
    with pytest.raises(ValueError, match="VLLM_API_KEY"):
        Provider({"ai_provider": "vllm"})


def test_job_uses_enabled_model_without_exposing_provider_configuration(configured, monkeypatch, tmp_path):
    import harness

    path = tmp_path / "job.json"
    path.write_text(json.dumps({"params": {"ai_provider": "vllm", "local_max_tokens": 750,
                                         "clips": 3, "hook_v2": True, "subtitle_mode": "plain"}}))
    monkeypatch.setenv("STARWISH_REQUEST_FILE", str(path))
    monkeypatch.setenv("STARWISH_MCP_URL", "https://example.invalid")
    monkeypatch.setenv("STARWISH_MCP_TOKEN", "fake")
    calls = []
    def rpc(self, method, params, **kwargs):
        if method != "tools/call":
            return {"protocolVersion": "2025-06-18", "tools": [{"name": "run_command"}]}
        assert params["name"] == "run_command"
        assert BASE not in str(params) and STANDIN not in str(params)
        calls.append(json.loads(params["arguments"]["stdin"]))
        state = {"kind": "waiting" if len(calls) == 1 else "done"}
        reply = {"exit_code": 0, "stdout": json.dumps(state)}
        return {"content": [{"type": "text", "text": json.dumps(reply)}]}
    monkeypatch.setattr(harness.Workspace, "rpc", rpc)
    harness.main()
    assert calls == [{"provider": "vllm", "model": "studio", "job": {
        "video_id": None, "clips": 3, "hook_v2": True, "subtitle_mode": "plain"}}, {}]


def test_invalid_json_or_out_of_order_reply_cannot_select_a_clip(tmp_path, monkeypatch):
    import ai_relay
    from clipping.providers.base import InvalidOutputError

    def answer(path, packet):
        (tmp_path / "response").write_text(json.dumps({"id": packet["id"], "content": '{"clips":[{"choice":false}]}'}))
    monkeypatch.setattr(ai_relay, "write_packet", answer)
    with pytest.raises(InvalidOutputError, match="schema"):
        ai_relay.RemoteModel(tmp_path).complete(**request())
    (tmp_path / "request").write_text('{"id":"current"}')
    with pytest.raises(ValueError, match="sequence"):
        ai_relay.exchange(tmp_path, {"id": "older"})


def test_remote_long_transcript_is_split_and_every_cue_seen(tmp_path, monkeypatch):
    import ai_relay
    from highlight import select_highlights

    seen = set()
    def answer(path, packet):
        fields = packet["schema"]["properties"]["clips"]["items"]["properties"]
        if "choice" in fields:
            text = packet["messages"][-1]["content"]
            seen.update(word for word in text.split() if word.startswith("cue_"))
            chosen = {"choice": 1, "viral_score": 95 if "cue_159" in text else 12}
        else:
            chosen = {"title": "Title", "reason": "Explanation"}
        content = json.dumps({"clips": [chosen]})
        (tmp_path / "response").write_text(json.dumps({"id": packet["id"], "content": content}))

    monkeypatch.setattr(ai_relay, "write_packet", answer)
    transcript = "\n".join(f"[{i*3} - {i*3+3}] cue_{i} " + "dialog 世界 " * 16 for i in range(160))
    chosen = select_highlights(transcript, ai_relay.RemoteModel(tmp_path), 3)
    assert len(chosen) == 3 and chosen[0]["windows_evaluated"] > 1
    assert seen == {f"cue_{i}" for i in range(160)}


@pytest.mark.parametrize("name,host,path", [
    ("gemini", "generativelanguage.googleapis.com", "/v1beta/openai/chat/completions"),
    ("nvidia", "integrate.api.nvidia.com", "/v1/chat/completions"),
    ("vllm", "serve.example.org", "/v1/chat/completions"),
])
def test_scoped_http_requests_and_redacted_errors(configured, monkeypatch, name, host, path):
    import provider_api

    calls = []
    reply = BytesIO(json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}]}).encode())
    reply.status = 200
    monkeypatch.setattr(provider_api, "HTTPSConnection", lambda site, timeout: SimpleNamespace(
        request=lambda *args: calls.append((site, timeout, *args)), getresponse=lambda: reply, close=lambda: None))
    options = {"local_max_tokens": 50} if name == "vllm" else {}
    provider = provider_api.Provider({"ai_provider": name, **options})
    packet = dict(request(), model="wrong", api_base="https://untrusted.invalid", tools=["bad"])
    assert provider.complete(packet, 80) == {"content": "ok"}
    site, timeout, method, target, encoded, headers = calls[0]
    assert (site, timeout, method, target) == (host, 80, "POST", path)
    assert headers["Authorization"] == "Bearer " + STANDIN
    body = json.loads(encoded)
    assert body["model"] == MODELS[name][0] and "api_base" not in body and "tools" not in body
    assert body["max_tokens"] == options.get("local_max_tokens", 1024)
    if name == "vllm":
        assert body["structured_outputs"]["json"] == packet["schema"]
    elif name == "nvidia":
        assert body["nvext"]["guided_json"] == packet["schema"]
    else:
        assert body["response_format"]["json_schema"]["schema"] == packet["schema"]
    reply.status = 401
    assert provider.complete(packet, 80) == {"error": "HTTP 401"}


def test_litellm_uses_selected_model_and_hides_failures(configured, monkeypatch, capsys):
    from provider_api import Provider

    calls = []
    def complete(**kw):
        calls.append(kw)
        print(STANDIN, file=sys.stderr)
        if len(calls) == 1:
            return SimpleNamespace(choices=[SimpleNamespace(finish_reason="length", message=SimpleNamespace(content="{}"))])
        raise RuntimeError(STANDIN)

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=complete))
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(sys, "path", sys.path.copy())
    provider = Provider({"ai_provider": "litellm", "litellm_model": "anthropic/claude-test", "litellm_max_tokens": 222})
    assert provider.complete(request(), 45) == {"error": "incomplete response"}
    assert provider.complete(request(), 45) == {"error": "provider request failed"}
    assert calls[0]["model"] == "anthropic/claude-test" and calls[0]["max_tokens"] == 222
    assert calls[0]["api_key"] == STANDIN and calls[0]["timeout"] == 45
    assert calls[0]["api_base"] == "https://api.anthropic.com"
    assert STANDIN not in capsys.readouterr().err


def test_harness_to_real_worker_and_back_without_a_model(configured, tmp_path, monkeypatch):
    """Exercise process lifetime, sequential exchanges, parsing and selection. No API, ASR or video."""
    import harness
    from provider_api import Provider

    relay = tmp_path / "ai_relay.py"
    shutil.copyfile(AGENT / relay.name, relay)
    (tmp_path / "workspace_job.py").write_text("""
import json, os, subprocess, sys
from pathlib import Path
from ai_settings import provenance

def run(input_dir, output_dir, job, *, job_id):
    assert job_id == "relay"
    assert job == {"video_id": None, "clips": 1}
    assert "OPENAI_API_KEY" not in os.environ
    root = Path(__file__).parent
    transcript = "[0 - 15] An opening.\\n[15 - 33] The answer."
    subprocess.run([sys.executable, os.environ["WORKER"], str(root / "clip.json"), "1"],
                   input=transcript, text=True, check=True)
    (root / "model.json").write_text(json.dumps(provenance()))
""", encoding="utf-8")
    workspace = object.__new__(harness.Workspace)
    env = {key: val for key, val in os.environ.items() if "KEY" not in key and "TOKEN" not in key}
    env.update(PYTHONPATH=os.pathsep.join([str(AGENT), str(AGENT.parents[3]), env.get("PYTHONPATH", "")]),
               WORKER=str(AGENT / "qwen_worker.py"))
    packets = []
    def rpc(method, params):
        assert method == "tools/call" and params["name"] == "run_command"
        args = params["arguments"]
        assert STANDIN not in str(args) and "api.openai.com" not in str(args)
        packets.append(json.loads(args["stdin"]))
        result = subprocess.run([sys.executable, str(relay), str(tmp_path / "relay")], input=args["stdin"],
                                text=True, capture_output=True, env=env, timeout=25, check=True)
        return {"content": [{"type": "text", "text": result.stdout}]}

    monkeypatch.setattr(workspace, "rpc", rpc)
    replies = iter([{"choice": 1, "viral_score": 90}, {"title": "Opening", "reason": "Closes the loop"}])
    def fake_sdk(**kwargs):
        assert kwargs["model"] == MODELS["litellm"][0]
        message = SimpleNamespace(content=json.dumps({"clips": [next(replies)]}))
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=message)])
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=fake_sdk))
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    workspace.render_remote({"video_id": None, "clips": 1}, Provider({"ai_provider": "litellm"}))
    assert sum("content" in packet for packet in packets) == 2
    assert json.loads((tmp_path / "clip.json").read_text())[0]["title"] == "Opening"
    assert json.loads((tmp_path / "model.json").read_text()) == {"provider": "litellm", "model": "openai/gpt-4o-mini"}
