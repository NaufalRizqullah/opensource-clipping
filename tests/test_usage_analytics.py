"""Local CLI usage reports. Fake media and SDK calls only."""

from decimal import Decimal
import json
import sys
from types import SimpleNamespace as NS

import pytest

import clipping
import main
from clipping.providers.ai_config import AiSettings
from clipping.providers.litellm import LiteLLMProvider
from clipping.providers.pricing import response_usage
from clipping.usage import RequestSeries, UsageReport, observe_response, record_candidates, record_result
from clipping.usage_summary import global_usage


URL = "https://example.test/video?token=PRIVATE-URL"
MODEL = "openai/ofox-hosted"


@pytest.fixture(autouse=True)
def isolate(monkeypatch):
    monkeypatch.delenv("OSC_LLM_PRICING", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "PRIVATE-KEY")


def run_cli(pipeline, monkeypatch, *args):
    monkeypatch.chdir(pipeline.root)
    monkeypatch.setattr(sys, "argv", ["main.py", "--url", *args, "--use-dlp-subs"])
    main.main()
    return read(pipeline.root / "outputs")


def read(folder):
    text = (folder / "llm_usage.json").read_text(encoding="utf-8")
    assert "PRIVATE" not in text
    return json.loads(text)


def config(folder):
    return NS(outputs_dir=str(folder), source_platform="youtube", ai_provider="litellm",
              litellm_model=MODEL, litellm_api_key="PRIVATE-KEY",
              ai_settings=AiSettings(provider="litellm", model=MODEL, strategy="full"))


def response(content, **usage):
    return NS(model="served-model", usage=usage,
              choices=[NS(finish_reason="stop", message=NS(content=content))],
              _hidden_params={"custom_llm_provider": "openai", "headers": {"Authorization": "PRIVATE"}})


def test_cli_one_then_batch_then_cached_preserves_history_and_manifest(pipeline, monkeypatch):
    folder = pipeline.root / "outputs"
    calls = []

    def analyze(transcript, cfg):
        calls.append(cfg)
        with RequestSeries("single_inference", "gemini", cfg.gemini_model).attempt():
            if len(calls) == 2:
                raise RuntimeError("PRIVATE-ERROR")
            observe_response(NS(usage_metadata=NS(prompt_token_count=50, candidates_token_count=8,
                                                   thoughts_token_count=2, total_token_count=60)))
        return [{"rank": 1, "start_time": 20, "end_time": 45}]

    monkeypatch.setattr(clipping.engine, "analyze_with_ai", analyze)
    first = run_cli(pipeline, monkeypatch, URL)
    assert not (folder / "batch_manifest.json").exists()
    assert first["global_usage"]["total_tokens"] == 60
    assert Decimal(first["global_usage"]["llm_cost_usd"]) == Decimal("0.000055")
    single, = first["executions"]
    assert single["status"] == "completed"
    video, = single["videos"]
    assert video["clips"] == [dict(rank=1, start_time=20, end_time=45, exported=True, review_status="pending")]
    assert video["summary"]["usable_clips"] == 0
    assert video["summary"]["cost_per_usable_clip_usd"] is None
    assert video["pipeline_stages"]["transcribe"]["status"] == "completed"

    second = run_cli(pipeline, monkeypatch, URL, URL)
    batch = json.loads((folder / "batch_manifest.json").read_text(encoding="utf-8"))
    assert (batch["success"], batch["failed"]) == (1, 1)
    old, new = second["executions"]
    assert old == single
    assert new["status"] == "partially_completed"
    assert new["execution_id"] == second["latest_execution_id"] != first["latest_execution_id"]
    assert len({v["video_id"] for v in new["videos"]}) == 2
    total = second["global_usage"]
    assert (total["total_videos"], total["successful_videos"], total["failed_videos"]) == (3, 2, 1)
    assert total["total_tokens"] is None and total["known_tokens"] == 120
    assert total["llm_cost_usd"] is None and not total["cost_complete"]
    assert Decimal(total["known_llm_cost_usd"]) == Decimal("0.00011")
    assert total["unknown_cost_requests"] == 1
    assert total["requests"] == 3
    last = run_cli(pipeline, monkeypatch, URL, "--load-gemini-json")
    cached = last["executions"][-1]["videos"][0]
    assert cached["analysis_cached"] and cached["requests"] == []
    assert cached["summary"]["llm_cost_usd"] == "0"
    assert last["global_usage"]["total_executions"] == 3
    assert last["global_usage"]["requests"] == len(calls) == 3


def test_litellm_repair_voiceover_and_shared_request_are_each_billed_once(tmp_path, monkeypatch):
    pricing = tmp_path / "rates.json"
    pricing.write_text(json.dumps({f"litellm:{MODEL}": {
        "input_per_million": "2", "output_per_million": "4", "cached_per_million": "0.1",
    }}))
    monkeypatch.setenv("OSC_LLM_PRICING", str(pricing))
    cfg = config(tmp_path)
    clip = dict(rank=1, start_time=1, end_time=35, viral_score=80,
                hook_start_time=1, hook_end_time=4, keep_segments=[], broll_list=[],
                hook_v2=dict(enabled=False, items=[]))
    usage = dict(prompt_tokens=100, completion_tokens=30, total_tokens=130,
                 prompt_tokens_details={"cached_tokens": 20}, completion_tokens_details={"reasoning_tokens": 9})
    outcomes = iter([response("PRIVATE-INVALID", **usage),
                     response(json.dumps({"clips": [clip]}), **usage),
                     response("PRIVATE-VOICEOVER", **usage, cost_usd="0.01")])
    provider = LiteLLMProvider(cfg, completion=lambda **kw: next(outcomes))
    transcript = "[0 - 55] PRIVATE-TRANSCRIPT"
    with UsageReport(cfg, 2) as report:
        with RequestSeries("shared", "litellm", MODEL).attempt():
            observe_response(response("PRIVATE-SHARED", cost_usd="0.02"))
        with report.video(0):
            result = provider.generate_clips(
                "PRIVATE-PROMPT\n" + transcript, {"type": "array", "items": {"type": "object"}},
                transcript=transcript, requested_clips=1,
            )
            record_candidates(result)
            assert provider.generate_text("PRIVATE") == "PRIVATE-VOICEOVER"
            assert read(tmp_path)["executions"][0]["status"] == "running"
            record_result(NS(status="completed", clips=[NS(rank=1)]))
        with report.video(1):
            record_result(NS(status="failed", clips=[]))

    data = read(tmp_path)
    run, = data["executions"]
    video = run["videos"][0]
    bad, retry, voice = video["requests"]
    assert bad["error_code"] == "invalid_output" and bad["status"] == "failed"
    assert retry["retry_attempt"] == 1 and retry["parent_request_id"] == bad["request_id"]
    assert retry["requested_model"] == MODEL and retry["actual_model"] == "served-model"
    assert retry["pricing_snapshot"]["source"] == "custom"
    assert Decimal(retry["cost_usd"]) == Decimal("0.000282")
    assert retry["cached_tokens"] == 20 and retry["reasoning_tokens"] == 9
    assert voice["stage"] == "voiceover_inference" and voice["parent_request_id"] is None
    assert voice["cost_type"] == "actual"
    assert video["stages"]["single_inference"]["requests"] == 2
    assert video["stages"]["single_inference"]["status"] == "completed"
    assert video["summary"]["total_tokens"] == 390
    assert video["summary"]["cached_tokens"] == 60
    assert video["summary"]["reasoning_tokens"] == 27
    assert Decimal(video["summary"]["cost_per_generated_clip_usd"]) == Decimal("0.010564")
    assert run["shared_requests"][0]["video_id"] is None
    rows = video["requests"] + run["shared_requests"]
    assert len({r["request_id"] for r in rows}) == 4
    assert all(r["execution_id"] == run["execution_id"] for r in rows)
    for total in (run["summary"], data["global_usage"]):
        assert Decimal(total["llm_cost_usd"]) == sum(Decimal(r["cost_usd"]) for r in rows)
        assert Decimal(total["total_cost_usd"]) == Decimal("0.030564")
        assert total["requests"] == 4 and total["failed_requests"] == total["retries"] == 1
        assert Decimal(total["retry_cost_usd"]) == Decimal("0.000282")
    video["clips"][0]["review_status"] = "accepted"
    assert Decimal(global_usage([run])["cost_per_usable_clip_usd"]) == Decimal("0.030564")
    pricing.write_text("{}")
    with UsageReport(cfg, 1) as other:
        with other.video(0):
            record_result(NS(status="completed", clips=[]))
    video["clips"][0]["review_status"] = "pending"
    assert read(tmp_path)["executions"][0] == run


def test_cancelled_cli_keeps_usage_and_does_not_start_remaining_video(pipeline, monkeypatch):
    def interrupted(*args):
        with RequestSeries("chunk_inference", "litellm", MODEL).attempt():
            observe_response(response("PRIVATE", cost_usd="0.004"))
        raise KeyboardInterrupt

    monkeypatch.setattr(clipping.engine, "analyze_with_ai", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_cli(pipeline, monkeypatch, URL, URL)
    run, = read(pipeline.root / "outputs")["executions"]
    assert run["status"] == "cancelled" and run["finished_at"]
    assert [v["status"] for v in run["videos"]] == ["cancelled", "queued"]
    assert run["summary"]["pending_videos"] == 1
    assert run["summary"]["total_cost_usd"] == "0.004"
    assert run["summary"]["cost_per_generated_clip_usd"] is None


def test_partial_render_counts_only_verified_exports(pipeline, monkeypatch):
    pipeline.state.clips = [{"rank": 1}, {"rank": 2}]
    pipeline.state.results = [
        dict(rank=1, status="success", video_exists=True, video_path="clip #1.mp4"),
        dict(rank=2, status="success", video_exists=True, video_path="missing.mp4"),
    ]
    run, = run_cli(pipeline, monkeypatch, URL)["executions"]
    video, = run["videos"]
    assert run["status"] == video["status"] == "partially_completed"
    assert video["summary"]["exported_clips"] == 1
    assert video["summary"]["pending_clips"] == 2
    assert video["summary"]["accepted_clips"] == 0


def test_transport_error_and_absent_usage_do_not_imply_free(tmp_path):
    cfg = config(tmp_path)
    error = RuntimeError("Authorization: Bearer PRIVATE-SECRET")
    error.status_code = 429

    def fail(**kwargs):
        raise error

    with UsageReport(cfg, 1) as report, report.video(0):
        with pytest.raises(RuntimeError):
            LiteLLMProvider(cfg, completion=fail).generate_text("PRIVATE-PROMPT")
        with RequestSeries("single_inference", "vllm", "unpriced").attempt():
            observe_response(NS())
        record_result(NS(status="failed", clips=[]))
    run, = read(tmp_path)["executions"]
    first, second = run["videos"][0]["requests"]
    assert first["http_status"] == 429 and first["status"] == "failed"
    assert first["cost_type"] == second["cost_type"] == "unknown"
    assert run["summary"]["total_cost_usd"] is None
    assert run["summary"]["unknown_cost_requests"] == 2
    assert run["summary"]["missing_usage_requests"] == 2


def test_gemini_native_adapter_and_voiceover_fallback(tmp_path, monkeypatch):
    from clipping import voiceover
    from clipping.providers.gemini import GeminiAdapter, GeminiProvider
    from clipping.providers.orchestrator import AiOrchestrator

    model = "gemini-3-flash-preview"
    cfg = NS(outputs_dir=tmp_path, ai_provider="gemini", gemini_model=model,
             ai_settings=AiSettings(provider="gemini", model=model),
             api_key_gemini="PRIVATE", gemini_fallback_model="fallback")
    success = NS(
        text="PRIVATE-CONTENT", candidates=[NS(finish_reason="stop")],
        sdk_http_response=NS(status_code=200), model_version="gemini-served",
        usage_metadata=NS(prompt_token_count=100, candidates_token_count=7, thoughts_token_count=3,
                          total_token_count=110, cached_content_token_count=40),
    )
    outcomes = iter([success, TimeoutError("PRIVATE"), success])

    def generate(**kwargs):
        result = next(outcomes)
        if isinstance(result, Exception):
            raise result
        return result

    client = NS(models=NS(generate_content=generate))
    monkeypatch.setattr(voiceover.genai, "Client", lambda **kwargs: client)
    adapter = GeminiAdapter(GeminiProvider(cfg, generate_json=None, timeout_ms=5000))
    with UsageReport(cfg, 1) as report, report.video(0):
        assert AiOrchestrator(adapter, cfg).complete_text("PRIVATE") == success.text
        assert voiceover.generate_commentary_script("PRIVATE", cfg) == success.text
        record_result(NS(status="completed", clips=[]))
    first, failed, fallback = read(tmp_path)["executions"][0]["videos"][0]["requests"]
    assert first["http_status"] == 200 and first["actual_model"] == "gemini-served"
    assert first["output_tokens"] == 10 and first["total_tokens"] == 110
    assert Decimal(first["cached_cost_usd"]) == Decimal("0.000002")
    assert Decimal(first["cost_usd"]) == Decimal("0.000062")
    assert failed["status"] == "failed" and failed["parent_request_id"] is None
    assert fallback["parent_request_id"] == failed["request_id"]
    assert fallback["requested_model"] == "fallback"


def test_litellm_sdk_pricing_and_explicit_charges(monkeypatch):
    monkeypatch.setitem(sys.modules, "litellm", NS(model_cost={MODEL: {
        "input_cost_per_token": 0.000001, "output_cost_per_token": 0.000002,
    }}))
    item = response("PRIVATE", prompt_tokens=10, completion_tokens=4)
    assert Decimal(response_usage(item, "litellm", MODEL, {})["cost_usd"]) == Decimal("0.000018")
    item._hidden_params["response_cost"] = "0.0000000021"
    usage = response_usage(item, "litellm", MODEL, {})
    assert usage["cost_type"] == "estimated" and usage["cost_usd"] == "0.0000000021"
    item.usage["cost"] = 0
    assert response_usage(item, "litellm", MODEL, {})["cost_type"] == "free"
    item.usage["cost"] = "0.001"
    assert response_usage(item, "litellm", MODEL, {})["cost_type"] == "actual"
    free = {"vllm:local": {"input_per_million": "0", "output_per_million": "0"}}
    assert response_usage(None, "vllm", "local", free)["cost_type"] == "free"
    unknown = response("PRIVATE")
    unknown._hidden_params["response_cost"] = 0
    assert response_usage(unknown, "litellm", "unpriced", {})["cost_usd"] is None


def test_unreadable_history_and_io_failure_do_not_overwrite_original(pipeline, monkeypatch, capsys):
    folder = pipeline.root / "outputs"
    folder.mkdir()
    original = folder / "llm_usage.json"
    original.write_text("broken")
    monkeypatch.chdir(pipeline.root)
    monkeypatch.setattr(sys, "argv", ["main.py", "--url", URL])
    main.main()
    assert original.read_text() == "broken"
    alternate, = folder.glob("llm_usage_*.json")
    assert json.loads(alternate.read_text(encoding="utf-8"))["global_usage"]["total_executions"] == 1
    assert "Riwayat" in capsys.readouterr().err
    original.write_text('{"schema_version":1,"executions":[]}')
    original.with_suffix(".json.tmp").mkdir()
    main.main()
    assert "tidak dapat diperbarui" in capsys.readouterr().err
    assert pipeline.calls.render == [1, 1]
    assert json.loads(original.read_text())["executions"] == []
