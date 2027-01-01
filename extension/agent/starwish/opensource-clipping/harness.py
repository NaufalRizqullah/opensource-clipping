"""Deterministic Starwish harness. Video and output files stay on the workspace VM."""

import json
import os
from pathlib import Path
import re
import secrets
import sys
import time
from urllib.request import Request, urlopen

from ai_settings import AI_FIELDS, validate_ai
from clip_batch import BATCH_SECONDS, DELIVERY_SECONDS, MAX_REMOTE_CALLS
from bgm import validate_bgm_settings
from caption_sources import (DEFAULT_WHISPER_DEVICE, DEFAULT_WHISPER_MODEL,
                             validate_subtitle_source, validate_whisper)
from clip_ranges import normalize_broll, normalize_hook, normalize_ranges, validate_clip_count, validate_hook_v2, validate_reuse
from framing import validate_face_tracking, validate_speaker_focus, validate_track_deadzone
from caption_timing import (DEFAULT_RENDER_HEIGHT, validate_render_size, validate_font_style,
                            validate_subtitle_mode, validate_words_per_sub)
from hook_v2 import validate_hook_v2_items
from watermark import normalize_watermark
from silence_trim import validate_silence_trim
from kinetic import TEXT_SETTINGS, validate_text_settings
from video_effects import EFFECT_SETTINGS, validate_effects
from video_quality import QUALITY_SETTINGS, quality_overrides
from video_sources import PublicVideo, source_from_params
from voiceover import validate_voiceover


# CTranslate2 uses CUDA 12 libraries from workspace.install with the host GPU driver.
WORKSPACE_TIMEOUT = BATCH_SECONDS
RUNNING_STAGE = re.compile(r"running (?:source|captions|selecting|render-(?:[1-9]|[12]\d|30)|social-metadata|bgm-mood)")
WORKSPACE_PYTHON = (
    'PYTHONPATH=/opt/osc-render-deps '
    'LD_LIBRARY_PATH="/opt/osc-nvidia/cublas/lib:'
    '/opt/osc-nvidia/cudnn/lib:'
    '/opt/osc-nvidia/cuda_runtime/lib:'
    '/opt/osc-nvidia/cuda_nvrtc/lib'
    '${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" python3 /usr/local/lib/opensource-clipping/'
)
WORKSPACE_COMMAND = WORKSPACE_PYTHON + "workspace_job.py"


def subtitle_source_option(params):
    """Translate Studio's switch at the input boundary. Omitted options stay absent on reuse."""
    if "use_dlp_subs" in params:
        if type(params["use_dlp_subs"]) is not bool or "subtitle_source" in params:
            raise ValueError("Use a boolean use_dlp_subs or subtitle_source, not both.")
        return "auto" if params["use_dlp_subs"] else "whisper"
    return params.get("subtitle_source")


def requested_video(params):
    supported = {"youtube_url", "url", "source", "clips", "ranges", "subtitle_language", "source_height", "exact_source_height",
                 "subtitle_source", "use_dlp_subs", "whisper_model", "whisper_device",
                 "font_style", "ratio", "watermark", "render_height", "bgm_mode", "bgm_track", "bgm_volume_percent", "bgm_mood",
                 "bgm_normalize", "hook", "face_tracking", "dynamic_split", "speaker_focus", "voiceover",
                 "track_deadzone", "subtitle_mode", "words_per_sub", "silence_trim", "hook_v2", "hook_v2_items",
                 "broll", "reuse", "social_metadata", "use_replay_heatmap",
                 *TEXT_SETTINGS, *EFFECT_SETTINGS, *QUALITY_SETTINGS, *AI_FIELDS}
    if not isinstance(params, dict) or params.keys() - supported:
        raise ValueError("Unsupported parameter. Supported: " + ", ".join(sorted(supported)))
    validate_reuse(params)
    validate_ai(params)
    video = source_from_params(params)
    youtube = isinstance(video, str)
    if "subtitle_source" in params or "use_dlp_subs" in params:
        validate_subtitle_source(subtitle_source_option(params), youtube)
    validate_whisper(params.get("whisper_model", DEFAULT_WHISPER_MODEL),
                     params.get("whisper_device", DEFAULT_WHISPER_DEVICE))
    if "voiceover" in params:
        validate_voiceover(params["voiceover"])
    validate_text_settings(params)
    validate_effects(params)
    quality_overrides(params)
    if "social_metadata" in params and type(params["social_metadata"]) is not bool:
        raise ValueError("social_metadata must be a boolean.")
    if type(params.get("use_replay_heatmap", True)) is not bool:
        raise ValueError("use_replay_heatmap must be a boolean.")
    if "clips" in params:
        validate_clip_count(params["clips"])
        if "ranges" in params:
            raise ValueError("Use clips for automatic highlights or ranges for manual cuts, not both.")
    if "font_style" in params:
        validate_font_style(params["font_style"])
    if "subtitle_mode" in params:
        validate_subtitle_mode(params["subtitle_mode"])
    if "words_per_sub" in params:
        validate_words_per_sub(params["words_per_sub"])
    if "hook_v2_items" in params:
        validate_hook_v2_items(params["hook_v2_items"])
    validate_silence_trim(params.get("silence_trim", False))
    validate_hook_v2(params.get("hook_v2", False), params.get("hook"))
    validate_bgm_settings(params)
    if "broll" in params:
        normalize_broll(params["broll"])
    validate_face_tracking(params.get("face_tracking", False), params.get("ratio", "9:16"))
    validate_face_tracking(params.get("dynamic_split", False), params.get("ratio", "9:16"), "dynamic_split")
    if "speaker_focus" in params:
        validate_speaker_focus(params["speaker_focus"], params.get("ratio", "9:16"))
    if "track_deadzone" in params:
        validate_track_deadzone(params["track_deadzone"])
    if "hook" in params:
        normalize_hook(params["hook"])
    validate_render_size(params.get("ratio", "9:16"), params.get("render_height", DEFAULT_RENDER_HEIGHT))
    if "watermark" in params:
        normalize_watermark(params["watermark"], short_edge=params.get("render_height", DEFAULT_RENDER_HEIGHT))
    if "exact_source_height" in params and (type(params["exact_source_height"]) is not bool or not youtube):
        raise ValueError("exact_source_height requires a YouTube URL and a boolean.")
    if "source_height" in params:
        if not youtube or type(params["source_height"]) is not int or params["source_height"] not in (1080, 1440, 2160):
            raise ValueError("source_height requires a YouTube URL and a limit of 1080, 1440 or 2160.")
    return video


def rpc_reply(response, call_id):
    if response.headers.get_content_type() == "text/event-stream":
        data = []
        for raw in response:
            line = raw.decode("utf-8").rstrip("\r\n")
            if line.startswith("data:"):
                data.append(line[5:].lstrip(" "))
            elif not line and data:
                message = json.loads("\n".join(data))
                if message.get("id") == call_id:
                    return message
                data.clear()
        raise RuntimeError("The workspace stream ended before the tool answered.")
    return json.load(response)


def command_output(result):
    text = "\n".join(part["text"] for part in result.get("content", []) if part.get("type") == "text")
    try:
        command = json.loads(text)
    except ValueError:
        return text
    if isinstance(command, dict) and "stdout" in command:
        return command["stdout"] if command.get("exit_code") == 0 else ""
    return text


class Workspace:
    def __init__(self):
        self.url = os.environ["STARWISH_MCP_URL"]
        self.headers = {
            "Content-Type": "application/json", "Accept": "application/json, text/event-stream",
            "Authorization": "Bearer " + os.environ["STARWISH_MCP_TOKEN"],
        }
        self.sequence = 0

    def rpc(self, method, params, *, notification=False):
        packet = {"jsonrpc": "2.0", "method": method, "params": params}
        if not notification:
            self.sequence += 1
            packet["id"] = self.sequence
        request = Request(self.url, json.dumps(packet).encode(), self.headers, method="POST")
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError("Workspace time budget exhausted.")
        with urlopen(request, timeout=remaining) as response:
            if session := response.headers.get("Mcp-Session-Id"):
                self.headers["Mcp-Session-Id"] = session
            if notification:
                return
            reply = rpc_reply(response, self.sequence)
        if reply.get("id") != self.sequence or "result" not in reply or "error" in reply:
            raise RuntimeError(f"Workspace RPC failed during {method}.")
        return reply["result"]

    def confirmed_after_relay_error(self, receipt, deadline):
        # The original command may still be finishing. Only read its own receipt.
        while (left := int(deadline - time.monotonic())) > 0:
            result = self.rpc("tools/call", {"name": "run_command", "arguments": {
                "command": f"cat {receipt}", "timeout_seconds": min(10, left),
            }})
            state = command_output(result).strip()
            if result.get("isError") or (state != "running" and not RUNNING_STAGE.fullmatch(state)):
                return not result.get("isError") and state == "exit=0"
            remaining = deadline - time.monotonic()
            # Leave a final second to read the receipt without extending the deadline.
            if remaining <= 1:
                return False
            time.sleep(min(10, remaining - 1))
        return False

    def render_remote(self, payload, provider, batch_seconds=None):
        directory = "/tmp/osc-ai-" + secrets.token_hex(16)
        prefix = f"OSC_BATCH_SECONDS={batch_seconds} " if batch_seconds is not None else ""
        command = f"umask 077; {prefix}{WORKSPACE_PYTHON}ai_relay.py {directory}"
        deadline = getattr(self, "deadline", time.monotonic() + WORKSPACE_TIMEOUT)
        packet = {"job": payload, "provider": provider.name, "model": provider.model}
        calls = 0
        while (left := int(deadline - time.monotonic())) > 0:
            result = self.rpc("tools/call", {"name": "run_command", "arguments": {
                "command": command, "timeout_seconds": min(30, left), "stdin": json.dumps(packet, ensure_ascii=False),
            }})
            try:
                state = json.loads(command_output(result)) if not result.get("isError") else {}
            except ValueError:
                raise RuntimeError("Invalid workspace inference response.") from None
            if state.get("kind") == "done":
                return
            if state.get("kind") == "waiting":
                packet = {}
                continue
            if state.get("kind") != "infer":
                stage = state.get("stage", "")
                if RUNNING_STAGE.fullmatch(stage):
                    raise RuntimeError(f"Workspace failed while {stage}. Check the input and selected model.")
                raise RuntimeError("Remote analysis or rendering failed. Check the input and selected model.")
            calls += 1
            if calls > MAX_REMOTE_CALLS:
                if batch_seconds is not None:
                    # A dense clip can require extra silence-trim calls. Let
                    # the workspace deliver previous ranks without another API call.
                    packet = {"id": state["id"], "limit": "calls"}
                    continue
                raise RuntimeError("Exceeded the remote inference limit for one job.")
            remaining = int(deadline - time.monotonic())
            if remaining < 1:
                break
            available = remaining - DELIVERY_SECONDS if batch_seconds is not None else remaining
            answer = provider.complete(state, min(120, available)) if available > 0 else {"error": "time limit"}
            if "error" in answer:
                print(f"{provider.name} inference: {answer['error']}", file=sys.stderr)
            packet = {"id": state["id"], **answer}
        raise RuntimeError("Remote analysis exceeded the workspace deadline.")

    def render(self, video_id, ranges=None, subtitle_language=None, source_height=1080, exact_source_height=False,
               clips=None, font_style=None, ratio=None, watermark=None, render_height=None, bgm_mode=None, hook=None,
               face_tracking=None, dynamic_split=None, track_deadzone=None, subtitle_mode=None, silence_trim=None,
               hook_v2=None, broll=None, reuse=False, social_metadata=None, text_settings=None, effects=None,
               quality=None, bgm_track=None, bgm_volume_percent=None, bgm_mood=None, bgm_normalize=None,
               speaker_focus=None, voiceover=None, words_per_sub=None, hook_v2_items=None,
               subtitle_source=None, whisper_model=None, whisper_device=None, public_video=None, provider=None,
               use_replay_heatmap=True):
        # One GPU job clock covers MCP setup, source acquisition, AI, render and delivery.
        self.deadline = time.monotonic() + WORKSPACE_TIMEOUT
        init = self.rpc("initialize", {
            "protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": "opensource-clipping", "version": "0.57.3"},
        })
        self.headers["MCP-Protocol-Version"] = init["protocolVersion"]
        self.rpc("notifications/initialized", {}, notification=True)
        available = self.rpc("tools/list", {})
        if not any(tool["name"] == "run_command" for tool in available["tools"]):
            raise RuntimeError("The workspace does not offer run_command.")
        payload = {"video_id": video_id}
        if reuse:
            payload["reuse"] = True
        if social_metadata is not None:
            payload["social_metadata"] = social_metadata
        if broll is not None:
            payload["broll"] = normalize_broll(broll)
        if face_tracking is not None:
            payload["face_tracking"] = validate_face_tracking(face_tracking, ratio or "9:16")
        if dynamic_split is not None:
            payload["dynamic_split"] = validate_face_tracking(dynamic_split, ratio or "9:16", "dynamic_split")
        if speaker_focus is not None:
            payload["speaker_focus"] = validate_speaker_focus(speaker_focus, ratio or "9:16")
        if voiceover is not None:
            payload["voiceover"] = validate_voiceover(voiceover)
        if track_deadzone is not None:
            payload["track_deadzone"] = validate_track_deadzone(track_deadzone)
        if hook is not None:
            payload["hook"] = normalize_hook(hook)
        if hook_v2 is not None:
            payload["hook_v2"] = validate_hook_v2(hook_v2, hook)
        if hook_v2_items is not None:
            payload["hook_v2_items"] = validate_hook_v2_items(hook_v2_items)
        if bgm_mode is not None:
            payload["bgm_mode"] = bgm_mode
        if bgm_track is not None:
            payload["bgm_track"] = bgm_track
        if bgm_mood is not None:
            payload["bgm_mood"] = bgm_mood
        if bgm_volume_percent is not None:
            payload["bgm_volume_percent"] = bgm_volume_percent
        if bgm_normalize is not None:
            payload["bgm_normalize"] = bgm_normalize
        validate_bgm_settings(payload)
        if ratio is not None:
            payload["ratio"] = ratio
        if render_height is not None:
            payload["render_height"] = render_height
        if watermark is not None:
            payload["watermark"] = normalize_watermark(watermark, short_edge=render_height or DEFAULT_RENDER_HEIGHT)
        if font_style is not None:
            payload["font_style"] = validate_font_style(font_style)
        if subtitle_mode is not None:
            payload["subtitle_mode"] = validate_subtitle_mode(subtitle_mode)
        if words_per_sub is not None:
            payload["words_per_sub"] = validate_words_per_sub(words_per_sub)
        if text_settings:
            payload.update(text_settings)
        if effects:
            payload.update(effects)
        if quality:
            payload.update(quality)
        if silence_trim is not None:
            payload["silence_trim"] = validate_silence_trim(silence_trim)
        if clips is not None:
            payload["clips"] = clips
        if public_video is not None:
            if not any(tool["name"] == "public-source" for tool in available["tools"]):
                raise RuntimeError("The public video download tool is unavailable.")
            arguments = {"action": "download", "params": {"platform": public_video.platform, "url": public_video.url}}
            download = self.rpc("tools/call", {"name": "public-source", "arguments": arguments})
            if download.get("isError"):
                raise RuntimeError("Public video download failed. Check access or attach the source MP4.")
            payload["source_platform"] = public_video.platform
        elif video_id is not None:
            tool = next((entry for entry in available["tools"] if entry["name"] == "youtube-source"), None)
            if tool is None:
                raise RuntimeError("The private YouTube download tool is unavailable.")
            track_language = "skip" if subtitle_source == "whisper" else (subtitle_language or "auto")
            arguments = {"action": "download", "params": {
                "video_id": video_id, "language": track_language, "source_height": str(source_height),
                "height_mode": "exact" if exact_source_height else "up-to",
                "replay_mode": "auto" if ranges is None and use_replay_heatmap else "off"}}
            download = self.rpc("tools/call", {"name": tool["name"], "arguments": arguments})
            if download.get("isError"):
                raise RuntimeError("The private YouTube download failed. Check the tool's status in the job log.")
        if ranges is not None:
            payload["ranges"] = ranges
        if subtitle_language is not None:
            payload["subtitle_language"] = subtitle_language
        if subtitle_source is not None:
            payload["subtitle_source"] = subtitle_source
        if whisper_model is not None:
            payload["whisper_model"] = whisper_model
        if whisper_device is not None:
            payload["whisper_device"] = whisper_device
        batch_seconds = int(self.deadline - time.monotonic())
        if batch_seconds <= DELIVERY_SECONDS:
            raise RuntimeError("Insufficient time for rendering and delivery after source acquisition.")
        if provider is not None:
            return self.render_remote(payload, provider, batch_seconds)
        receipt = "/tmp/osc-render-" + secrets.token_hex(16)
        prefix = f"OSC_BATCH_SECONDS={batch_seconds} "
        command = (f"umask 077; printf 'running\\n' > {receipt} && OSC_RENDER_RECEIPT={receipt} {prefix}{WORKSPACE_COMMAND}; "
                   f"rc=$?; (umask 077; printf 'exit=%d\\n' \"$rc\" > {receipt}.new) && mv {receipt}.new {receipt}; "
                   'exit "$rc"')
        result = self.rpc("tools/call", {"name": "run_command", "arguments": {
            "command": command, "timeout_seconds": batch_seconds,
            "stdin": json.dumps(payload),
        }})
        text = command_output(result)
        if text.startswith("Tool error (relay.malformed)"):
            if self.confirmed_after_relay_error(receipt, self.deadline):
                return
            raise RuntimeError("Workspace relay.malformed. The workspace could not confirm render completion.")
        if result.get("isError") or "STARWISH_CPU_CLIP_COMPLETE" not in text:
            raise RuntimeError("Workspace render did not finish. Check the workspace command log and input media.")


def main(*, manual_only=False):
    request_file = Path(os.environ.get("STARWISH_REQUEST_FILE", "/job/request.json"))
    job = json.loads(request_file.read_text(encoding="utf-8"))
    params = job.get("params")
    params = {} if params is None else params
    video = requested_video(params)
    if manual_only and params.keys() & AI_FIELDS:
        raise ValueError("AI provider options require the full agent build.")
    provider = None
    if params.get("ai_provider", "qwen") != "qwen":
        from provider_api import Provider
        provider = Provider(params)
    public_video = video if isinstance(video, PublicVideo) else None
    video_id = None if public_video else video
    ranges = normalize_ranges(params["ranges"]) if "ranges" in params else None
    if manual_only and not params.get("reuse") and (ranges is None or "clips" in params):
        raise ValueError("The manual render build requires one to three explicit ranges.")
    if manual_only and params.get("silence_trim"):
        raise ValueError("silence_trim requires the full agent build with Qwen.")
    if manual_only and params.get("social_metadata"):
        raise ValueError("social_metadata requires the full agent build with Qwen.")
    if manual_only and params.get("voiceover", {}).get("mode") == "auto":
        raise ValueError("Automatic voiceover requires the full agent build with Qwen.")
    if manual_only and params.get("bgm_mood") == "auto":
        raise ValueError("Automatic bgm_mood requires the full agent build with Qwen.")
    if manual_only and (params.get("hook_v2") or "hook_v2_items" in params):
        raise ValueError("hook_v2 requires the full agent build with Qwen.")
    if manual_only and params.get("broll", {}).get("placement") == "qwen":
        raise ValueError("Qwen B-roll placement requires the full agent build.")
    language = params.get("subtitle_language")
    if "subtitle_language" in params and (not isinstance(language, str) or not re.fullmatch("[a-z]{2}", language)):
        raise ValueError("subtitle_language must be a two-letter lowercase language code.")
    Workspace().render(video_id, ranges, language, params.get("source_height", 1080),
                       params.get("exact_source_height", False), params.get("clips"), params.get("font_style"),
                       params.get("ratio"), params.get("watermark"), params.get("render_height"), params.get("bgm_mode"),
                       params.get("hook"), params.get("face_tracking"), params.get("dynamic_split"), params.get("track_deadzone"),
                       params.get("subtitle_mode"), params.get("silence_trim"), params.get("hook_v2"), params.get("broll"),
                       reuse=params.get("reuse", False), social_metadata=params.get("social_metadata"),
                       text_settings={key: params[key] for key in TEXT_SETTINGS if key in params},
                       effects={key: params[key] for key in EFFECT_SETTINGS if key in params},
                       quality=quality_overrides(params), bgm_track=params.get("bgm_track"),
                       bgm_volume_percent=params.get("bgm_volume_percent"), bgm_mood=params.get("bgm_mood"),
                       bgm_normalize=params.get("bgm_normalize"), speaker_focus=params.get("speaker_focus"),
                       voiceover=params.get("voiceover"), words_per_sub=params.get("words_per_sub"),
                       hook_v2_items=params.get("hook_v2_items"), subtitle_source=subtitle_source_option(params),
                       use_replay_heatmap=params.get("use_replay_heatmap", True),
                       whisper_model=params.get("whisper_model"), whisper_device=params.get("whisper_device"),
                       public_video=public_video, provider=provider)


if __name__ == "__main__":
    try:
        main(manual_only=sys.argv[1:] == ["--manual"])
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        sys.exit(f"Job failed: {exc}")
