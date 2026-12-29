"""Gemini transport with the established Developer API routing."""

from ..usage import observe_response
from .adapter import (
    Completion, ProviderAdapter, normalize_finish_reason, normalize_transport_error,
    response_headers, usage_dict,
)
from .base import ProviderError
from .capabilities import resolve_capabilities


class GeminiProvider:
    name = "gemini"
    def __init__(self, cfg, *, generate_json, timeout_ms):
        self.cfg = cfg
        self.generate_json = generate_json
        self.timeout_ms = timeout_ms

    def _client(self, timeout_ms=None):
        import google.genai as genai
        from google.genai import types

        cfg = self.cfg
        return genai.Client(
            api_key=cfg.api_key_gemini,
            vertexai=False,
            http_options=types.HttpOptions(
                api_version="v1beta",
                timeout=self.timeout_ms if timeout_ms is None else timeout_ms,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )

    def generate_clips(self, prompt: str, schema: dict) -> list[dict]:
        from google.genai import types

        cfg = self.cfg
        print(f"[3/3] Menganalisis Top {cfg.jumlah_clip} momen terbaik menggunakan Gemini...")
        client = self._client()
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=schema,
        )
        return self.generate_json(
            client=client,
            model=cfg.gemini_model,
            fallback_model=getattr(cfg, "gemini_fallback_model", None),
            contents=prompt,
            config=config,
        )

    def generate_clips_shared(self, prompt, schema, *, transcript, requested_clips,
                              min_duration=20, max_duration=179):
        """Unified adaptive path used when the runtime carries AI settings."""
        from .orchestrator import analyze_shared

        return analyze_shared(
            GeminiAdapter(self), self.cfg, prompt, schema, transcript=transcript,
            requested_clips=requested_clips, min_duration=min_duration, max_duration=max_duration,
        )


class GeminiAdapter(ProviderAdapter):
    """Transport adapter over the established Gemini Developer API client."""

    name = "gemini"

    def __init__(self, provider):
        self.provider = provider
        self._capabilities = resolve_capabilities(provider.cfg)

    def capabilities(self):
        return self._capabilities

    def complete(self, messages, *, max_tokens, temperature, top_p, schema=None):
        from google.genai import types

        request_timeout = self.request_timeout
        client = self.provider._client(
            int(float(request_timeout) * 1000) if request_timeout else None
        )
        system_parts = [
            str(message.get("content", "")) for message in messages
            if message.get("role") == "system"
        ]
        body_parts = [
            str(message.get("content", "")) for message in messages
            if message.get("role") != "system"
        ]
        contents = "\n\n".join(body_parts or system_parts)
        options = dict(
            temperature=temperature, top_p=top_p, max_output_tokens=max_tokens,
        )
        if system_parts:
            options["system_instruction"] = "\n\n".join(system_parts)
        if schema is not None:
            options.update(response_mime_type="application/json",
                           response_schema=_gemini_schema(schema))
        response = client.models.generate_content(
            model=self._capabilities.model,
            contents=contents,
            config=types.GenerateContentConfig(**options),
        )
        observe_response(response)
        candidates = getattr(response, "candidates", None) or []
        usage = getattr(response, "usage_metadata", None)
        return Completion(
            text=getattr(response, "text", None) or "",
            finish_reason=normalize_finish_reason(
                candidates[0].finish_reason if candidates else None
            ),
            usage=usage_dict(usage),
            headers=response_headers(response),
        )

    def normalize_error(self, exc):
        if isinstance(exc, ProviderError):
            return exc
        return normalize_transport_error(
            exc, provider="Gemini",
            config_hint="Periksa GOOGLE_API_KEY, model Gemini, dan schema.",
            transport_hint="Periksa koneksi dan batas waktu Gemini.",
        )


def _gemini_schema(value):
    """Convert a standard JSON Schema subset to the Gemini schema dialect."""
    if isinstance(value, list):
        return [_gemini_schema(item) for item in value]
    if not isinstance(value, dict):
        return value
    result = {}
    for key, item in value.items():
        if key in {"additionalProperties", "$schema", "$id", "$defs", "definitions"}:
            continue
        if key == "enum" and value.get("type") in {"integer", "number"}:
            # The Gemini schema dialect accepts string enums. Validate the
            # original numeric enum locally, including non-contiguous choices.
            if item:
                result.update(minimum=min(item), maximum=max(item))
        elif key == "type" and isinstance(item, str):
            result[key] = item.upper()
        elif key == "properties" and isinstance(item, dict):
            result[key] = {name: _gemini_schema(field) for name, field in item.items()}
        elif key in {"items", "anyOf", "oneOf", "allOf"}:
            result[key] = _gemini_schema(item)
        else:
            result[key] = item
    return result
