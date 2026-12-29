"""NVIDIA NIM transport for shared analysis and the legacy Python interface."""

import json
import re

from ..usage import observe_response
from .adapter import (
    Completion, ProviderAdapter, normalize_finish_reason, normalize_transport_error,
    response_headers, usage_dict,
)
from .base import InvalidOutputError, ProviderConfigError
from .capabilities import resolve_capabilities


class NvidiaAdapter(ProviderAdapter):
    name = "nvidia"

    def __init__(self, cfg):
        self.cfg = cfg
        self._capabilities = resolve_capabilities(cfg)

    def capabilities(self):
        return self._capabilities

    def complete(self, messages, *, max_tokens, temperature, top_p, schema=None):
        from openai import OpenAI

        if not self.cfg.api_key_nvidia:
            raise ProviderConfigError("NVIDIA_API_KEY tidak ditemukan.")
        extra = {"chat_template_kwargs": {"thinking": False}}
        if schema is not None:
            extra["nvext"] = {"guided_json": schema}
        options = {"timeout": self.request_timeout} if self.request_timeout else {}
        with OpenAI(base_url="https://integrate.api.nvidia.com/v1",
                    api_key=self.cfg.api_key_nvidia, max_retries=0, **options) as client:
            response = client.chat.completions.create(
                model=self._capabilities.model, messages=messages, temperature=temperature,
                top_p=top_p, max_tokens=max_tokens, extra_body=extra,
            )
        observe_response(response)
        if not response.choices:
            raise InvalidOutputError("NVIDIA tidak mengembalikan pilihan.")
        choice = response.choices[0]
        return Completion(
            text=choice.message.content or "",
            finish_reason=normalize_finish_reason(choice.finish_reason),
            usage=usage_dict(getattr(response, "usage", None)),
            headers=response_headers(response),
        )

    def normalize_error(self, exc):
        return normalize_transport_error(
            exc, provider="NVIDIA", config_hint="Periksa NVIDIA_API_KEY, model NIM, dan schema.",
            transport_hint="Periksa koneksi dan batas waktu NVIDIA.",
        )


class NvidiaNimProvider:
    name = "nvidia"

    def __init__(self, cfg):
        self.cfg = cfg

    @classmethod
    def from_cfg(cls, cfg):
        return cls(cfg)

    def generate_clips(self, prompt: str, schema: dict) -> list[dict]:
        cfg = self.cfg
        from openai import OpenAI

        print(f"[3/3] Menganalisis Top {cfg.jumlah_clip} momen menggunakan NVIDIA ({cfg.nvidia_model})...")

        if not cfg.api_key_nvidia:
            raise ValueError("NVIDIA_API_KEY tidak ditemukan di environment.")

        client = OpenAI(
            base_url="https://integrate.api.nvidia.com/v1",
            api_key=cfg.api_key_nvidia
        )


        # Define the strict schema for Guided JSON (NVIDIA NIM specific)
        clips_schema = schema

        completion = client.chat.completions.create(
            model=cfg.nvidia_model,
            messages=[
                {"role": "system", "content": "You are a professional video editor and strategist. Return JSON only. Follow the provided JSON schema exactly."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.5,
            top_p=1,
            max_tokens=16384,
            extra_body={
                "chat_template_kwargs": {"thinking": False},
                "nvext": {
                    "guided_json": clips_schema
                }
            }
        )

        content = completion.choices[0].message.content

        if "```" in content:
            content = re.sub(r"```(json)?", "", content).strip()
            content = content.split("```")[0].strip()

        hasil = json.loads(content)

        # Guided JSON should return an array directly if schema says type: array
        # but we keep the unwrapper just in case of non-conforming fallbacks
        if isinstance(hasil, dict):
            for key in ["clips", "data", "highlights"]:
                if key in hasil and isinstance(hasil[key], list):
                    hasil = hasil[key]
                    break

        if not isinstance(hasil, list):
            if isinstance(hasil, dict):
                return [hasil]
            raise ValueError(f"Provider NVIDIA mengembalikan format non-list/dict: {type(hasil)}")

        return hasil
