"""Public job settings and non-secret provenance shared by both VMs."""

import os
import re


LOCAL_MODEL = "Qwen/Qwen3-4B-GGUF"
REMOTE = ("gemini", "nvidia", "vllm", "litellm")
TOKEN_FIELDS = {"litellm": "litellm_max_tokens", "vllm": "local_max_tokens"}
AI_FIELDS = {"ai_provider", *(name + "_model" for name in REMOTE), *TOKEN_FIELDS.values()}


def validate_ai(params):
    name = params.get("ai_provider", "qwen")
    if name not in ("qwen", *REMOTE):
        raise ValueError("ai_provider must be qwen, gemini, nvidia, vllm or litellm.")
    model_field = name + "_model"
    limit = TOKEN_FIELDS.get(name)
    if (params.keys() & AI_FIELDS) - {"ai_provider", model_field, limit}:
        raise ValueError("Only supply model and token options for the selected ai_provider.")
    if model_field in params:
        model = params[model_field]
        if not isinstance(model, str) or not re.fullmatch(r"[a-zA-Z0-9._:/@+-]{1,256}", model):
            raise ValueError(f"Invalid {model_field}.")
        if name == "litellm" and not re.fullmatch(r"[^/]+/.+", model):
            raise ValueError("litellm_model needs a provider prefix and model.")
    if limit in params and (type(params[limit]) is not int or not 1 <= params[limit] <= 131072):
        raise ValueError(f"{limit} must be an integer from 1 to 131072.")
    return name


def provider_name():
    return os.environ["OSC_AI_PROVIDER"] if os.environ.get("OSC_AI_RELAY") else "qwen"


def model_name():
    return os.environ["OSC_AI_MODEL"] if os.environ.get("OSC_AI_RELAY") else LOCAL_MODEL


def provenance():
    if provider_name() == "qwen":
        return {"model": LOCAL_MODEL, "provider": "llama.cpp", "quantization": "Q4_K_M"}
    return {"model": model_name(), "provider": provider_name()}
