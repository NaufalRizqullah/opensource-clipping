"""Harness-only inference. The operator chooses destinations and allowed models at build time."""

from contextlib import redirect_stderr, redirect_stdout
from http.client import HTTPSConnection
import json
import os
from pathlib import Path
import re
import sys

from ai_settings import REMOTE, TOKEN_FIELDS, validate_ai


ROUTES = Path(__file__).with_name("provider_routes.json")
SITES = {
    "gemini": ("generativelanguage.googleapis.com", "/v1beta/openai", "GEMINI_API_KEY"),
    "nvidia": ("integrate.api.nvidia.com", "/v1", "NVIDIA_API_KEY"),
    "openai": ("api.openai.com", "/v1", "OPENAI_API_KEY"),
    "anthropic": ("api.anthropic.com", "", "ANTHROPIC_API_KEY"),
    "groq": ("api.groq.com", "/openai/v1", "GROQ_API_KEY"),
    "openrouter": ("openrouter.ai", "/api/v1", "OPENROUTER_API_KEY"),
    "deepseek": ("api.deepseek.com", "", "DEEPSEEK_API_KEY"),
}
SDK_PREFIXES = ("openai", "anthropic", "groq", "openrouter", "deepseek")


def destination(provider, model, vllm_base_url):
    if provider == "vllm":
        match = re.fullmatch(r"https://((?:[a-zA-Z0-9-]+\.)+[a-zA-Z]{2,})(?:/v1)?/?", vllm_base_url or "")
        if not match:
            raise ValueError("Supply a public HTTPS vLLM hostname with optional /v1.")
        return match[1].lower(), "/v1", "VLLM_API_KEY"
    if provider == "litellm":
        prefix = model.split("/", 1)[0]
        if prefix not in SDK_PREFIXES:
            raise ValueError("Supported LiteLLM prefixes are " + ", ".join(SDK_PREFIXES))
        return SITES[prefix]
    return SITES[provider]


def credentials(models, vllm_base_url):
    """Build Starwish declarations only. Never read keys while assembling a package."""
    if not models or models.keys() - set(REMOTE) or ("vllm" in models) != bool(vllm_base_url):
        raise ValueError("Enable at least one remote model. A vLLM model and endpoint must be set together.")
    declarations = {}
    for name, entries in models.items():
        if not isinstance(entries, list) or not entries:
            raise ValueError("Each provider requires an explicit model list.")
        for model in entries:
            validate_ai({"ai_provider": name, name + "_model": model})
            host, _, key = destination(name, model, vllm_base_url)
            header = "x-api-key: {value}" if key == "ANTHROPIC_API_KEY" else "Authorization: Bearer {value}"
            declarations[key] = {"hosts": [host], "header": header}
    return declarations


class Provider:
    def __init__(self, params):
        self.name = validate_ai(params)
        routes = json.loads(ROUTES.read_text(encoding="utf-8")) if ROUTES.is_file() else {}
        allowed = routes.get("models", {}).get(self.name)
        if not allowed:
            raise ValueError(f"{self.name} is not enabled in this build. Configure starwish/build_providers.py first.")
        self.model = params.get(self.name + "_model", allowed[0])
        if self.model not in allowed:
            raise ValueError("The selected model is not enabled for this agent.")
        self.host, self.base, self.key = destination(self.name, self.model, routes.get("vllm_base_url"))
        if not os.environ.get(self.key):
            raise ValueError(f"Missing Starwish harness credential {self.key}.")
        self.limit = params.get(TOKEN_FIELDS.get(self.name), 4096)

    def _chat(self, body, timeout):
        # No redirects. Send the stand-in exclusively to its configured hostname.
        connection = HTTPSConnection(self.host, timeout=timeout)
        try:
            connection.request("POST", self.base + "/chat/completions", json.dumps(body).encode(), {
                "Content-Type": "application/json", "Authorization": "Bearer " + os.environ[self.key],
            })
            response = connection.getresponse()
            if response.status != 200:
                return {"error": f"HTTP {response.status}"}
            choice = json.loads(response.read(1024 * 1024))["choices"][0]
            return self._answer(choice["finish_reason"], choice["message"]["content"])
        finally:
            connection.close()

    def _sdk(self, body, timeout):
        # Only LiteLLM-enabled builds have this dependency. Never log SDK diagnostics
        # containing request bodies or pass per-job environment overrides.
        os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
        deps = str(Path(__file__).with_name(".aideps"))
        if deps not in sys.path:
            sys.path.insert(0, deps)
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            import litellm
            result = litellm.completion(
                **body, api_key=os.environ[self.key], timeout=timeout,
                api_base=f"https://{self.host}{self.base}", num_retries=0, drop_params=True,
            )
        choice = result.choices[0]
        return self._answer(choice.finish_reason, choice.message.content)

    @staticmethod
    def _answer(reason, content):
        if reason != "stop" or not isinstance(content, str) or not 0 < len(content.encode()) <= 65536:
            return {"error": "incomplete response"}
        return {"content": content}

    def complete(self, request, timeout):
        # Only these fields cross the trust boundary. Never unpack workspace data
        # as SDK options (in particular model, tools, headers, URLs or credentials).
        messages, schema, budget = request["messages"], request["schema"], request["budget"]
        if (not isinstance(messages, list) or len(messages) != 2
                or not isinstance(schema, dict) or type(budget) is not int or not 1 <= budget <= 1024
                or any(not isinstance(m, dict) or m.keys() != {"role", "content"} or m["role"] != role
                       or not isinstance(m["content"], str) for m, role in zip(messages, ("system", "user")))):
            raise ValueError("Invalid inference request.")
        # Some SDK routes drop unsupported response_format. Give those models
        # the same contract in text and always validate locally in the worker.
        system = messages[0]["content"] + "\nReturn only JSON matching " + json.dumps(schema, separators=(",", ":"))
        body = {"model": self.model, "messages": [{"role": "system", "content": system}, messages[1]],
                "temperature": 0, "max_tokens": min(self.limit, max(1024, 2 * budget))}
        if self.name == "nvidia":
            body.update(nvext={"guided_json": schema}, chat_template_kwargs={"thinking": False})
        elif self.name == "vllm":
            body.update(structured_outputs={"json": schema}, chat_template_kwargs={"enable_thinking": False})
        else:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "clips", "schema": schema}}
        try:
            return self._sdk(body, timeout) if self.name == "litellm" else self._chat(body, timeout)
        except Exception:
            return {"error": "provider request failed"}
