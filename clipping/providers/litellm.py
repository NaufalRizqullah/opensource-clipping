"""LiteLLM SDK transport: one provider for 100+ hosted models, chosen by model prefix.

``LITELLM_MODEL`` carries the provider prefix (``anthropic/...``, ``vertex_ai/...``,
``bedrock/...``, ``azure/...``, ``openai/...``) and LiteLLM reads that provider's own
credentials. Output uses the same strict ``{"clips": [...]}`` contract, parsing
and temporal validation as the vLLM provider.
"""

from copy import deepcopy

from ..usage import RequestSeries, observe_response
from .adapter import (
    Completion, ProviderAdapter, _local_prompt, normalize_finish_reason, normalize_transport_error,
    response_headers, usage_dict,
)
from .base import (
    ContextOverflowError, InvalidOutputError, ProviderConfigError, ProviderError,
)
from .capabilities import resolve_capabilities
from .config import litellm_config_values
from .parsing import clean_text, parse_clips
from .validation import transcript_end, validate_clips


MAX_ATTEMPTS = 3
SYSTEM_MESSAGE = (
    'Return only a JSON object {"clips": [...]} matching the supplied schema. '
    'All timestamps are absolute source-video seconds. Choose non-overlapping clips. '
    'Return fewer clips only if the source cannot support the requested count.'
)


class LiteLLMProvider:
    name = "litellm"

    def __init__(self, cfg, *, completion=None):
        self.cfg = cfg
        options = litellm_config_values(vars(cfg))
        self.model = options["litellm_model"]
        self.max_tokens = options["litellm_max_tokens"]
        self.timeout = options["litellm_timeout"]
        if completion is None:
            try:
                import litellm
            except ImportError:
                raise ProviderConfigError(
                    "The litellm package is not installed. "
                    "Run: pip install -r requirements/litellm.txt"
                ) from None
            completion = litellm.completion
        self._completion_fn = completion

    @classmethod
    def from_cfg(cls, cfg):
        return cls(cfg)

    def _call(self, messages, *, max_tokens, temperature, top_p, timeout=None, **extra):
        # Leave the SDK's normal operator credential lookup intact for CLI jobs.
        if api_key := getattr(self.cfg, "litellm_api_key", None):
            extra["api_key"] = api_key
        response = self._completion_fn(
            model=self.model, messages=messages, max_tokens=max_tokens,
            temperature=temperature, top_p=top_p,
            timeout=self.timeout if timeout is None else timeout,
            # Retries belong to the shared orchestrator; the SDK must not stack
            # its own retry loop on top. ``drop_params`` keeps OpenAI-only fields
            # from breaking a routed provider.
            num_retries=0, drop_params=True, **extra,
        )
        observe_response(response)
        return response

    def _complete(self, messages, *, max_tokens, temperature, top_p, **extra):
        response = self._call(
            messages, max_tokens=max_tokens, temperature=temperature, top_p=top_p, **extra,
        )
        if not response.choices:
            raise InvalidOutputError("LiteLLM returned no choices.")
        choice = response.choices[0]
        if choice.finish_reason == "length":
            # Repeating the same bounded request cannot fix truncation.
            raise ContextOverflowError("LiteLLM output was cut off at the token limit. Raise LITELLM_MAX_TOKENS or request fewer clips.")
        return choice.message.content

    def _generate_shared(self, prompt, schema, *, transcript, requested_clips,
                         min_duration, max_duration):
        from .orchestrator import analyze_shared

        return analyze_shared(
            LiteLLMAdapter(self), self.cfg, prompt, schema, transcript=transcript,
            requested_clips=requested_clips, min_duration=min_duration, max_duration=max_duration,
        )

    def generate_clips(self, prompt, schema, *, transcript, requested_clips, min_duration=20, max_duration=179):
        if getattr(self.cfg, "ai_settings", None) is not None:
            return self._generate_shared(
                prompt, schema, transcript=transcript, requested_clips=requested_clips,
                min_duration=min_duration, max_duration=max_duration,
            )
        if not isinstance(requested_clips, int) or isinstance(requested_clips, bool) or requested_clips < 1:
            raise ProviderConfigError("The number of clips must be a positive integer.")
        end = transcript_end(transcript)
        if end < min_duration:
            raise ProviderConfigError("The transcript is shorter than the minimum clip duration.")
        array = deepcopy(schema)
        array.update(minItems=1, maxItems=requested_clips)
        wrapped = {"type": "object", "properties": {"clips": array}, "required": ["clips"], "additionalProperties": False}
        response_format = {"type": "json_schema", "json_schema": {"name": "clips", "strict": True, "schema": wrapped}}

        print(f"[3/3] Finding the top {requested_clips} moments with LiteLLM ({self.model})...")
        base = [
            {"role": "system", "content": SYSTEM_MESSAGE},
            {"role": "user", "content": _local_prompt(prompt)},
        ]
        messages = base
        calls = RequestSeries("single_inference", self.name, self.model)
        for attempt in range(MAX_ATTEMPTS):
            validating = False
            try:
                with calls.attempt():
                    content = self._complete(
                        messages, max_tokens=self.max_tokens, temperature=0.5, top_p=1, response_format=response_format,
                    )
                    validating = True
                    return validate_clips(
                        parse_clips(content, wrapped), source_end=end, requested_clips=requested_clips,
                        min_duration=min_duration, max_duration=max_duration,
                    )
            except InvalidOutputError as exc:
                if not validating or attempt == MAX_ATTEMPTS - 1:
                    raise
                # Trusted diagnostic only; never echo model text into the repair prompt.
                messages = base + [{"role": "user", "content": (
                    "Write the full answer again. Fix this problem: " + str(exc)
                    + " Follow the schema and the source timestamps; add no explanation."
                )}]

    def generate_text(self, prompt, *, temperature=0.7, top_p=0.9, max_tokens=None):
        with RequestSeries("voiceover_inference", self.name, self.model).attempt():
            content = self._complete(
                [{"role": "user", "content": prompt}],
                max_tokens=self.max_tokens if max_tokens is None else max_tokens,
                temperature=temperature, top_p=top_p,
            )
            return clean_text(content)


class LiteLLMAdapter(ProviderAdapter):
    """Transport adapter over the existing LiteLLM provider contracts."""

    name = "litellm"

    def __init__(self, provider):
        self.provider = provider
        self._capabilities = resolve_capabilities(provider.cfg)

    def capabilities(self):
        return self._capabilities

    def complete(self, messages, *, max_tokens, temperature, top_p, schema=None):
        extra = {}
        if schema is not None:
            extra["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "clips", "strict": True, "schema": schema},
            }
        response = self.provider._call(
            messages, max_tokens=max_tokens, temperature=temperature, top_p=top_p,
            timeout=self.request_timeout, **extra,
        )
        if not response.choices:
            raise InvalidOutputError("LiteLLM returned no choices.")
        choice = response.choices[0]
        return Completion(
            text=getattr(choice.message, "content", "") or "",
            reasoning=getattr(choice.message, "reasoning_content", None),
            finish_reason=normalize_finish_reason(choice.finish_reason),
            usage=usage_dict(getattr(response, "usage", None)),
            headers=response_headers(response),
        )

    def normalize_error(self, exc):
        if isinstance(exc, ProviderError):
            return exc
        return normalize_transport_error(
            exc, provider="LiteLLM",
            config_hint="Periksa LITELLM_MODEL, prefix provider, dan kredensial SDK.",
            transport_hint="Periksa koneksi dan batas waktu LiteLLM.",
        )
