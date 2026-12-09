"""LiteLLM SDK transport: one provider for 100+ hosted models, chosen by model prefix.

``LITELLM_MODEL`` carries the provider prefix (``anthropic/...``, ``vertex_ai/...``,
``bedrock/...``, ``azure/...``, ``openai/...``) and LiteLLM reads that provider's own
credentials. Output uses the same strict ``{"clips": [...]}`` contract, parsing
and temporal validation as the vLLM provider.
"""

from copy import deepcopy

from .base import ContextOverflowError, InvalidOutputError, ProviderConfigError
from .config import litellm_config_values
from .parsing import clean_text, parse_clips
from .validation import transcript_end, validate_clips
from .vllm import _local_prompt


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
        
        # Inject per-job API key into environment if provided
        self._inject_api_key_to_env(cfg)
        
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

    def _inject_api_key_to_env(self, cfg):
        """Inject provider-specific API key into os.environ for LiteLLM SDK."""
        import os
        
        # Check for litellm_env_* fields in config
        for key, value in vars(cfg).items():
            if key.startswith("litellm_env_") and value:
                env_var_name = key.replace("litellm_env_", "")
                os.environ[env_var_name] = value

    @classmethod
    def from_cfg(cls, cfg):
        return cls(cfg)

    def _complete(self, messages, *, max_tokens, temperature, top_p, **extra):
        response = self._completion_fn(
            model=self.model, messages=messages, max_tokens=max_tokens,
            temperature=temperature, top_p=top_p, timeout=self.timeout,
            # LiteLLM retries rate limits, timeouts and 5xx itself, and drops
            # OpenAI-only fields a routed provider would reject.
            num_retries=2, drop_params=True, **extra,
        )
        if not response.choices:
            raise InvalidOutputError("LiteLLM returned no choices.")
        choice = response.choices[0]
        if choice.finish_reason == "length":
            # Repeating the same bounded request cannot fix truncation.
            raise ContextOverflowError("LiteLLM output was cut off at the token limit. Raise LITELLM_MAX_TOKENS or request fewer clips.")
        return choice.message.content

    def generate_clips(self, prompt, schema, *, transcript, requested_clips, min_duration=20, max_duration=179):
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
        for attempt in range(MAX_ATTEMPTS):
            content = self._complete(
                messages, max_tokens=self.max_tokens, temperature=0.5, top_p=1, response_format=response_format,
            )
            try:
                return validate_clips(
                    parse_clips(content, wrapped), source_end=end, requested_clips=requested_clips,
                    min_duration=min_duration, max_duration=max_duration,
                )
            except InvalidOutputError as exc:
                if attempt == MAX_ATTEMPTS - 1:
                    raise
                # Trusted diagnostic only; never echo model text into the repair prompt.
                messages = base + [{"role": "user", "content": (
                    "Write the full answer again. Fix this problem: " + str(exc)
                    + " Follow the schema and the source timestamps; add no explanation."
                )}]

    def generate_text(self, prompt, *, temperature=0.7, top_p=0.9, max_tokens=None):
        content = self._complete(
            [{"role": "user", "content": prompt}],
            max_tokens=self.max_tokens if max_tokens is None else max_tokens,
            temperature=temperature, top_p=top_p,
        )
        return clean_text(content)
