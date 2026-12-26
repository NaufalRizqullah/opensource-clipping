# Universal AI provider migration

This project now has one shared transcript pipeline for vLLM, Gemini, NVIDIA NIM and
LiteLLM. Existing commands keep working because legacy flags and environment variables
are translated into the unified settings, and a conflict with an explicit
`--ai-*` flag is reported as a warning.

## Precedence

1. Explicit CLI flag (for example `--ai-request-budget 6000`)
2. Environment variable (`AI_REQUEST_BUDGET=6000`)
3. Selected profile (`--ai-profile groq-gpt-oss-120b`)
4. Built-in defaults

Legacy CLI flags count as explicit CLI input for the setting they translate to.
Legacy provider environment variables (`VLLM_MAX_TOKENS`, `LITELLM_MAX_TOKENS`)
count as environment input.

## Legacy mapping

| Legacy | Unified |
|---|---|
| `--ai-provider` / `AI_PROVIDER` | `--ai-provider` / `AI_PROVIDER` (unchanged) |
| `--vllm-model`, `--litellm-model`, `--gemini-model`, `--nvidia-model` | `--ai-model` (the explicit unified flag wins when both are set) |
| `--vllm-chunk-transcript` | `--ai-chunk-mode always` on every provider |
| `--vllm-shortlist` | `--ai-strategy shortlist` (the legacy flag requires vLLM and one clip, the unified setting supports multiple clips) |
| `--local-max-tokens` / `VLLM_MAX_TOKENS` | `--ai-max-output-tokens` fallback |
| `LITELLM_MAX_TOKENS` | `--ai-max-output-tokens` fallback |
| `--local-context-limit` / `VLLM_CONTEXT_LIMIT` | Context ceiling for vLLM planning |
| `--local-timeout` / `VLLM_TIMEOUT` | vLLM request deadline |
| `LITELLM_TIMEOUT` | LiteLLM request deadline |

`--load-gemini-json`, voiceover flags, `--clips`, `--ratio`, subtitle/render flags
and every non-AI option are unchanged.

## Behavior changes worth knowing

- Native NVIDIA NIM analysis requires `NVIDIA_API_KEY`. A missing key or failed
  request stops the job without forwarding the transcript to Gemini.
- LiteLLM requests now use `num_retries=0`. The shared orchestrator performs the
  bounded retries, so the SDK and the application no longer stack retry loops.
- When unified settings are present, vLLM, Gemini, NVIDIA NIM and LiteLLM use the shared
  adaptive pipeline. Direct provider construction without unified settings keeps
  the legacy code path and its exact request shapes.
- `--ai-chunk-mode auto` is the default: a request that fits is sent once, and an
  oversized transcript is split into token-aware overlapping windows. Use
  `--ai-chunk-mode off` to restore strict single-request behavior.
- `--ai-strategy auto` uses a full analysis for a single request and the
  shortlist-then-metadata flow when the transcript needs multiple windows.
- A 413 or context-overflow response is never retried with the identical
  payload; the window is split or the request budget is reduced.
- A daily quota stops the job with a resumable checkpoint. Rerun with
  `--ai-resume` (or `AI_RESUME=true`) after the quota resets.
- Unknown limits stay unknown. The application does not guess a context window,
  TPM, RPM, TPD or RPD for your account.
- In the shared pipeline, Gemini's in-facade retry loop and fallback-model switch
  are replaced by the orchestrator's bounded recovery. The legacy path (no
  unified settings) keeps the exact old retry/fallback behavior.
- Requests are sequential. `AI_CONCURRENCY` is validated and recorded, but the
  current orchestrator does not parallelize provider calls.
- A CLI batch shares quota counters for the same provider and model. Independent processes do not
  share counters, so a multi-process deployment can still exceed an account
  quota; the provider's own 429 handling then applies.
- Offline verification only: no live provider credentials were used.

## Example profiles

`clipping/providers/profiles/` contains starter profiles:

- `groq-gpt-oss-120b.json` - conservative 6000-token request budget for an
  8000 TPM free tier. Confirm RPM/RPD/TPD for your own account.
- `vllm-local.json` - local vLLM does not inherit cloud quotas.
- `gemini-default.json` - Gemini account limits must be verified before adding.

A profile is operator configuration, not a credential store. Keep API keys in
the environment or notebook secrets.
