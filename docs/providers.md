# AI providers

The application supports `gemini` (default), `nvidia`, `vllm`, and `litellm`. vLLM is a separate, self-hosted model server; installing the application installs its HTTP client, not the model server. Ollama is deferred.

## Universal AI pipeline

vLLM, Gemini, NVIDIA NIM and LiteLLM share one transcript pipeline for normalization, token-aware
window planning, shortlist and global ranking, metadata generation, schema and
timestamp validation, quota scheduling, bounded recovery, and resumable
checkpoints. Provider adapters keep only transport and model-specific details, so
a small context window or a strict TPM quota no longer requires a provider-specific
workaround.

### Unified settings

| CLI | Environment | Default | Meaning |
|---|---|---|---|
| `--ai-provider` | `AI_PROVIDER` | `gemini` | `gemini`, `nvidia`, `vllm` or `litellm` |
| `--ai-model` | `AI_MODEL` | provider model | Unified model ID. An explicit unified flag wins over a legacy model flag. |
| `--ai-chunk-mode` | `AI_CHUNK_MODE` | `auto` | `off`, `auto` (chunk only when the whole request does not fit) or `always` |
| `--ai-strategy` | `AI_STRATEGY` | `auto` | `full`, `shortlist` or `auto` (full for one request, shortlist when chunked) |
| `--ai-context-window` | `AI_CONTEXT_WINDOW` | unknown | Verified model context window in tokens |
| `--ai-request-budget` | `AI_REQUEST_BUDGET` | unset | Operational cap for one complete request |
| `--ai-max-output-tokens` | `AI_MAX_OUTPUT_TOKENS` | provider value / `2048` | Output reservation for analysis |
| `--ai-shortlist-max-tokens` | `AI_SHORTLIST_MAX_TOKENS` | `512` | Output budget for shortlist selection |
| `--ai-chunk-overlap` | `AI_CHUNK_OVERLAP` | `300` | Approximate overlap tokens between windows |
| `--ai-tpm`, `--ai-rpm` | `AI_TPM`, `AI_RPM` | unknown | Per-minute token/request quotas |
| `--ai-tpd`, `--ai-rpd` | `AI_TPD`, `AI_RPD` | unknown | Per-day token/request quotas |
| `--ai-concurrency` | `AI_CONCURRENCY` | `1` | Reserved for future parallelism. Requests run sequentially. |
| `--ai-request-timeout` | `AI_REQUEST_TIMEOUT` | provider timeout | Per-request timeout |
| `--ai-job-timeout` | `AI_JOB_TIMEOUT` | unset | Overall deadline for the AI job |
| `--ai-resume` | `AI_RESUME` | `false` | Resume a compatible checkpoint |
| `--ai-profile` | `AI_PROFILE` | unset | Named profile from `clipping/providers/profiles/` |
| `--ai-shortlist-candidates` | `AI_SHORTLIST_CANDIDATES` | `3` | Maximum candidates selected per window |
| `--ai-safety-margin` | `AI_SAFETY_MARGIN` | `64` | Minimum token margin. The planner also reserves at least 2% |
| `--ai-request-byte-limit` | `AI_REQUEST_BYTE_LIMIT` | unknown | Byte ceiling for the serialized messages and schema |

### Choosing a mode

All layouts use the same analysis settings. Transcript windows retain absolute video timestamps. YouTube replay hints are restricted to each window. Without replay data, analysis uses the transcript alone.

```bash
# Let the planner decide when to split.
python main.py --url "VIDEO_URL" --ai-provider gemini --clips 3

# Force windows and rank several candidates per window before generating metadata.
python main.py --url "VIDEO_URL" --ai-provider nvidia --ai-chunk-mode always --ai-strategy shortlist --clips 3

# Apply the example Groq budget to a gaming video. Check your actual account limits.
python main.py --url "VIDEO_URL" --ai-profile groq-gpt-oss-120b --layout gaming-split --ratio 9:16 --auto-facecam-height --clips 3

# Keep the transcript whole. Fail if the full request exceeds a known limit.
python main.py --url "VIDEO_URL" --ai-provider vllm --ai-chunk-mode off --ai-strategy full
```

`--vllm-chunk-transcript` maps to `--ai-chunk-mode always` for all four providers. An explicit `--ai-chunk-mode` takes priority. `--vllm-shortlist` retains its one-clip vLLM restriction. Use `--ai-strategy shortlist` for any provider and clip count. A short transcript may only support one valid window.

Precedence is explicit CLI > environment > selected profile > defaults. Quotas
accept a positive number or `unlimited`; an unknown limit stays unknown and is
never replaced by an invented number. `--vllm-chunk-transcript`, `--vllm-shortlist`,
`--local-max-tokens`, `--litellm-model`, `--vllm-model`, `--gemini-model` and
`--nvidia-model` keep working and translate into the unified settings. A conflict
with an explicit `--ai-*` flag is reported instead of silently reinterpreting the
operator's choice.

Requests are sequential by default. `--ai-concurrency` is validated and recorded,
but the current orchestrator still issues provider calls one at a time so quota
accounting and checkpoints stay consistent across windows and videos.

Example for an 8000 TPM free tier:

```bash
python main.py --url "VIDEO_URL" --clips 3 \
  --ai-provider litellm --ai-model groq/openai/gpt-oss-120b \
  --ai-request-budget 6000 --ai-tpm 8000 \
  --ai-max-output-tokens 2048 --ai-shortlist-max-tokens 512 \
  --ai-chunk-overlap 300 --ai-job-timeout 7200 --ai-resume
```

See [AI provider migration](AI_PROVIDER_MIGRATION.md) for the legacy-to-unified
mapping and [example profiles](../clipping/providers/profiles).

### Budgeting, recovery and checkpoints

Each stage measures the complete serialized request: system prompt, instructions,
transcript, schema, message formatting, reasoning reservation, output reservation
and a safety margin. The planning bound is the smallest *known* value among the
context window, the operational request budget and the applicable single-request
quota. TPM is never treated as the context window.

Recovery follows the underlying status code, not the SDK exception class:

| Failure | Action |
|---|---|
| 400 context overflow | Split the window and replan (bounded) |
| 413 / request too large | Split or reduce; the identical payload is never retried |
| 429 temporary quota | Bounded exponential backoff with jitter and `Retry-After` |
| Daily quota exhausted | Save a checkpoint and stop with a resumable status |
| 400 invalid output cap, 401/403, invalid model | Fail fast with a configuration error |
| 5xx / network / timeout | Bounded retry within the job deadline |
| Invalid JSON, schema or truncation | Bounded repair or replan |

Groq can wrap a 413 as a `RateLimitError`; the wrapped status and error code are
inspected first. SDK retries are disabled where the shared orchestrator retries
(`num_retries=0` for LiteLLM), so retry loops never stack.

`ai_checkpoint.json` is written atomically beside the legacy
`gemini_response.json` cache. Its cache key includes the transcript hash,
provider/model, prompt and schema version, strategy, generation settings and
window boundaries; incompatible checkpoints are ignored. `ai_run_meta.json`
records the provider, model, resolved limits, token estimates and usage, window
coverage, retries, waits, errors and the final clip count. It never contains API
keys, hidden reasoning or transcript text. `--load-gemini-json` keeps its legacy
cache-only behavior. There is no automatic provider switching or paid fallback.


For the experimental single-GPU Kaggle setup, start with [Gemma 4 Q4 on Kaggle](KAGGLE_VLLM.md) and its [notebook](../notebooks/kaggle-vllm-gemma4.ipynb), or enable `START_LOCAL_VLLM=True` in the [regular Studio notebook](../notebooks/kaggle-studio-server.ipynb). Both notebooks prepare Python 3.12 separately when the kernel is Python 3.13. The supplied T4 log confirms the dedicated notebook completed one short-transcript evaluation after the attention workaround, with one returned clip and no metadata warnings. The new combined Studio flow, full video pipeline and regression suite still need validation in Kaggle. Offline tests cannot verify a live Kaggle deployment.

## Configuration

| Environment variable | Default | Purpose |
|---|---|---|
| `VLLM_BASE_URL` | `http://127.0.0.1:8001` | Server root; an optional trailing `/v1` is accepted |
| `VLLM_MODEL` | `google/gemma-4-E2B-it-qat-w4a16-ct` | Exact served model ID or alias from `/v1/models` |
| `VLLM_API_KEY` | empty | Optional server authentication; unrelated to OpenAI cloud keys |
| `VLLM_MAX_TOKENS` | `4096` | Maximum generated tokens per analysis request |
| `VLLM_CONTEXT_LIMIT` | unset | Optional conservative context ceiling, in tokens |
| `VLLM_TIMEOUT` | `900` | Overall analysis/retry time budget in seconds |

CLI overrides: `--vllm-model`, `--local-base-url`, `--local-max-tokens`, `--local-context-limit`, and `--local-timeout`. The context flag does **not** increase the server's `--max-model-len`.

Once a compatible server is running, use the application environment:

```bash
python main.py --url "VIDEO_URL" --ai-provider vllm --clips 1 \
  --whisper-device cpu --whisper-compute-type int8
```

This starts with one clip and keeps Whisper off the GPU occupied by vLLM. CPU transcription can be slow. A separate inference GPU/server allows other Whisper settings. Neither system RAM nor two separate GPUs should be treated as one pooled VRAM allocation.

Studio offers vLLM, a model/alias field and an output-token budget in New Job. Settings displays the operator's model/token defaults and whether authentication is configured. Endpoint, key, context ceiling and timeout are supplied by the **backend operator's environment**, not by job payloads or public Settings. Restart the backend after changing its environment. Cached jobs can reuse results without a running model server. The existing `/api/ready` remains a renderer/dependency probe and does not contact LLM providers.

Compose forwards the same variables to the backend and defaults its endpoint to `http://host.docker.internal:8001` using a host-gateway mapping. The server must listen on an interface reachable from the container; a loopback-only Kaggle helper is for same-host notebook processes. Set an explicit private endpoint for remote serving. Compose does not install/start a vLLM server.

## LiteLLM SDK (Optional)

LiteLLM provides a unified interface for cloud-based
and self-hosted AI models.

### Installation

```bash
pip install -r requirements/litellm.txt
```

### Configuration

| Environment variable | Default | Purpose |
| --- | --- | --- |
| `AI_PROVIDER` | `gemini` | Set to `litellm` to enable LiteLLM |
| `LITELLM_MODEL` | unset | Model name with provider prefix (required) |
| `LITELLM_MAX_TOKENS` | `16384` | Maximum output tokens per request |
| `LITELLM_TIMEOUT` | `900` | Request timeout in seconds |

### Model examples

| Provider | LITELLM_MODEL | Credentials |
| --- | --- | --- |
| OpenAI | `openai/gpt-4o` | `OPENAI_API_KEY` |
| Anthropic | `anthropic/claude-sonnet-4-5` | `ANTHROPIC_API_KEY` |
| Vertex AI | `vertex_ai/gemini-2.5-flash` | Google Cloud credentials |
| OpenRouter | `openrouter/deepseek/deepseek-chat` | `OPENROUTER_API_KEY` |
| Ollama (Experimental) | `ollama_chat/qwen2.5:7b` | Local Ollama server |

### CLI usage

```bash
python main.py --url "VIDEO_URL" \
  --ai-provider litellm \
  --litellm-model "openai/gpt-4o" \
  --clips 5
```

### Studio usage

To use LiteLLM for a Studio job, follow these steps.
1. Select **"LiteLLM"** from the AI Provider dropdown
2. Choose your provider (Anthropic, OpenAI, Vertex AI, etc.)
3. Enter the model name (e.g., `claude-sonnet-4-5`)
4. Provide the API key for this job
5. Optionally adjust the output token limit

**How Studio handles keys**

Studio sends the key to the backend for the current job. The worker passes it to
LiteLLM as the `api_key` argument and leaves the process environment unchanged.
Job history, responses and diagnostic logs omit the key. Enter a fresh key to
run inference again. Reusing cached analysis requires no provider call.

**Upgrading an existing Studio installation**

Restart the backend to remove legacy LiteLLM key fields from the active job
snapshot (normally `outputs/jobs.json`). The store also redacts matching keys
in saved job errors, progress messages and job logs. Check for persistence
errors on startup. Earlier responses and backup files are outside this cleanup.
Rotate keys that may have been exposed and secure any copies of older snapshots.

### Notes

- LiteLLM is an optional dependency.
- Gemini remains the default AI provider.
- Without a per-job key, LiteLLM uses the operator's configured credentials.
  Some providers require additional configuration beyond an API key.
- LiteLLM does not automatically fall back to Gemini.
- Model responses must satisfy the clipping JSON schema
  and timestamp validation.
- Cloud providers may charge for API usage.
- Local models require sufficient hardware resources.
- Keep API keys private and do not commit credentials.

See the [LiteLLM documentation](https://docs.litellm.ai/)
for additional provider and model configurations.


## Quick Start and Lib notebooks

[Quick Start](../notebooks/Quick_Start.ipynb) and [Lib](../notebooks/Lib_OpenSource_Clipping.ipynb) expose the same provider settings before dependency installation. The default is `AI_PROVIDER = "gemini"` and `START_LOCAL_VLLM = False`.

For an existing vLLM server, choose `AI_PROVIDER = "vllm"`, leave local startup disabled, and set `VLLM_BASE_URL`, `VLLM_MODEL`, `VLLM_CONTEXT_LIMIT`, `VLLM_MAX_TOKENS`, and `VLLM_TIMEOUT`. The endpoint must be reachable from the notebook and expose both `/v1` and `/tokenize`; loopback points to that notebook's runtime. Add `VLLM_API_KEY` to the environment or Colab/Kaggle Secrets only if required by the server. Google API keys are not required for this mode. Whisper settings remain user-controlled.

For a server in the same notebook, also set `START_LOCAL_VLLM = True` before installing dependencies. This skips installation into the kernel. After credentials are configured, run **Prepare** to check the GPU, select temporary storage, bootstrap Python 3.12, and install the application with CPU Torch and vLLM into separate environments using the existing helpers. Run **Start/Eval** to start the configured model and evaluate one short transcript. Clipping stays blocked until both steps succeed. The preset has the same experimental Linux/GPU restrictions as the [Kaggle vLLM guide](KAGGLE_VLLM.md); actual execution in these two notebooks still needs Kaggle/Colab validation.

The pipeline forwards the selected provider and cookie file as separate process arguments. Quick Start, Lib and the gaming notebook expose `AI_CHUNK_MODE`, `AI_STRATEGY`, `AI_REQUEST_BUDGET` and `AI_RESUME`. Studio offers the same three chunking modes under **AI & Whisper**. Local hosting forces Whisper to CPU/int8 so it does not compete with the server for GPU memory. The application runs through its isolated interpreter, while Gemini and external-server mode use the notebook's Python environment. Existing application Python/dependency requirements still apply to those modes.

Environment credentials take priority over Secrets, missing optional keys are tolerated, and only Gemini requires `GOOGLE_API_KEY`. Local vLLM generates an internal key in memory when none is available, retaining it across cell reruns without printing it or writing it to `.env`. The existing Gemini `.env` workflow is preserved.

For another video with the same server, rerun only the cookie/pipeline cells. Set `STOP_LOCAL_VLLM = True` in the Stop cell after finishing; external servers are not stopped. Stop before reinstalling or changing model/key settings. The short evaluation is saved to `outputs/vllm-eval-short.json`; managed server logs remain under `logs/`. These notebook paths are covered by offline tests with fake Secrets, installers, processes, and inference; those tests do not start a real server.

## Request and failure behavior

- Gemini uses the Developer API `v1beta` route. NVIDIA uses NIM guided JSON and requires `NVIDIA_API_KEY`. The shared pipeline retries within the selected provider and model. The legacy Python interfaces retain their original fallback behavior when used without unified settings.
- vLLM never falls back to a cloud provider. Local CLI voiceover script generation follows vLLM; cloud voiceover remains Gemini. Studio does not expose voiceover. `edge-tts`, Pexels and downloads still use the network.
- The client checks `/v1/models`, then calls `/tokenize` with the same chat messages and thinking setting as generation. Prompt tokens **plus output budget** must fit the smallest available server/client context limit. It fails clearly if no reliable limit is available; it does not silently truncate the transcript.
- Generation uses `response_format: json_schema` with a `{"clips": [...]}` object. Complete thinking/fence wrappers can be removed before strict schema validation. The public analysis result remains a list.
- Timestamp validation covers clip, hook, montage, keep-segment and B-roll bounds. Clips must be 20–179 seconds, within the transcript, and non-overlapping. Invalid timestamps are rejected rather than silently changed. Fewer valid clips are allowed with an explicit count message; empty output fails.
- Each request allows up to three attempts for temporary failures and invalid output. Context overflow, HTTP 413 and truncation trigger bounded replanning when chunking is enabled. Authentication and configuration failures stop the run.
- Clients do not follow redirects or inherit HTTP proxy environment settings. Use a directly reachable private endpoint or an operator-managed reverse proxy that exposes both `/v1` and `/tokenize`. Basic URL checks reject embedded credentials, query strings, literal metadata/link-local targets and unsupported schemes; these checks are not a DNS allowlist. Only trusted operators choose endpoints.

The raw result cache remains `outputs/<job>/gemini_response.json` for compatibility. `ai_run_meta.json` records local model, attempts, token usage, duration and cache reuse without transcript text. A content hash ties successful provenance to the saved cache; a failed rerun cannot claim an older result. Historical cloud runs have unknown actual model/provider where no instrumentation exists; the file does not guess the outcome of internal fallbacks. Bypass AI requires an existing cache and fails if it is missing.

## When a transcript exceeds the context limit

The planner reserves room for the instructions, chat template, response schema, output, any reasoning allowance and a safety margin. A vLLM server can lower the configured ceiling through `/v1/models` or `/tokenize`. If the full prompt exceeds the budget, `auto` measures a compact selection request separately. Every window must fit, and all windows must complete before the run succeeds.

`shortlist` offers caption-aligned intervals with absolute timestamps. The model picks interval numbers and scores. The pipeline ranks the candidates across windows, skips overlapping picks, and generates editing and publishing metadata for the selected excerpts. If one candidate fails validation, the next eligible candidate can still be used. `full` instead requests complete metadata for each window.

The CLI shares quota reservations across videos in one batch for the same provider and model. Other processes and independent jobs have separate counters. Check `ai_run_meta.json` for the actual strategy, request sizes, waits, coverage and clip count. `--ai-resume` verifies checkpoint compatibility using the transcript, model, instructions, replay context, schema, settings and window identifiers.

When requesting one clip from a chunked transcript, a duration error can trigger a retry on the same window. The client finds a caption start near the proposed moment and offers up to 12 caption endings within the configured duration limits. The model sees the surrounding captions and regenerates the clip metadata for its chosen ending. The client verifies that choice and every nested timestamp before counting the window as complete. If the captions offer no valid ending or the focused prompt exceeds the context budget, the original window repair remains available within the same attempt limit. Rejected durations and their proposed timestamps appear in `ai_run_meta.json` under `failures`.

For a CLI retry, start in a fresh working directory and pass the original URL with `--reuse-source-video /path/to/video_asli.mp4 --use-dlp-subs` to read the existing media and adjacent JSON3 captions. Studio's **Reuse Job** applies to its own job IDs. The CLI flag is enabled in notebook cell 6b and is opt-in for other CLI runs.

## Kaggle validation

Use the app environment, not the vLLM server environment, for tests:

```bash
python -m pip install -r requirements/requirements-test.txt
python -m pytest tests/test_provider_cloud_contracts.py tests/test_provider_metadata.py \
  tests/test_gemini_routing.py tests/test_worker.py tests/test_studio_logging.py \
  tests/test_vllm_provider.py tests/test_vllm_chunking.py tests/test_reuse_source_video.py \
  tests/test_vllm_validation.py tests/test_vllm_cli.py \
  tests/test_vllm_web.py tests/test_kaggle_vllm.py tests/test_local_eval.py
python scripts/eval_local_llm.py --transcript tests/fixtures/eval_transcript_short.txt \
  --clips 1 --output /kaggle/working/vllm-eval-short.json
RUN_LOCAL_LLM_TESTS=1 python -m pytest -m local_llm tests/test_vllm_live.py
```

The regular tests use fake modules or mock HTTP transports. The live test skips unless explicitly opted in; after opt-in, an unreachable server fails the test. The evaluation writes generated clips, timing/schema success, metadata-warning count and usage to a JSON report. The long-transcript tests simulate a prompt above 50,000 tokens and a 16,384-token server. For actual model timing and highlight quality, run cell 6b on the full video in Kaggle and review the selected clip and `uji-satu-klip.json`.

The Kaggle helper pins the official QAT W4A16 compressed-tensors checkpoint and its revision, plus vLLM 0.32.0. Q4 weights do not make the KV cache or all runtime allocations 4-bit. Source compatibility and quantized weight size do not prove the full model/pipeline fits 16 GB. See the official [Gemma 4 recipe](https://docs.vllm.ai/projects/recipes/en/latest/Google/Gemma4.html), [structured-output API](https://docs.vllm.ai/en/stable/features/structured_outputs/), and [CPU installation guide](https://docs.vllm.ai/en/stable/getting_started/installation/cpu/). CPU servers require a matching build and separately verified model/quantization settings; the Kaggle GPU helper deliberately rejects CPU-only hosts and unsupported GPUs.
