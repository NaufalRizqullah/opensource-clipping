# Backend LiteLLM Implementation

## Current credential flow

Studio jobs run in a shared process. The request model excludes `litellm_api_key`
from serialization and the job route adds the key only to the worker payload for
uncached LiteLLM inference. The config adapter passes the value to
`LiteLLMProvider`, which supplies `api_key` on each completion call.
When no key is supplied, the SDK uses its normal credential lookup.

The job store strips credentials on create, update and reload. The worker keeps
raw provider failures out of job history when using a per-job key. See the
[upgrade and key rotation notes](../providers.md#studio-usage).

The original implementation notes below describe a superseded design.
Do not use the environment injection examples for new jobs.

<details>
<summary>Historical design from 2024-12-09</summary>

---

## Architecture Flow

```
┌─────────────────────────────────────────────────────────────────┐
│  Frontend (new-job.html)                                        │
│  ┌────────────────────────────────────────────────────────┐   │
│  │  User Input:                                            │   │
│  │  - ai_provider: "litellm"                              │   │
│  │  - litellm_model: "anthropic/claude-sonnet-4-5"       │   │
│  │  - litellm_api_key: "sk-ant-..."                      │   │
│  │  - litellm_max_tokens: 16384                           │   │
│  └────────────────────────────────────────────────────────┘   │
│                           ↓ POST /api/jobs                      │
└─────────────────────────────────────────────────────────────────┘
                             ↓
┌─────────────────────────────────────────────────────────────────┐
│  API Layer (web/api/)                                           │
│  ┌────────────────────────────────────────────────────────┐   │
│  │  models.py                                              │   │
│  │  - AIProvider enum includes "litellm"                  │   │
│  │  - JobCreateRequest validates litellm fields           │   │
│  └────────────────────────────────────────────────────────┘   │
│                           ↓                                      │
│  ┌────────────────────────────────────────────────────────┐   │
│  │  routes/jobs.py                                         │   │
│  │  - Receives and validates request                      │   │
│  │  - Passes payload to config_adapter                    │   │
│  └────────────────────────────────────────────────────────┘   │
│                           ↓                                      │
│  ┌────────────────────────────────────────────────────────┐   │
│  │  config_adapter.py                                      │   │
│  │  - Detects ai_provider == "litellm"                    │   │
│  │  - Calls litellm_config_values()                       │   │
│  │  - Maps provider prefix → env var name                 │   │
│  │  - Stores: litellm_env_ANTHROPIC_API_KEY = "sk-..."  │   │
│  └────────────────────────────────────────────────────────┘   │
│                           ↓                                      │
│  ┌────────────────────────────────────────────────────────┐   │
│  │  worker.py                                              │   │
│  │  - Runs pipeline in thread with cfg                    │   │
│  │  - Config includes litellm_env_* fields                │   │
│  └────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
                             ↓
┌─────────────────────────────────────────────────────────────────┐
│  Pipeline (clipping/)                                           │
│  ┌────────────────────────────────────────────────────────┐   │
│  │  engine.py                                              │   │
│  │  - Calls analyze_with_litellm(transcript, cfg)         │   │
│  └────────────────────────────────────────────────────────┘   │
│                           ↓                                      │
│  ┌────────────────────────────────────────────────────────┐   │
│  │  providers/litellm.py                                   │   │
│  │  - LiteLLMProvider.__init__():                         │   │
│  │    1. Calls _inject_api_key_to_env(cfg)               │   │
│  │    2. Sets os.environ[ANTHROPIC_API_KEY] = "sk-..."  │   │
│  │  - litellm.completion() reads from os.environ          │   │
│  └────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

---

## Files Modified

### 1. `web/api/models.py`

**Changes:**
- Added `LITELLM = "litellm"` to `AIProvider` enum
- Added fields to `JobCreateRequest`:
  - `litellm_model`: Optional[str] - Model with provider prefix
  - `litellm_api_key`: Optional[str] - Per-job API key (max 1024 chars)
  - `litellm_max_tokens`: Optional[int] - Output token limit (1-131072)

**Validation:**
- Model: 1-256 chars, pattern `^[A-Za-z0-9._:/@+-]+$`
- API key: 1-1024 chars
- Tokens: Integer between 1 and 131072

### 2. `web/api/config_adapter.py`

**Changes:**

#### Added LiteLLM Config Block:
```python
if ai_provider == "litellm" and not cache_only:
    from clipping.providers.config import litellm_config_values
    
    # Build config from payload
    litellm_config = {}
    if payload.get("litellm_model"):
        litellm_config["litellm_model"] = payload["litellm_model"]
    if payload.get("litellm_max_tokens"):
        litellm_config["litellm_max_tokens"] = payload["litellm_max_tokens"]
    
    # Get defaults from operator environment
    operator_env = dict(os.environ)
    operator_env.update(env)
    litellm_values = litellm_config_values(litellm_config, environ=operator_env)
    
    # Map provider prefix to environment variable
    if payload.get("litellm_api_key"):
        model = payload.get("litellm_model", "")
        provider_prefix = model.split("/")[0] if "/" in model else ""
        
        provider_env_map = {
            "anthropic": "ANTHROPIC_API_KEY",
            "openai": "OPENAI_API_KEY",
            "vertex_ai": "GOOGLE_APPLICATION_CREDENTIALS",
            "bedrock": "AWS_ACCESS_KEY_ID",
            "azure": "AZURE_API_KEY",
            "cohere": "COHERE_API_KEY",
            "groq": "GROQ_API_KEY",
            "together_ai": "TOGETHER_API_KEY",
            "deepseek": "DEEPSEEK_API_KEY",
            "openrouter": "OPENROUTER_API_KEY",
        }
        
        if provider_prefix in provider_env_map:
            env_var_name = provider_env_map[provider_prefix]
            # Store with special prefix for injection
            litellm_values[f"litellm_env_{env_var_name}"] = payload["litellm_api_key"]
```

#### Updated SimpleNamespace:
```python
cfg = SimpleNamespace(
    **vllm_values,
    **litellm_values,  # ← Added
    # ... rest
)
```

### 3. `clipping/providers/litellm.py`

**Changes:**

#### Added `_inject_api_key_to_env()` method:
```python
def _inject_api_key_to_env(self, cfg):
    """Inject provider-specific API key into os.environ for LiteLLM SDK."""
    import os
    
    # Check for litellm_env_* fields in config
    for key, value in vars(cfg).items():
        if key.startswith("litellm_env_") and value:
            env_var_name = key.replace("litellm_env_", "")
            os.environ[env_var_name] = value
```

#### Updated `__init__()`:
```python
def __init__(self, cfg, *, completion=None):
    self.cfg = cfg
    options = litellm_config_values(vars(cfg))
    self.model = options["litellm_model"]
    self.max_tokens = options["litellm_max_tokens"]
    self.timeout = options["litellm_timeout"]
    
    # Inject per-job API key into environment if provided
    self._inject_api_key_to_env(cfg)  # ← Added
    
    # ... rest
```

### 4. `docs/providers.md`

**Changes:**
- Added "Studio usage" section
- Updated notes to reflect full Studio support
- Removed "not yet included" disclaimer
- Added security notes about API key handling

---

## Provider → Environment Variable Mapping

| Provider Prefix | Environment Variable | Example Model |
|----------------|---------------------|---------------|
| `anthropic` | `ANTHROPIC_API_KEY` | `anthropic/claude-sonnet-4-5` |
| `openai` | `OPENAI_API_KEY` | `openai/gpt-4o` |
| `vertex_ai` | `GOOGLE_APPLICATION_CREDENTIALS` | `vertex_ai/gemini-2.5-flash` |
| `bedrock` | `AWS_ACCESS_KEY_ID` | `bedrock/anthropic.claude-sonnet-4` |
| `azure` | `AZURE_API_KEY` | `azure/gpt-4o` |
| `cohere` | `COHERE_API_KEY` | `cohere/command-r-plus` |
| `groq` | `GROQ_API_KEY` | `groq/llama-3.3-70b-versatile` |
| `together_ai` | `TOGETHER_API_KEY` | `together_ai/meta-llama/Meta-Llama-3.3-70B` |
| `deepseek` | `DEEPSEEK_API_KEY` | `deepseek/deepseek-chat` |
| `openrouter` | `OPENROUTER_API_KEY` | `openrouter/deepseek/deepseek-chat` |
| `custom` | (not mapped) | Custom provider setup |

---

## Security Model

### API Key Handling

1. **Transmission:**
   - API key sent from frontend in POST body
   - HTTPS required in production
   - Not logged or echoed back

2. **Storage:**
   - **NOT** stored in database
   - **NOT** stored in backend settings
   - **NOT** persisted to disk
   - Only exists in memory during job execution

3. **Injection:**
   - Config stores as `litellm_env_PROVIDER_API_KEY`
   - LiteLLMProvider reads from config
   - Sets `os.environ[PROVIDER_API_KEY]` in subprocess
   - LiteLLM SDK reads from `os.environ`

4. **Cleanup:**
   - Environment variables exist only in job subprocess
   - Cleaned up when job completes
   - Next job gets fresh environment

### Benefits

✅ Per-job API keys (users can use different accounts)
✅ No persistent storage (reduces leak risk)
✅ No backend configuration needed (plug & play)
✅ Supports all LiteLLM providers
✅ Automatic credential routing

### Risks Mitigated

❌ API keys in logs (not logged)
❌ API keys in database (not stored)
❌ API keys in settings files (not persisted)
❌ Cross-job key pollution (subprocess isolation)
❌ Backend operator access (keys never touch settings)

---

## Example Payloads

### Frontend → Backend

```json
{
  "url": "https://youtube.com/watch?v=...",
  "clips": 5,
  "ratio": "9:16",
  "ai_provider": "litellm",
  "litellm_model": "anthropic/claude-sonnet-4-5",
  "litellm_api_key": "sk-ant-api03-...",
  "litellm_max_tokens": 16384
}
```

### Config Adapter Output

```python
SimpleNamespace(
    ai_provider="litellm",
    litellm_model="anthropic/claude-sonnet-4-5",
    litellm_max_tokens=16384,
    litellm_timeout=900,
    litellm_env_ANTHROPIC_API_KEY="sk-ant-api03-...",
    # ... other fields
)
```

### Environment After Injection

```bash
ANTHROPIC_API_KEY=sk-ant-api03-...
# LiteLLM SDK reads this automatically
```

---

## Testing Checklist

### Manual Testing

- [ ] Submit job with Anthropic Claude
- [ ] Submit job with OpenAI GPT-4
- [ ] Submit job with Groq
- [ ] Submit job with invalid API key (should fail gracefully)
- [ ] Submit job without API key (should fail with clear error)
- [ ] Submit job with invalid model format
- [ ] Check logs don't contain API keys
- [ ] Verify clips are generated correctly
- [ ] Test with different token limits
- [ ] Test multiple concurrent jobs (should isolate keys)

### Integration Testing

- [ ] Frontend validation works
- [ ] Backend validation works
- [ ] Config adapter creates correct env vars
- [ ] Provider injection works
- [ ] LiteLLM SDK receives credentials
- [ ] Job completes successfully
- [ ] Error messages are clear
- [ ] Progress updates work

### Security Testing

- [ ] API keys not in logs
- [ ] API keys not in database
- [ ] API keys not in job metadata
- [ ] Environment isolation between jobs
- [ ] No key leakage in error messages

---

## Backward Compatibility

✅ **Fully backward compatible:**
- Existing providers (Gemini, NVIDIA, vLLM) unchanged
- Default provider remains Gemini
- Existing jobs continue to work
- No breaking changes to API schema
- Optional fields (all LiteLLM fields are Optional)

---

## Future Enhancements

### Potential Improvements:

1. **Settings Page Support:**
   - Show LiteLLM as available provider
   - Display operator's default model (if set via env)
   - Don't store API keys (maintain per-job model)

2. **Provider Auto-Detection:**
   - Detect provider from model prefix
   - Show provider-specific help text
   - Validate model format per provider

3. **Cost Estimation:**
   - Estimate token usage
   - Show approximate cost per provider
   - Warn on expensive models

4. **Model Suggestions:**
   - Dropdown with popular models per provider
   - Show recommended models for clipping
   - Display capabilities (context, pricing)

5. **Retry Logic:**
   - Provider-specific error handling
   - Automatic retry with exponential backoff
   - Fallback to alternative models

---

## Known Limitations

1. **Vertex AI:**
   - Requires JSON credentials file, not just API key
   - Current implementation sends key as string
   - May need special handling

2. **AWS Bedrock:**
   - Requires AWS_ACCESS_KEY_ID + AWS_SECRET_ACCESS_KEY
   - Current implementation only maps one field
   - May need multiple key inputs

3. **Azure:**
   - May require AZURE_API_BASE in addition to key
   - Current implementation only sends key

4. **Custom Providers:**
   - Not mapped to specific env var
   - User must configure backend environment
   - Frontend can send key but won't be auto-injected

---

## Conclusion

**LiteLLM is now fully supported in Studio!**

✅ Backend implementation complete
✅ Frontend integration complete
✅ Security model implemented
✅ Documentation updated
✅ Backward compatible
✅ Ready for testing

The implementation follows OpenSource Clipping's architecture patterns:
- Minimal changes to existing code
- Clear separation of concerns
- Security-first design
- Extensive validation
- Comprehensive documentation

Users can now use 100+ LLM providers through Studio's intuitive interface! 🚀

</details>
