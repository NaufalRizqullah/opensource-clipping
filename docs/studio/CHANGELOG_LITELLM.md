# Changelog: LiteLLM Integration & Sponsor Promo

## Changes Made

### 1. Added Sponsor Promotional Text (new-job.html)
- Added promotional text below "AI & Whisper" heading
- Text: "💰 Butuh AI token murah? kesini aja →"
- Links to: https://mozhenzhen.com/go/opensource-clipping
- Supports both EN and ID languages via i18n

### 2. Added LiteLLM Provider Option (new-job.html)
Added complete LiteLLM support with the following features:

#### Provider Selection
- Added "LiteLLM" option to AI Provider dropdown
- Shows/hides LiteLLM-specific fields dynamically

#### LiteLLM Configuration Fields
- **Provider Dropdown**: Choose from 10 providers:
  - Anthropic (Claude)
  - OpenAI (GPT-4, etc)
  - Google Vertex AI
  - AWS Bedrock
  - Azure OpenAI
  - Cohere
  - Groq
  - Together AI
  - DeepSeek
  - Custom Provider

- **Model Name Input**: 
  - Enter model name without prefix
  - Prefix added automatically based on provider selection
  - Max 256 characters
  - Examples: `claude-sonnet-4-5`, `gpt-4o`, `gemini-2.5-flash`

- **API Key Input**:
  - Password field with show/hide toggle
  - Required for each job
  - Not saved to backend (security)
  - Label changes based on provider (e.g., "Anthropic API Key", "OpenAI API Key")

- **Token Limit Input**:
  - Optional output token limit
  - Default: 16384
  - Range: 1-131072

#### JavaScript Functions Added
- `updateLiteLLMProviderFields()`: Updates model placeholder and API key label based on provider
- `togglePasswordVisibility()`: Show/hide password in API key field
- Enhanced `updateProviderFields()`: Shows/hides LiteLLM fields
- Enhanced `handleSubmit()`: Validates and sends LiteLLM configuration

#### Provider Configuration Object
```javascript
LITELLM_PROVIDERS = {
  anthropic: { prefix: 'anthropic/', placeholder: 'claude-sonnet-4-5', ... },
  openai: { prefix: 'openai/', placeholder: 'gpt-4o', ... },
  // ... more providers
}
```

#### Validation
- Model name: Required, 1-256 chars, alphanumeric + `._:/@+-`
- API Key: Required for LiteLLM jobs
- Token limit: Optional, integer 1-131072

#### Payload Structure
When submitting with LiteLLM:
```javascript
{
  ai_provider: "litellm",
  litellm_model: "anthropic/claude-sonnet-4-5",  // with prefix
  litellm_api_key: "sk-ant-...",
  litellm_max_tokens: 16384  // optional
}
```

### 3. Updated i18n Translations (i18n.js)
Added English and Indonesian translations:
- `new.aiSponsor`: Sponsor promo text
- `new.aiSponsorLink`: Sponsor link text
- `new.litellmProvider`: Provider dropdown label
- `new.litellmModel`: Model name label
- `new.litellmModelPlaceholder`: Model input placeholder
- `new.litellmModelHelp`: Help text for model input
- `new.litellmModelHelpPrefix`: Help with prefix info
- `new.litellmApiKeyPlaceholder`: API key placeholder
- `new.litellmApiKeyHelp`: API key help text
- `new.litellmAdvice`: General LiteLLM advice
- `new.litellmModelRequired`: Validation error
- `new.litellmApiKeyRequired`: Validation error

### 4. Updated Settings Page (settings.html)
- Added "LiteLLM" option to Default AI Provider dropdown
- Consistent with new-job.html provider options

## User Flow

1. User selects "LiteLLM" from AI Provider dropdown
2. LiteLLM-specific fields appear
3. User selects provider (e.g., "Anthropic (Claude)")
4. Model placeholder updates to provider-specific example
5. API key label updates (e.g., "Anthropic API Key")
6. User enters model name (e.g., `claude-sonnet-4-5`)
7. User enters API key
8. Optional: Adjust token limit
9. Submit job → Backend receives full model name with prefix

## Security Notes
- API keys are NOT stored on backend
- API keys sent with each job request only
- Password field with toggle visibility
- Clear messaging that credentials are not saved

## Backend Integration
Backend already supports LiteLLM via:
- `clipping/providers/litellm.py`
- `clipping/providers/config.py` - `litellm_config_values()`
- CLI: `--ai-provider litellm`
- Env: `LITELLM_MODEL`, `LITELLM_MAX_TOKENS`

The frontend now matches backend capabilities completely.

## Files Modified
- `docs/studio/new-job.html` - Main UI changes
- `docs/studio/i18n.js` - Translations
- `docs/studio/settings.html` - Default provider option
