"""Provider errors contain safe diagnostics, never prompts or response bodies."""


class ProviderError(ValueError):
    def __init__(self, message, *, status_code=None, retryable=False, code=None,
                 resumable=False, retry_after=None, headers=None):
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable
        self.code = code
        self.resumable = resumable
        self.retry_after = retry_after
        self.headers = dict(headers) if headers else {}


class ProviderConfigError(ProviderError):
    pass


class ProviderUnavailableError(ProviderError):
    pass


class ContextOverflowError(ProviderError):
    pass


class RequestTooLargeError(ContextOverflowError):
    """HTTP 413 / request too large: split or reduce, never retry unchanged."""

    def __init__(self, message, *, status_code=413, **kwargs):
        super().__init__(message, status_code=status_code, **kwargs)


class InvalidOutputError(ProviderError):
    pass


class QuotaExceededError(ProviderUnavailableError):
    """Temporary rate/quota limit (HTTP 429 that is not a daily cap)."""

    def __init__(self, message, *, status_code=429, retryable=True, **kwargs):
        super().__init__(message, status_code=status_code, retryable=retryable, **kwargs)


class DailyQuotaExceededError(ProviderUnavailableError):
    """Daily quota exhausted: checkpoint and stop with a resumable status."""

    def __init__(self, message, *, status_code=429, **kwargs):
        super().__init__(
            message, status_code=status_code, retryable=False, resumable=True,
            code=kwargs.pop("code", "daily_quota_exhausted"), **kwargs,
        )


class UnsupportedModelError(ProviderConfigError):
    """Classifier, embedding, audio-only or another non-generative model."""


class ModelConflictWarning(UserWarning):
    """A legacy provider setting conflicts with a unified AI setting."""
