"""Typed provider errors. `retryable` decides whether ResilientProvider may try again.
Messages never contain prompts, response bodies or credentials."""


class LLMError(Exception):
    retryable = False


class ProviderUnavailable(LLMError):          # connection refused, DNS, 5xx, circuit open
    retryable = True


class ProviderTimeout(LLMError):
    retryable = True


class ProviderRateLimited(LLMError):
    retryable = True

    def __init__(self, msg: str = "rate limited", retry_after: float | None = None) -> None:
        super().__init__(msg)
        self.retry_after = retry_after


class ProviderAuthError(LLMError):            # 401 / 403: retrying cannot help
    pass


class ProviderBadRequest(LLMError):           # 400 / 404 / 422
    pass


class ProviderBadResponse(LLMError):          # 200 but unusable (bad envelope, blocked, truncated JSON)
    pass


class ProviderNotConfigured(LLMError):
    pass
