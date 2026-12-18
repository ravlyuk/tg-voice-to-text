import json
from dataclasses import dataclass

from voice_bot import texts

GROQ = "Groq"
GEMINI = "Gemini"


@dataclass
class ApiError(Exception):
    """Non-2xx response from a recognition provider."""

    provider: str
    status: int
    body: str
    retry_after_s: float | None = None

    def __str__(self) -> str:
        return f"{self.provider} HTTP {self.status}"

    @property
    def error_payload(self) -> dict:
        try:
            payload = json.loads(self.body)
        except (ValueError, TypeError):
            return {}
        error = payload.get("error") if isinstance(payload, dict) else None
        return error if isinstance(error, dict) else {}

    @property
    def message(self) -> str:
        message = self.error_payload.get("message")
        return message if isinstance(message, str) and message else f"HTTP {self.status}"

    @property
    def is_quota(self) -> bool:
        return self.status == 429 or "RESOURCE_EXHAUSTED" in (self.body or "")

    @property
    def is_overloaded(self) -> bool:
        return self.status == 503 or self.error_payload.get("status") == "UNAVAILABLE"

    @property
    def is_invalid_key(self) -> bool:
        message = self.message
        return self.status in (401, 403) or "API key not valid" in message or "Invalid API Key" in message

    @property
    def is_retryable_on_next_model(self) -> bool:
        return self.is_quota or self.status == 503

    def quota_backoff_s(self, default_s: float) -> float:
        if self.retry_after_s and self.retry_after_s > 0:
            return self.retry_after_s
        details = self.error_payload.get("details")
        for detail in details if isinstance(details, list) else []:
            delay = detail.get("retryDelay") if isinstance(detail, dict) else None
            if isinstance(delay, str) and delay.endswith("s"):
                try:
                    return float(delay[:-1])
                except ValueError:
                    continue
        return default_s


class AllModelsExhaustedError(Exception):
    """Every model of a chain is cooling down after a quota error."""


class UserFacingError(Exception):
    """Failure whose message is safe and meant to be shown to the user as is."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


def describe_api_error(error: ApiError) -> str:
    if error.is_invalid_key:
        return texts.INVALID_KEY.format(provider=error.provider)
    if error.is_quota:
        return texts.QUOTA_EXHAUSTED
    if error.is_overloaded:
        return texts.SERVICE_BUSY
    return texts.GENERIC_ERROR.format(provider=error.provider, message=error.message[:300])
