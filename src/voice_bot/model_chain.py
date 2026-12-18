import logging
import time
from collections.abc import Awaitable, Callable, Sequence

from voice_bot.errors import AllModelsExhaustedError, ApiError

logger = logging.getLogger(__name__)

DEFAULT_QUOTA_BACKOFF_S = 60 * 60


class ModelCooldowns:
    """Remembers, for the lifetime of the process, until when a model is over its quota."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._until: dict[str, float] = {}

    def is_cooling_down(self, model: str) -> bool:
        return self._clock() < self._until.get(model, 0.0)

    def mark_exhausted(self, model: str, backoff_s: float) -> None:
        self._until[model] = self._clock() + backoff_s

    def has_available(self, models: Sequence[str]) -> bool:
        return any(not self.is_cooling_down(model) for model in models)


async def run_with_fallback[T](
    models: Sequence[str],
    cooldowns: ModelCooldowns,
    request: Callable[[str], Awaitable[T]],
) -> T:
    """Try models in order; skip ones over quota or overloaded, stop on any other error."""
    last_error: ApiError | None = None
    for model in models:
        if cooldowns.is_cooling_down(model):
            continue
        try:
            return await request(model)
        except ApiError as error:
            if not error.is_retryable_on_next_model:
                raise
            if error.is_quota:
                backoff_s = error.quota_backoff_s(DEFAULT_QUOTA_BACKOFF_S)
                cooldowns.mark_exhausted(model, backoff_s)
                logger.warning("provider=%s model=%s over quota for %.0fs", error.provider, model, backoff_s)
            else:
                logger.warning("provider=%s model=%s overloaded status=%s", error.provider, model, error.status)
            last_error = error
    if last_error is not None:
        raise last_error
    raise AllModelsExhaustedError
