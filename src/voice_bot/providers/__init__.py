import httpx

from voice_bot.errors import ApiError

HTTP_TIMEOUT = httpx.Timeout(120.0, connect=15.0)


def _parse_retry_after(header: str | None) -> float | None:
    if not header:
        return None
    try:
        return float(header.strip())
    except ValueError:
        return None


def ensure_success(response: httpx.Response, provider: str) -> httpx.Response:
    if response.is_success:
        return response
    raise ApiError(
        provider=provider,
        status=response.status_code,
        body=response.text,
        retry_after_s=_parse_retry_after(response.headers.get("retry-after")),
    )
