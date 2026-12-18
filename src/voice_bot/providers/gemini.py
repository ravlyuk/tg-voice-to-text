import asyncio
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from voice_bot.errors import GEMINI, ApiError
from voice_bot.providers import ensure_success

logger = logging.getLogger(__name__)

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com"
FILE_ACTIVE_POLL_ATTEMPTS = 20
FILE_ACTIVE_POLL_DELAY_S = 0.5
_UPLOAD_CHUNK_BYTES = 256 * 1024


@dataclass(frozen=True, slots=True)
class GeminiFile:
    name: str
    uri: str
    state: str


async def _iter_file(path: Path) -> AsyncIterator[bytes]:
    with path.open("rb") as stream:
        while chunk := await asyncio.to_thread(stream.read, _UPLOAD_CHUNK_BYTES):
            yield chunk


def extract_text(response: dict[str, Any]) -> str:
    """Join text from candidates[0].content.parts, skipping thoughts; transcribe models use audioTranscription."""
    candidates = response.get("candidates") or []
    content = candidates[0].get("content") if candidates else None
    parts = (content or {}).get("parts") or []
    texts: list[str] = []
    for part in parts:
        if not isinstance(part, dict) or part.get("thought") is True:
            continue
        part_text = part.get("text") or _audio_transcription_text(part.get("audioTranscription"))
        if part_text and part_text.strip():
            texts.append(part_text.strip())
    return " ".join(texts).strip()


def _audio_transcription_text(transcription: Any) -> str:
    if not isinstance(transcription, dict):
        return ""
    if transcription.get("text"):
        return str(transcription["text"])
    words = transcription.get("words") or []
    return " ".join(str(word["word"]) for word in words if isinstance(word, dict) and word.get("word"))


class GeminiClient:
    def __init__(self, api_key: str, http: httpx.AsyncClient, base_url: str = GEMINI_BASE_URL) -> None:
        self._http = http
        self._base_url = base_url
        self._headers = {"x-goog-api-key": api_key}

    async def upload(self, path: Path, mime: str) -> GeminiFile:
        size = path.stat().st_size
        start = await self._http.post(
            f"{self._base_url}/upload/v1beta/files",
            headers={
                **self._headers,
                "X-Goog-Upload-Protocol": "resumable",
                "X-Goog-Upload-Command": "start",
                "X-Goog-Upload-Header-Content-Length": str(size),
                "X-Goog-Upload-Header-Content-Type": mime,
            },
            json={"file": {"display_name": "telegram-voice"}},
        )
        upload_url = ensure_success(start, GEMINI).headers.get("X-Goog-Upload-URL")
        if not upload_url:
            raise ApiError(GEMINI, start.status_code, '{"error":{"message":"No upload URL"}}')

        upload = await self._http.post(
            upload_url,
            headers={
                **self._headers,
                "Content-Length": str(size),
                "X-Goog-Upload-Offset": "0",
                "X-Goog-Upload-Command": "upload, finalize",
            },
            content=_iter_file(path),
        )
        file = ensure_success(upload, GEMINI).json()["file"]
        return GeminiFile(name=file["name"], uri=file["uri"], state=file.get("state", "ACTIVE"))

    async def wait_until_active(self, file: GeminiFile) -> None:
        state = file.state
        for _ in range(FILE_ACTIVE_POLL_ATTEMPTS):
            if state != "PROCESSING":
                break
            await asyncio.sleep(FILE_ACTIVE_POLL_DELAY_S)
            response = await self._http.get(f"{self._base_url}/v1beta/{file.name}", headers=self._headers)
            state = ensure_success(response, GEMINI).json().get("state", "ACTIVE")
        if state != "ACTIVE":
            raise ApiError(GEMINI, 500, f'{{"error":{{"message":"File state {state}"}}}}')

    async def delete_quietly(self, file_name: str) -> None:
        try:
            await self._http.delete(f"{self._base_url}/v1beta/{file_name}", headers=self._headers)
        except httpx.HTTPError as error:
            logger.warning("provider=gemini delete failed error=%s", type(error).__name__)

    async def generate(self, model: str, request: dict[str, Any]) -> str:
        response = await self._http.post(
            f"{self._base_url}/v1beta/models/{model}:generateContent",
            headers=self._headers,
            json=request,
        )
        payload = ensure_success(response, GEMINI).json()
        text = extract_text(payload)
        candidates = payload.get("candidates") or [{}]
        logger.info(
            "provider=gemini model=%s finish=%s chars=%d", model, candidates[0].get("finishReason", "none"), len(text)
        )
        return text
