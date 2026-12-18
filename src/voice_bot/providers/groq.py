import logging
from dataclasses import dataclass

import httpx

from voice_bot.errors import GROQ
from voice_bot.media import groq_file_name
from voice_bot.providers import ensure_success

logger = logging.getLogger(__name__)

GROQ_BASE_URL = "https://api.groq.com/openai/v1"


@dataclass(frozen=True, slots=True)
class GroqTranscript:
    text: str
    language: str

    @property
    def is_english(self) -> bool:
        return self.language.lower() in ("en", "english")


class GroqClient:
    def __init__(self, api_key: str, http: httpx.AsyncClient, base_url: str = GROQ_BASE_URL) -> None:
        self._http = http
        self._base_url = base_url
        self._headers = {"Authorization": f"Bearer {api_key}"}

    async def transcribe(
        self,
        model: str,
        audio: bytes,
        mime: str,
        language: str | None = None,
        prompt: str | None = None,
    ) -> GroqTranscript:
        fields = {"model": model, "response_format": "verbose_json", "temperature": "0"}
        if language:
            fields["language"] = language
        if prompt:
            fields["prompt"] = prompt
        response = await self._http.post(
            f"{self._base_url}/audio/transcriptions",
            headers=self._headers,
            data=fields,
            files={"file": (groq_file_name(mime), audio, mime)},
        )
        payload = ensure_success(response, GROQ).json()
        text = str(payload.get("text") or "").strip()
        detected_language = str(payload.get("language") or language or "")
        logger.info("provider=groq model=%s language=%s chars=%d", model, detected_language, len(text))
        return GroqTranscript(text=text, language=detected_language)

    async def chat(self, model: str, prompt: str) -> str:
        response = await self._http.post(
            f"{self._base_url}/chat/completions",
            headers=self._headers,
            json={
                "model": model,
                "reasoning_effort": "low",
                "messages": [{"role": "user", "content": prompt}],
            },
        )
        choices = ensure_success(response, GROQ).json().get("choices") or []
        message = choices[0].get("message") if choices else None
        text = str((message or {}).get("content") or "").strip()
        logger.info("provider=groq model=%s chat chars=%d", model, len(text))
        return text
