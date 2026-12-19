import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from voice_bot import texts
from voice_bot.config import MEGABYTE
from voice_bot.errors import AllModelsExhaustedError, ApiError, UserFacingError, describe_api_error
from voice_bot.model_chain import ModelCooldowns, run_with_fallback
from voice_bot.providers.gemini import GeminiClient
from voice_bot.providers.groq import GroqClient
from voice_bot.text_utils import format_summary

logger = logging.getLogger(__name__)

GEMINI_MAX_FILE_BYTES = 100 * MEGABYTE

GROQ_SUMMARY_MODELS = ("openai/gpt-oss-120b",)

# gemini-transcribe-1 replaced gemini-3.5-transcribe in December 2026; the old one still works and keeps its own quota.
GEMINI_TRANSCRIBE_MODELS = frozenset({"gemini-transcribe-1", "gemini-3.5-transcribe"})
# One transcript. The next model is tried only when the previous one is over quota or overloaded.
GEMINI_AUDIO_MODELS = ("gemini-transcribe-1", "gemini-3.5-transcribe", "gemini-3.5-flash", "gemini-3.8-flash")
GEMINI_VIDEO_MODELS = ("gemini-3.5-flash", "gemini-3.8-flash")
GEMINI_SUMMARY_MODELS = ("gemini-3.5-flash", "gemini-3.8-flash")
GEMINI_LANGUAGE_CODES = ("uk", "ru", "en")
SUMMARY_TIMEOUT_S = 45


@dataclass(frozen=True, slots=True)
class ProviderSummary:
    """One provider's summary of the same transcript."""

    label: str
    text: str = ""
    error: str | None = None


def render_summary(item: ProviderSummary) -> str:
    body = item.text if item.text else f"⚠️ {item.error or texts.SUMMARY_EMPTY}"
    return f"{item.label}\n\n{body}"


TRANSCRIBE_PROMPT = (
    "Transcribe the speech in this {media} verbatim in the speaker's language and its usual script. "
    "Do not translate. Return only the transcript text without any comments. "
    "Return an empty response if there is no speech."
)
SUMMARY_PROMPT = (
    "Summarize this voice-message transcript for someone who will not listen to it.\n"
    "Write in the same language as the transcript. Do not translate.\n"
    "Make it easy to scan:\n"
    "- First line: one short written sentence about what the message is about.\n"
    '- Then 2 to 6 lines. Each line starts with "• " and states one fact, decision or request.\n'
    "Drop filler, repetitions and false starts. Do not retell the message word for word "
    "and do not add anything that was not said.\n"
    "Return only the summary, with no title and no commentary.\n\n"
    "Transcript:\n"
)


def build_gemini_transcription_request(model: str, file_uri: str, mime: str, is_video: bool) -> dict[str, Any]:
    file_part = {"fileData": {"fileUri": file_uri, "mimeType": mime}}
    if model in GEMINI_TRANSCRIBE_MODELS:
        if is_video:
            raise ValueError(f"{model} accepts audio only")
        # Verbatim mode: no SMART cleanup of fillers, repeats or list formatting.
        return {
            "contents": [{"parts": [file_part]}],
            "generationConfig": {"audioTranscriptionConfig": {"languageCodes": list(GEMINI_LANGUAGE_CODES)}},
        }
    prompt = TRANSCRIBE_PROMPT.format(media="video" if is_video else "audio")
    request: dict[str, Any] = {"contents": [{"parts": [{"text": prompt}, file_part]}]}
    # gemini-3.8-flash thinks at MEDIUM by default and can sit for minutes on a short voice.
    if model == "gemini-3.8-flash":
        request["generationConfig"] = {"thinkingConfig": {"thinkingLevel": "LOW"}}
    return request


class Transcriber:
    def __init__(self, groq: GroqClient | None, gemini: GeminiClient | None, cooldowns: ModelCooldowns) -> None:
        self._groq = groq
        self._gemini = gemini
        self._cooldowns = cooldowns

    @property
    def is_available(self) -> bool:
        return self._groq is not None or self._gemini is not None

    async def transcribe(self, path: Path, mime: str, is_video: bool) -> str:
        """Return the verbatim transcript ("" when there is no speech) or raise UserFacingError."""
        if self._gemini is None:
            raise UserFacingError(texts.UNAVAILABLE)
        size = path.stat().st_size
        logger.info("transcribe bytes=%d mime=%s video=%s", size, mime, is_video)
        if size > GEMINI_MAX_FILE_BYTES:
            raise UserFacingError(texts.FILE_TOO_LARGE_100MB)
        models = GEMINI_VIDEO_MODELS if is_video else GEMINI_AUDIO_MODELS
        if not self._cooldowns.has_available(models):
            logger.info("provider=gemini all models over quota, skipping upload")
            raise UserFacingError(texts.QUOTA_EXHAUSTED)
        try:
            return await self._gemini_transcribe(self._gemini, path, mime, is_video, models)
        except ApiError as error:
            logger.warning("provider=gemini failed status=%s", error.status)
            raise UserFacingError(describe_api_error(error)) from error
        except AllModelsExhaustedError:
            raise UserFacingError(texts.QUOTA_EXHAUSTED) from None
        except httpx.HTTPError as error:
            logger.warning("provider=gemini failed error=%s", type(error).__name__)
            raise UserFacingError(_describe_failure(error)) from error

    async def _gemini_transcribe(
        self, gemini: GeminiClient, path: Path, mime: str, is_video: bool, models: tuple[str, ...]
    ) -> str:
        uploaded = await gemini.upload(path, mime)
        try:
            await gemini.wait_until_active(uploaded)
            return await run_with_fallback(
                models,
                self._cooldowns,
                lambda model: gemini.generate(
                    model, build_gemini_transcription_request(model, uploaded.uri, mime, is_video)
                ),
            )
        finally:
            await gemini.delete_quietly(uploaded.name)

    async def summarize_each(
        self,
        transcript: str,
        on_summary: Callable[[ProviderSummary], Awaitable[None]] | None = None,
    ) -> list[ProviderSummary]:
        """One summary per provider. on_summary fires as soon as that provider finishes."""
        if not self.is_available:
            raise UserFacingError(texts.UNAVAILABLE)
        prompt = SUMMARY_PROMPT + transcript

        async def run(summary: Awaitable[ProviderSummary]) -> ProviderSummary:
            item = await summary
            if on_summary is not None:
                await on_summary(item)
            return item

        jobs: list[Awaitable[ProviderSummary]] = []
        if self._groq is not None:
            jobs.append(run(self._with_timeout(self._groq_summary(prompt), GROQ_SUMMARY_MODELS[0])))
        if self._gemini is not None:
            jobs.append(run(self._with_timeout(self._gemini_summary(prompt), "Gemini")))
        results = list(await asyncio.gather(*jobs))
        if not results or all(item.error for item in results):
            error = next((item.error for item in results if item.error), texts.SUMMARY_EMPTY)
            raise UserFacingError(error)
        return results

    async def _with_timeout(self, summary: Awaitable[ProviderSummary], label: str) -> ProviderSummary:
        try:
            async with asyncio.timeout(SUMMARY_TIMEOUT_S):
                return await summary
        except TimeoutError:
            logger.warning("summary provider=%s timed out", label)
            return ProviderSummary(label, error=texts.SERVICE_TIMEOUT)

    async def _groq_summary(self, prompt: str) -> ProviderSummary:
        label = GROQ_SUMMARY_MODELS[0]
        if not self._cooldowns.has_available(GROQ_SUMMARY_MODELS):
            return ProviderSummary(label, error=texts.QUOTA_EXHAUSTED)
        groq = self._groq
        assert groq is not None
        try:
            text = format_summary(
                await run_with_fallback(GROQ_SUMMARY_MODELS, self._cooldowns, lambda model: groq.chat(model, prompt))
            )
        except ApiError as error:
            logger.warning("provider=groq summary failed status=%s", error.status)
            return ProviderSummary(label, error=describe_api_error(error))
        except AllModelsExhaustedError:
            return ProviderSummary(label, error=texts.QUOTA_EXHAUSTED)
        except httpx.HTTPError as error:
            logger.warning("provider=groq summary failed error=%s", type(error).__name__)
            return ProviderSummary(label, error=_describe_failure(error))
        if not text:
            return ProviderSummary(label, error=texts.SUMMARY_EMPTY)
        return ProviderSummary(label, text=text)

    async def _gemini_summary(self, prompt: str) -> ProviderSummary:
        if not self._cooldowns.has_available(GEMINI_SUMMARY_MODELS):
            return ProviderSummary("Gemini", error=texts.QUOTA_EXHAUSTED)
        gemini = self._gemini
        assert gemini is not None
        last_model = GEMINI_SUMMARY_MODELS[0]

        async def generate(model: str) -> str:
            nonlocal last_model
            last_model = model
            request: dict[str, Any] = {"contents": [{"parts": [{"text": prompt}]}]}
            if model == "gemini-3.8-flash":
                request["generationConfig"] = {"thinkingConfig": {"thinkingLevel": "LOW"}}
            return await gemini.generate(model, request)

        try:
            text = format_summary(await run_with_fallback(GEMINI_SUMMARY_MODELS, self._cooldowns, generate))
        except ApiError as error:
            logger.warning("provider=gemini summary failed status=%s", error.status)
            return ProviderSummary(last_model, error=describe_api_error(error))
        except AllModelsExhaustedError:
            return ProviderSummary("Gemini", error=texts.QUOTA_EXHAUSTED)
        except httpx.HTTPError as error:
            logger.warning("provider=gemini summary failed error=%s", type(error).__name__)
            return ProviderSummary(last_model, error=_describe_failure(error))
        if not text:
            return ProviderSummary(last_model, error=texts.SUMMARY_EMPTY)
        return ProviderSummary(last_model, text=text)


def _describe_failure(error: Exception) -> str:
    if isinstance(error, httpx.TimeoutException):
        return texts.SERVICE_TIMEOUT
    return texts.GENERIC_ERROR.format(provider="AI", message=type(error).__name__)
