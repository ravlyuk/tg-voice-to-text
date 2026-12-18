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
from voice_bot.model_chain import DEFAULT_QUOTA_BACKOFF_S, ModelCooldowns, run_with_fallback
from voice_bot.providers.gemini import GeminiClient
from voice_bot.providers.groq import GroqClient
from voice_bot.text_utils import SPOKEN_CYRILLIC_RATIO, cyrillic_ratio, format_summary, is_suspiciously_english

logger = logging.getLogger(__name__)

GROQ_MAX_FILE_BYTES = 25 * MEGABYTE
GEMINI_MAX_FILE_BYTES = 100 * MEGABYTE

GROQ_TRANSCRIBE_MODELS = ("whisper-large-v3", "whisper-large-v3-turbo")
GROQ_SUMMARY_MODELS = ("openai/gpt-oss-120b",)
GROQ_SPOKEN_LANGUAGE_RETRIES = ("uk", "ru")
GROQ_SPOKEN_LANGUAGE_PROMPT = "Дослівна розшифровка мовою мовлення, без перекладу."

# gemini-transcribe-1 replaced gemini-3.5-transcribe in December 2026; the old one still works and keeps its own quota.
GEMINI_TRANSCRIBE_MODELS = frozenset({"gemini-transcribe-1", "gemini-3.5-transcribe"})
GEMINI_AUDIO_MODELS = ("gemini-transcribe-1", "gemini-3.5-transcribe", "gemini-3.5-flash")
GEMINI_VIDEO_MODELS = ("gemini-3.5-flash", "gemini-3.8-flash")
# Temporary comparison set. gemini-3.8-flash is included on purpose so its audio quality can be judged.
COMPARE_GEMINI_AUDIO = (*GEMINI_AUDIO_MODELS, "gemini-3.8-flash")
COMPARE_GEMINI_VIDEO = GEMINI_VIDEO_MODELS
GEMINI_SUMMARY_MODELS = ("gemini-3.5-flash", "gemini-3.8-flash")
GEMINI_LANGUAGE_CODES = ("uk", "ru", "en")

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


@dataclass(frozen=True, slots=True)
class ModelTranscript:
    """One model's transcript of the same recording. text is empty when the model found no speech."""

    model: str
    text: str = ""
    error: str | None = None


def render_variant(variant: ModelTranscript) -> str:
    if variant.error:
        body = f"⚠️ {variant.error}"
    elif not variant.text.strip():
        body = texts.NO_SPEECH
    else:
        body = variant.text
    return f"{variant.model}\n\n{body}"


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
    return {"contents": [{"parts": [{"text": prompt}, file_part]}]}


class Transcriber:
    def __init__(self, groq: GroqClient | None, gemini: GeminiClient | None, cooldowns: ModelCooldowns) -> None:
        self._groq = groq
        self._gemini = gemini
        self._cooldowns = cooldowns

    @property
    def is_available(self) -> bool:
        return self._groq is not None or self._gemini is not None

    async def transcribe_all(
        self,
        path: Path,
        mime: str,
        is_video: bool,
        on_model: Callable[[str], Awaitable[None]] | None = None,
    ) -> list[ModelTranscript]:
        """Run every available model on the same file. One model's failure does not skip the rest."""
        if not self.is_available:
            raise UserFacingError(texts.UNAVAILABLE)
        size = path.stat().st_size
        logger.info("compare bytes=%d mime=%s video=%s", size, mime, is_video)
        variants: list[ModelTranscript] = []
        if self._groq is not None:
            variants.extend(await self._groq_all(path, mime, size, on_model))
        if self._gemini is not None:
            models = COMPARE_GEMINI_VIDEO if is_video else COMPARE_GEMINI_AUDIO
            variants.extend(await self._gemini_all(path, mime, is_video, size, models, on_model))
        return variants

    async def _groq_all(
        self,
        path: Path,
        mime: str,
        size: int,
        on_model: Callable[[str], Awaitable[None]] | None,
    ) -> list[ModelTranscript]:
        if size > GROQ_MAX_FILE_BYTES:
            return [ModelTranscript(model, error=texts.GROQ_FILE_TOO_BIG) for model in GROQ_TRANSCRIBE_MODELS]
        audio = await asyncio.to_thread(path.read_bytes)
        variants: list[ModelTranscript] = []
        for model in GROQ_TRANSCRIBE_MODELS:
            await _notify(on_model, model)
            if self._cooldowns.is_cooling_down(model):
                variants.append(ModelTranscript(model, error=texts.QUOTA_EXHAUSTED))
                continue
            try:
                variants.append(ModelTranscript(model, text=await self._groq_transcribe(model, audio, mime)))
            except ApiError as error:
                if error.is_quota:
                    self._cooldowns.mark_exhausted(model, error.quota_backoff_s(DEFAULT_QUOTA_BACKOFF_S))
                logger.warning("provider=groq model=%s failed status=%s", model, error.status)
                variants.append(ModelTranscript(model, error=describe_api_error(error)))
            except httpx.HTTPError as error:
                logger.warning("provider=groq model=%s failed error=%s", model, type(error).__name__)
                variants.append(ModelTranscript(model, error=_describe_failure(error)))
        return variants

    async def _gemini_all(
        self,
        path: Path,
        mime: str,
        is_video: bool,
        size: int,
        models: tuple[str, ...],
        on_model: Callable[[str], Awaitable[None]] | None,
    ) -> list[ModelTranscript]:
        usable = [model for model in models if not (is_video and model in GEMINI_TRANSCRIBE_MODELS)]
        if size > GEMINI_MAX_FILE_BYTES:
            return [ModelTranscript(model, error=texts.FILE_TOO_LARGE_100MB) for model in usable]
        if not self._cooldowns.has_available(usable):
            return [ModelTranscript(model, error=texts.QUOTA_EXHAUSTED) for model in usable]
        assert self._gemini is not None
        gemini = self._gemini
        try:
            await _notify(on_model, "Gemini")
            uploaded = await gemini.upload(path, mime)
        except ApiError as error:
            logger.warning("provider=gemini upload failed status=%s", error.status)
            return [ModelTranscript(model, error=describe_api_error(error)) for model in usable]
        except httpx.HTTPError as error:
            logger.warning("provider=gemini upload failed error=%s", type(error).__name__)
            return [ModelTranscript(model, error=_describe_failure(error)) for model in usable]
        try:
            await gemini.wait_until_active(uploaded)
            variants: list[ModelTranscript] = []
            for model in usable:
                await _notify(on_model, model)
                if self._cooldowns.is_cooling_down(model):
                    variants.append(ModelTranscript(model, error=texts.QUOTA_EXHAUSTED))
                    continue
                try:
                    text = await gemini.generate(
                        model, build_gemini_transcription_request(model, uploaded.uri, mime, is_video)
                    )
                    variants.append(ModelTranscript(model, text=text))
                except ApiError as error:
                    if error.is_quota:
                        self._cooldowns.mark_exhausted(model, error.quota_backoff_s(DEFAULT_QUOTA_BACKOFF_S))
                    logger.warning("provider=gemini model=%s failed status=%s", model, error.status)
                    variants.append(ModelTranscript(model, error=describe_api_error(error)))
                except httpx.HTTPError as error:
                    logger.warning("provider=gemini model=%s failed error=%s", model, type(error).__name__)
                    variants.append(ModelTranscript(model, error=_describe_failure(error)))
            return variants
        except ApiError as error:
            logger.warning("provider=gemini prepare failed status=%s", error.status)
            return [ModelTranscript(model, error=describe_api_error(error)) for model in usable]
        except httpx.HTTPError as error:
            logger.warning("provider=gemini prepare failed error=%s", type(error).__name__)
            return [ModelTranscript(model, error=_describe_failure(error)) for model in usable]
        finally:
            await gemini.delete_quietly(uploaded.name)

    async def transcribe(self, path: Path, mime: str, is_video: bool) -> str:
        """Return the verbatim transcript ("" when there is no speech) or raise UserFacingError."""
        if not self.is_available:
            raise UserFacingError(texts.UNAVAILABLE)
        size = path.stat().st_size
        logger.info("transcribe bytes=%d mime=%s video=%s", size, mime, is_video)
        last_error: ApiError | None = None
        last_failure: Exception | None = None

        if (
            self._groq is not None
            and size <= GROQ_MAX_FILE_BYTES
            and self._cooldowns.has_available(GROQ_TRANSCRIBE_MODELS)
        ):
            audio = await asyncio.to_thread(path.read_bytes)
            try:
                return await run_with_fallback(
                    GROQ_TRANSCRIBE_MODELS, self._cooldowns, lambda model: self._groq_transcribe(model, audio, mime)
                )
            except ApiError as error:
                logger.warning("provider=groq failed status=%s, falling back", error.status)
                last_error = error
            except AllModelsExhaustedError:
                pass
            except httpx.HTTPError as error:
                logger.warning("provider=groq failed error=%s, falling back", type(error).__name__)
                last_failure = error

        if self._gemini is not None:
            if size > GEMINI_MAX_FILE_BYTES:
                raise UserFacingError(texts.FILE_TOO_LARGE_100MB)
            models = GEMINI_VIDEO_MODELS if is_video else GEMINI_AUDIO_MODELS
            if self._cooldowns.has_available(models):
                try:
                    return await self._gemini_transcribe(self._gemini, path, mime, is_video, models)
                except ApiError as error:
                    logger.warning("provider=gemini failed status=%s", error.status)
                    last_error = error
                except AllModelsExhaustedError:
                    pass
                except httpx.HTTPError as error:
                    logger.warning("provider=gemini failed error=%s", type(error).__name__)
                    last_failure = error
            else:
                logger.info("provider=gemini all models over quota, skipping upload")

        if last_error is not None:
            raise UserFacingError(describe_api_error(last_error))
        if last_failure is not None:
            raise UserFacingError(_describe_failure(last_failure))
        if self._gemini is None and size > GROQ_MAX_FILE_BYTES:
            raise UserFacingError(texts.FILE_TOO_LARGE_25MB_NO_GEMINI)
        raise UserFacingError(texts.QUOTA_EXHAUSTED)

    async def _groq_transcribe(self, model: str, audio: bytes, mime: str) -> str:
        assert self._groq is not None
        detected = await self._groq.transcribe(model, audio, mime)
        if not (detected.is_english and is_suspiciously_english(detected.text)):
            return detected.text
        for language in GROQ_SPOKEN_LANGUAGE_RETRIES:
            try:
                spoken = await self._groq.transcribe(model, audio, mime, language, GROQ_SPOKEN_LANGUAGE_PROMPT)
            except ApiError as error:
                if error.is_quota:
                    self._cooldowns.mark_exhausted(model, error.quota_backoff_s(DEFAULT_QUOTA_BACKOFF_S))
                logger.warning("provider=groq model=%s language retry failed status=%s", model, error.status)
                break
            except httpx.HTTPError as error:
                logger.warning("provider=groq model=%s language retry failed error=%s", model, type(error).__name__)
                break
            if cyrillic_ratio(spoken.text) >= SPOKEN_CYRILLIC_RATIO:
                logger.info("provider=groq model=%s kept language=%s instead of english", model, language)
                return spoken.text
        return detected.text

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

    async def summarize(self, transcript: str) -> str:
        if not self.is_available:
            raise UserFacingError(texts.UNAVAILABLE)
        prompt = SUMMARY_PROMPT + transcript
        last_error: ApiError | None = None
        last_failure: Exception | None = None

        if self._groq is not None and self._cooldowns.has_available(GROQ_SUMMARY_MODELS):
            groq = self._groq
            try:
                summary = format_summary(
                    await run_with_fallback(
                        GROQ_SUMMARY_MODELS, self._cooldowns, lambda model: groq.chat(model, prompt)
                    )
                )
                if summary or self._gemini is None:
                    return _finalize_summary(summary)
            except ApiError as error:
                logger.warning("provider=groq summary failed status=%s, falling back", error.status)
                last_error = error
            except AllModelsExhaustedError:
                pass
            except httpx.HTTPError as error:
                last_failure = error

        if self._gemini is not None:
            gemini = self._gemini
            request = {"contents": [{"parts": [{"text": prompt}]}]}
            try:
                return _finalize_summary(
                    await run_with_fallback(
                        GEMINI_SUMMARY_MODELS, self._cooldowns, lambda model: gemini.generate(model, request)
                    )
                )
            except ApiError as error:
                last_error = error
            except AllModelsExhaustedError:
                pass
            except httpx.HTTPError as error:
                last_failure = error

        if last_error is not None:
            raise UserFacingError(describe_api_error(last_error))
        if last_failure is not None:
            raise UserFacingError(_describe_failure(last_failure))
        raise UserFacingError(texts.QUOTA_EXHAUSTED)


def _finalize_summary(raw: str) -> str:
    summary = format_summary(raw)
    if not summary:
        raise UserFacingError(texts.SUMMARY_EMPTY)
    return summary


async def _notify(on_model: Callable[[str], Awaitable[None]] | None, model: str) -> None:
    if on_model is not None:
        await on_model(model)


def _describe_failure(error: Exception) -> str:
    if isinstance(error, httpx.TimeoutException):
        return texts.SERVICE_TIMEOUT
    return texts.GENERIC_ERROR.format(provider="AI", message=type(error).__name__)
