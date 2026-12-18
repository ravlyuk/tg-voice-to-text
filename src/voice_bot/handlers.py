import logging
import tempfile
from pathlib import Path
from typing import Literal

from aiogram import Bot, F, Router
from aiogram.enums import ChatType, ContentType
from aiogram.exceptions import TelegramAPIError, TelegramBadRequest
from aiogram.filters import Command, CommandStart
from aiogram.filters.callback_data import CallbackData
from aiogram.types import (
    CallbackQuery,
    EphemeralMessageParameters,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
    ReplyParameters,
)

from voice_bot import texts
from voice_bot.errors import UserFacingError
from voice_bot.limits import Rejected, TranscriptionGate
from voice_bot.media import VIDEO_MP4, ExtractionStatus, extract_audio, normalize_audio_mime
from voice_bot.summaries import StoredTranscript, SummaryStore, can_summarize
from voice_bot.text_utils import split_for_telegram
from voice_bot.transcriber import Transcriber

logger = logging.getLogger(__name__)

TELEGRAM_BOT_DOWNLOAD_LIMIT_BYTES = 20 * 1024 * 1024
DOWNLOAD_TIMEOUT_S = 120


class SummaryCallback(CallbackData, prefix="sum"):
    action: Literal["summary", "full"]
    is_multipart: bool = False


def _summary_keyboard(action: Literal["summary", "full"], is_multipart: bool) -> InlineKeyboardMarkup:
    label = texts.SUMMARY_BUTTON if action == "summary" else texts.FULL_TEXT_BUTTON
    data = SummaryCallback(action=action, is_multipart=is_multipart).pack()
    return InlineKeyboardMarkup(inline_keyboard=[[InlineKeyboardButton(text=label, callback_data=data)]])


def _is_disappearing(message: Message) -> bool:
    return message.ephemeral_message_id is not None or message.message_id == 0


def _requester_id(message: Message) -> int:
    if message.from_user is not None:
        return message.from_user.id
    if message.sender_chat is not None:
        return message.sender_chat.id
    return message.chat.id


async def handle_start(message: Message) -> None:
    await message.answer(texts.START)


async def handle_voice(
    message: Message,
    bot: Bot,
    transcriber: Transcriber,
    gate: TranscriptionGate,
    summaries: SummaryStore,
    temp_dir: Path | None,
) -> None:
    if _is_disappearing(message):
        return
    if not transcriber.is_available:
        await message.reply(texts.UNAVAILABLE)
        return

    media = message.voice or message.video_note
    assert media is not None
    if media.file_size and media.file_size > TELEGRAM_BOT_DOWNLOAD_LIMIT_BYTES:
        await message.reply(texts.TELEGRAM_FILE_TOO_BIG)
        return

    status = await message.reply(texts.PROCESSING)
    try:
        admission = await gate.admit(_requester_id(message))
    except Rejected as rejection:
        await _show(status, rejection.message)
        return

    async with admission:
        try:
            transcript = await _transcribe(bot, message, temp_dir, transcriber)
        except UserFacingError as error:
            await admission.refund()
            await _show(status, f"⚠️ {error.message}")
            return
        except Exception as error:
            logger.exception("transcription crashed error=%s", type(error).__name__)
            await admission.refund()
            await _show(status, f"⚠️ {texts.GENERIC_ERROR.format(provider='AI', message=type(error).__name__)}")
            return

    await _deliver_transcript(bot, status, transcript, summaries)


async def _transcribe(bot: Bot, message: Message, temp_dir: Path | None, transcriber: Transcriber) -> str:
    """Download into a private temp dir that is removed (with any extracted track) before returning."""
    is_video = message.video_note is not None
    media = message.video_note or message.voice
    assert media is not None
    with tempfile.TemporaryDirectory(prefix="voice-", dir=temp_dir) as work_dir:
        source = Path(work_dir) / ("round.mp4" if is_video else "voice.bin")
        await _download(bot, media.file_id, source)
        if not is_video:
            return await transcriber.transcribe(source, normalize_audio_mime(message.voice.mime_type), is_video=False)

        extraction = await extract_audio(source)
        if extraction.status is ExtractionStatus.NO_AUDIO:
            return ""
        if extraction.status is ExtractionStatus.OK and extraction.path and extraction.mime:
            return await transcriber.transcribe(extraction.path, extraction.mime, is_video=False)
        return await transcriber.transcribe(source, VIDEO_MP4, is_video=True)


async def _download(bot: Bot, file_id: str, destination: Path) -> None:
    try:
        telegram_file = await bot.get_file(file_id)
    except TelegramBadRequest as error:
        if "too big" in error.message.lower():
            raise UserFacingError(texts.TELEGRAM_FILE_TOO_BIG) from error
        logger.warning("telegram getFile failed error=%s", type(error).__name__)
        raise UserFacingError(texts.DOWNLOAD_FAILED) from error
    if not telegram_file.file_path:
        raise UserFacingError(texts.DOWNLOAD_FAILED)
    try:
        await bot.download_file(telegram_file.file_path, destination=destination, timeout=DOWNLOAD_TIMEOUT_S)
    except Exception as error:
        # aiohttp errors may carry the download URL, which contains the bot token: log the type only.
        logger.warning("telegram download failed error=%s", type(error).__name__)
        raise UserFacingError(texts.DOWNLOAD_FAILED) from None


async def _deliver_transcript(bot: Bot, status: Message, transcript: str, summaries: SummaryStore) -> None:
    if not transcript.strip():
        await _show(status, texts.NO_SPEECH)
        return
    chunks = split_for_telegram(transcript)
    is_multipart = len(chunks) > 1
    markup = _summary_keyboard("summary", is_multipart) if can_summarize(transcript) else None
    shown = await _show(status, chunks[0], markup)
    if markup is not None:
        summaries.remember_transcript(shown.chat.id, shown.message_id, transcript, chunks[0])
    for chunk in chunks[1:]:
        await bot.send_message(
            shown.chat.id,
            chunk,
            message_thread_id=shown.message_thread_id if shown.is_topic_message else None,
            reply_parameters=ReplyParameters(message_id=shown.message_id, allow_sending_without_reply=True),
        )


async def _show(status: Message, text: str, markup: InlineKeyboardMarkup | None = None) -> Message:
    """Replace the single service message with the result; fall back to a new reply if it was deleted."""
    try:
        edited = await status.edit_text(text, reply_markup=markup)
        return edited if isinstance(edited, Message) else status
    except TelegramBadRequest as error:
        logger.warning("edit status failed error=%s", type(error).__name__)
        return await status.answer(text, reply_markup=markup)


async def handle_summary_toggle(
    callback: CallbackQuery,
    callback_data: SummaryCallback,
    bot: Bot,
    transcriber: Transcriber,
    summaries: SummaryStore,
) -> None:
    message = callback.message
    if not isinstance(message, Message):
        await callback.answer(texts.SUMMARY_UNAVAILABLE, show_alert=True)
        return
    chat_id, message_id = message.chat.id, message.message_id
    stored = summaries.transcript(chat_id, message_id)

    if callback_data.action == "full":
        if stored is None:
            await callback.answer(texts.SUMMARY_UNAVAILABLE, show_alert=True)
            return
        await _edit_quietly(message, stored.first_chunk, _summary_keyboard("summary", callback_data.is_multipart))
        await callback.answer()
        return

    if stored is None:
        # After a restart the full single-part transcript is still the message text itself.
        if callback_data.is_multipart or not message.text:
            await callback.answer(texts.SUMMARY_UNAVAILABLE, show_alert=True)
            return
        stored = StoredTranscript(message.text, message.text)
        summaries.remember_transcript(chat_id, message_id, stored.full_text, stored.first_chunk)

    key = summaries.summary_key(chat_id, message_id, stored.full_text)
    if summaries.is_loading(key):
        await callback.answer(texts.SUMMARY_LOADING)
        return
    full_text_keyboard = _summary_keyboard("full", callback_data.is_multipart)
    cached = summaries.summary(key)
    if cached is not None:
        await _edit_quietly(message, cached, full_text_keyboard)
        await callback.answer()
        return

    summaries.start_loading(key)
    await callback.answer(texts.SUMMARY_LOADING)
    summary: str | None = None
    try:
        summary = await transcriber.summarize(stored.full_text)
    except UserFacingError as error:
        await _notify_presser(bot, callback, f"⚠️ {error.message}")
    except Exception as error:
        logger.exception("summary crashed error=%s", type(error).__name__)
        await _notify_presser(bot, callback, texts.SUMMARY_EMPTY)
    finally:
        summaries.finish_loading(key, summary)
    if summary:
        logger.info("summary done chars=%d", len(summary))
        await _edit_quietly(message, summary, full_text_keyboard)


async def _edit_quietly(message: Message, text: str, markup: InlineKeyboardMarkup) -> None:
    try:
        await message.edit_text(text, reply_markup=markup)
    except TelegramBadRequest as error:
        logger.warning("edit failed error=%s", type(error).__name__)


async def _notify_presser(bot: Bot, callback: CallbackQuery, text: str) -> None:
    """Show an error only to the user who pressed the button, without touching the transcript."""
    try:
        await bot.send_message(
            chat_id=None,
            text=text,
            ephemeral_message_parameters=EphemeralMessageParameters(callback_query_id=callback.id),
        )
    except TelegramAPIError as error:
        logger.warning("ephemeral notify failed error=%s", type(error).__name__)


USER_CONTENT_TYPES = frozenset(
    {
        ContentType.TEXT,
        ContentType.AUDIO,
        ContentType.DOCUMENT,
        ContentType.PHOTO,
        ContentType.VIDEO,
        ContentType.STICKER,
        ContentType.ANIMATION,
        ContentType.LOCATION,
        ContentType.CONTACT,
        ContentType.POLL,
    }
)


async def handle_other_private(message: Message) -> None:
    if _is_disappearing(message):
        return
    await message.answer(texts.UNSUPPORTED_MEDIA)


def create_router() -> Router:
    router = Router(name="voice")
    router.message.register(handle_start, CommandStart())
    router.message.register(handle_start, Command("help"))
    router.message.register(handle_voice, F.voice | F.video_note)
    router.callback_query.register(handle_summary_toggle, SummaryCallback.filter())
    router.message.register(
        handle_other_private, F.chat.type == ChatType.PRIVATE, F.content_type.in_(USER_CONTENT_TYPES)
    )
    return router
