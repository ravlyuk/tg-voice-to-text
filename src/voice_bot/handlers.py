import logging
import tempfile
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Literal

from aiogram import Bot, F, Router
from aiogram.enums import ChatType, ContentType
from aiogram.exceptions import TelegramAPIError, TelegramBadRequest
from aiogram.filters import Command, CommandObject, CommandStart
from aiogram.filters.callback_data import CallbackData
from aiogram.types import (
    CallbackQuery,
    EphemeralMessageParameters,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    InputRichMessage,
    Message,
    ReplyParameters,
)

from voice_bot import texts
from voice_bot.access import AccessList
from voice_bot.errors import UserFacingError
from voice_bot.limits import Rejected, TranscriptionGate
from voice_bot.media import VIDEO_MP4, ExtractionStatus, extract_audio, normalize_audio_mime
from voice_bot.summaries import StoredTranscript, SummaryStore, can_summarize
from voice_bot.text_utils import TELEGRAM_TEXT_LIMIT, rich_html, split_for_telegram
from voice_bot.transcriber import ModelTranscript, Transcriber, render_variant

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


async def handle_start(message: Message, command: CommandObject, access: AccessList) -> None:
    if access.is_restricted:
        user_id = _requester_id(message)
        if access.code_matches((command.args or "").strip()):
            await access.grant(user_id)
        elif not await access.is_allowed(user_id):
            await message.answer(texts.NO_ACCESS)
            return
    await message.answer(texts.START)


async def handle_voice(
    message: Message,
    bot: Bot,
    transcriber: Transcriber,
    gate: TranscriptionGate,
    summaries: SummaryStore,
    temp_dir: Path | None,
    access: AccessList,
) -> None:
    if _is_disappearing(message):
        return
    if await _refuse_if_locked(message, access):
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

    origin_id = status.reply_to_message.message_id if status.reply_to_message else status.message_id
    thread_id = status.message_thread_id if status.is_topic_message else None
    progress = status
    holds_result = False
    streamed = False

    async def show_model(model: str) -> None:
        nonlocal progress, holds_result
        label = f"⏳ {model}"
        if holds_result:
            progress = await bot.send_message(
                status.chat.id,
                label,
                message_thread_id=thread_id,
                reply_parameters=ReplyParameters(message_id=origin_id, allow_sending_without_reply=True),
            )
            holds_result = False
            return
        try:
            await progress.edit_text(label)
        except TelegramBadRequest as error:
            logger.debug("progress edit failed error=%s", type(error).__name__)

    async def on_variant(variant: ModelTranscript) -> None:
        nonlocal holds_result, streamed
        streamed = True
        visible = render_variant(variant)
        shown = await _publish(
            bot,
            progress,
            visible,
            _variant_markup(variant),
            edit=not holds_result,
            reply_to=origin_id,
            thread_id=thread_id,
        )
        speech = variant.text.strip()
        if not variant.error and speech and can_summarize(speech):
            summaries.remember_transcript(shown.chat.id, [shown.message_id], speech, [visible], thread_id)
        holds_result = True

    async with admission:
        try:
            variants = await _transcribe(bot, message, temp_dir, transcriber, show_model, on_variant)
        except UserFacingError as error:
            await admission.refund()
            await _show(status, f"⚠️ {error.message}")
            return
        except Exception as error:
            logger.exception("transcription crashed error=%s", type(error).__name__)
            await admission.refund()
            await _show(status, f"⚠️ {texts.GENERIC_ERROR.format(provider='AI', message=type(error).__name__)}")
            return

    if streamed:
        return
    if variants is None:
        await _show(status, texts.NO_SPEECH)
        return
    if not variants:
        await _show(status, texts.UNAVAILABLE)
        return
    await _deliver_variants(bot, status, variants, summaries)


def _variant_markup(variant: ModelTranscript) -> InlineKeyboardMarkup | None:
    speech = variant.text.strip()
    if variant.error or not speech or not can_summarize(speech):
        return None
    return _summary_keyboard("summary", False)


async def _transcribe(
    bot: Bot,
    message: Message,
    temp_dir: Path | None,
    transcriber: Transcriber,
    on_model: Callable[[str], Awaitable[None]],
    on_variant: Callable[[ModelTranscript], Awaitable[None]],
) -> list[ModelTranscript] | None:
    """Download into a private temp dir that is removed (with any extracted track) before returning."""
    is_video = message.video_note is not None
    media = message.video_note or message.voice
    assert media is not None
    with tempfile.TemporaryDirectory(prefix="voice-", dir=temp_dir) as work_dir:
        source = Path(work_dir) / ("round.mp4" if is_video else "voice.bin")
        await _download(bot, media.file_id, source)
        if not is_video:
            assert message.voice is not None
            mime = normalize_audio_mime(message.voice.mime_type)
            return await transcriber.transcribe_all(
                source, mime, is_video=False, on_model=on_model, on_variant=on_variant
            )

        extraction = await extract_audio(source)
        if extraction.status is ExtractionStatus.NO_AUDIO:
            return None
        if extraction.status is ExtractionStatus.OK and extraction.path and extraction.mime:
            return await transcriber.transcribe_all(
                extraction.path, extraction.mime, False, on_model=on_model, on_variant=on_variant
            )
        return await transcriber.transcribe_all(source, VIDEO_MP4, True, on_model=on_model, on_variant=on_variant)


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


async def _deliver_variants(
    bot: Bot, status: Message, variants: list[ModelTranscript], summaries: SummaryStore
) -> None:
    origin_id = status.reply_to_message.message_id if status.reply_to_message else status.message_id
    thread_id = status.message_thread_id if status.is_topic_message else None
    for index, variant in enumerate(variants):
        visible = render_variant(variant)
        speech = None if variant.error or not variant.text.strip() else variant.text
        markup = _summary_keyboard("summary", False) if speech and can_summarize(speech) else None
        shown = await _publish(bot, status, visible, markup, edit=index == 0, reply_to=origin_id, thread_id=thread_id)
        if speech and markup is not None:
            summaries.remember_transcript(shown.chat.id, [shown.message_id], speech, [visible], thread_id)


async def _publish(
    bot: Bot,
    status: Message,
    visible: str,
    markup: InlineKeyboardMarkup | None,
    *,
    edit: bool,
    reply_to: int,
    thread_id: int | None,
) -> Message:
    if len(visible) <= TELEGRAM_TEXT_LIMIT:
        if edit:
            return await _show(status, visible, markup)
        return await bot.send_message(
            status.chat.id,
            visible,
            message_thread_id=thread_id,
            reply_parameters=ReplyParameters(message_id=reply_to, allow_sending_without_reply=True),
            reply_markup=markup,
        )
    rich = InputRichMessage(html=rich_html(visible))
    if edit:
        try:
            edited = await status.edit_text(rich_message=rich, reply_markup=markup)
            return edited if isinstance(edited, Message) else status
        except TelegramBadRequest as error:
            logger.warning("rich transcript failed error=%s", type(error).__name__)
            shown, _, _ = await _show_long_transcript(bot, status, visible, markup)
            return shown
    try:
        return await bot.send_rich_message(
            chat_id=status.chat.id,
            rich_message=rich,
            message_thread_id=thread_id,
            reply_parameters=ReplyParameters(message_id=reply_to, allow_sending_without_reply=True),
            reply_markup=markup,
        )
    except TelegramBadRequest as error:
        logger.warning("rich transcript failed error=%s", type(error).__name__)
        return await _send_plain_chunks(bot, status, visible, markup, reply_to, thread_id)


async def _send_plain_chunks(
    bot: Bot,
    status: Message,
    visible: str,
    markup: InlineKeyboardMarkup | None,
    reply_to: int,
    thread_id: int | None,
) -> Message:
    chunks = split_for_telegram(visible)
    shown = status
    for index, chunk in enumerate(chunks):
        is_last = index == len(chunks) - 1
        shown = await bot.send_message(
            status.chat.id,
            chunk,
            message_thread_id=thread_id,
            reply_parameters=ReplyParameters(message_id=reply_to, allow_sending_without_reply=True),
            reply_markup=markup if is_last else None,
        )
    return shown


async def _show_long_transcript(
    bot: Bot, status: Message, transcript: str, markup: InlineKeyboardMarkup | None
) -> tuple[Message, list[str], list[int]]:
    """One bubble for the whole transcript. Plain messages stop at 4096 characters, rich messages do not."""
    try:
        edited = await status.edit_text(rich_message=InputRichMessage(html=rich_html(transcript)), reply_markup=markup)
        shown = edited if isinstance(edited, Message) else status
        return shown, [transcript], [shown.message_id]
    except TelegramBadRequest as error:
        logger.warning("rich transcript failed error=%s", type(error).__name__)
    chunks = split_for_telegram(transcript)
    shown = await _show(status, chunks[0], markup if len(chunks) == 1 else None)
    message_ids = [shown.message_id]
    for index, chunk in enumerate(chunks[1:], start=1):
        is_last = index == len(chunks) - 1
        shown = await bot.send_message(
            shown.chat.id,
            chunk,
            message_thread_id=shown.message_thread_id if shown.is_topic_message else None,
            reply_parameters=ReplyParameters(message_id=shown.message_id, allow_sending_without_reply=True),
            reply_markup=markup if is_last else None,
        )
        message_ids.append(shown.message_id)
    return shown, chunks, message_ids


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
    access: AccessList,
) -> None:
    message = callback.message
    if not isinstance(message, Message):
        await callback.answer(texts.SUMMARY_UNAVAILABLE, show_alert=True)
        return
    if callback.from_user is None or not await access.is_allowed(callback.from_user.id):
        await callback.answer(texts.NO_ACCESS, show_alert=True)
        return
    chat_id = message.chat.id
    stored = summaries.transcript(chat_id, message.message_id)

    if callback_data.action == "full":
        if stored is None:
            await callback.answer(texts.SUMMARY_UNAVAILABLE, show_alert=True)
            return
        await _show_full_text(bot, summaries, chat_id, stored)
        await callback.answer()
        return

    if stored is None:
        # After a restart a single-part transcript is still the message text itself.
        if callback_data.is_multipart or not message.text:
            await callback.answer(texts.SUMMARY_UNAVAILABLE, show_alert=True)
            return
        thread_id = message.message_thread_id if message.is_topic_message else None
        stored = summaries.remember_transcript(chat_id, [message.message_id], message.text, [message.text], thread_id)

    key = summaries.summary_key(chat_id, stored.anchor_id, stored.full_text)
    if summaries.is_loading(key):
        await callback.answer(texts.SUMMARY_LOADING)
        return
    is_multipart = len(stored.chunks) > 1
    cached = summaries.summary(key)
    if cached is not None:
        await callback.answer()
        await _show_summary(bot, chat_id, stored, cached, is_multipart)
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
        await _show_summary(bot, chat_id, stored, summary, is_multipart)


async def _show_summary(bot: Bot, chat_id: int, stored: StoredTranscript, summary: str, is_multipart: bool) -> None:
    """Replace the whole transcript with the summary. The extra parts disappear until toggled back."""
    if not await _edit_message(bot, chat_id, stored.anchor_id, summary, _summary_keyboard("full", is_multipart)):
        return
    for message_id in stored.message_ids[1:]:
        await _delete_quietly(bot, chat_id, message_id)
    stored.message_ids = [stored.anchor_id]


async def _show_full_text(bot: Bot, summaries: SummaryStore, chat_id: int, stored: StoredTranscript) -> None:
    chunks = stored.chunks
    is_multipart = len(chunks) > 1
    summary_button = _summary_keyboard("summary", is_multipart)
    first_markup = None if is_multipart else summary_button
    if not await _edit_message(
        bot, chat_id, stored.anchor_id, chunks[0], first_markup, rich=len(chunks[0]) > TELEGRAM_TEXT_LIMIT
    ):
        return
    message_ids = [stored.anchor_id]
    for index, chunk in enumerate(chunks[1:], start=1):
        is_last = index == len(chunks) - 1
        sent = await bot.send_message(
            chat_id,
            chunk,
            message_thread_id=stored.thread_id,
            reply_parameters=ReplyParameters(message_id=message_ids[-1], allow_sending_without_reply=True),
            reply_markup=summary_button if is_last else None,
        )
        message_ids.append(sent.message_id)
        summaries.bind(chat_id, sent.message_id, stored)
    stored.message_ids = message_ids


async def _edit_message(
    bot: Bot,
    chat_id: int,
    message_id: int,
    text: str,
    markup: InlineKeyboardMarkup | None,
    *,
    rich: bool = False,
) -> bool:
    content: dict[str, object] = {"rich_message": InputRichMessage(html=rich_html(text))} if rich else {"text": text}
    try:
        await bot.edit_message_text(chat_id=chat_id, message_id=message_id, reply_markup=markup, **content)
    except TelegramBadRequest as error:
        logger.warning("edit failed error=%s", type(error).__name__)
        return False
    return True


async def _delete_quietly(bot: Bot, chat_id: int, message_id: int) -> None:
    try:
        await bot.delete_message(chat_id, message_id)
    except TelegramBadRequest as error:
        logger.warning("delete failed error=%s", type(error).__name__)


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


async def handle_other_private(message: Message, access: AccessList) -> None:
    if _is_disappearing(message):
        return
    if await _refuse_if_locked(message, access):
        return
    await message.answer(texts.UNSUPPORTED_MEDIA)


async def _refuse_if_locked(message: Message, access: AccessList) -> bool:
    """True when the sender is not invited. In a group the bot stays quiet instead of replying."""
    if await access.is_allowed(_requester_id(message)):
        return False
    if message.chat.type == ChatType.PRIVATE:
        await message.answer(texts.NO_ACCESS)
    return True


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
