import asyncio
import datetime
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import pytest
from aiogram import Bot, Dispatcher
from aiogram.client.session.base import BaseSession
from aiogram.methods import AnswerCallbackQuery, DeleteMessage, EditMessageText, GetFile, SendMessage, TelegramMethod
from aiogram.types import CallbackQuery, Chat, File, Message, Update, User, VideoNote, Voice

from tests.conftest import needs_ffmpeg
from voice_bot import texts
from voice_bot.access import AccessList
from voice_bot.errors import UserFacingError
from voice_bot.handlers import SummaryCallback, create_router
from voice_bot.limits import DailyUsageStore, GateLimits, TranscriptionGate
from voice_bot.summaries import SummaryStore
from voice_bot.transcriber import ModelTranscript, render_variant

CHAT = Chat(id=-100, type="supergroup", title="Group")
USER = User(id=42, is_bot=False, first_name="Olena")
NOW = datetime.datetime(2026, 12, 18, tzinfo=datetime.UTC)
LONG_TEXT = "Це довге голосове повідомлення про плани на тиждень. " * 6


class RecordingSession(BaseSession):
    def __init__(self) -> None:
        super().__init__()
        self.requests: list[TelegramMethod[Any]] = []
        self.outgoing_ids: list[int] = []
        self.file_bytes = b"OggS" + b"\0" * 100
        self._next_id = 1000

    async def close(self) -> None:
        pass

    async def make_request(self, bot: Bot, method: TelegramMethod[Any], timeout: int | None = None) -> Any:
        self.requests.append(method)
        if isinstance(method, SendMessage):
            self._next_id += 1
            self.outgoing_ids.append(self._next_id)
            return Message(message_id=self._next_id, date=NOW, chat=CHAT, text=method.text).as_(bot)
        if isinstance(method, EditMessageText):
            return Message(message_id=method.message_id, date=NOW, chat=CHAT, text=method.text).as_(bot)
        if isinstance(method, GetFile):
            return File(file_id=method.file_id, file_unique_id="u", file_path="voice/file_1.oga")
        return True

    async def stream_content(
        self, url: str, headers: Any = None, timeout: int = 30, chunk_size: int = 65536, raise_for_status: bool = True
    ) -> AsyncGenerator[bytes]:
        yield self.file_bytes

    def of_type[M](self, method_type: type[M]) -> list[M]:
        return [request for request in self.requests if isinstance(request, method_type)]


class FakeTranscriber:
    def __init__(self, text: str = "Привіт", error: str | None = None) -> None:
        self.is_available = True
        self.text = text
        self.error = error
        self.seen_paths: list[Path] = []
        self.summary_calls = 0

    async def transcribe_all(
        self, path: Path, mime: str, is_video: bool, on_model=None, on_variant=None
    ) -> list[ModelTranscript]:
        return [ModelTranscript("whisper-large-v3", await self.transcribe(path, mime, is_video))]

    async def transcribe(self, path: Path, mime: str, is_video: bool) -> str:
        assert path.exists() and mime == "audio/ogg" and not is_video
        self.seen_paths.append(path)
        if self.error:
            raise UserFacingError(self.error)
        return self.text

    async def summarize(self, transcript: str) -> str:
        self.summary_calls += 1
        await asyncio.sleep(0.01)
        return "• Плани на тиждень"


@pytest.fixture
async def app(tmp_path: Path):
    store = DailyUsageStore(tmp_path / "usage.sqlite3")
    await store.open()
    await AccessList(store.connection, "").setup()
    session = RecordingSession()
    bot = Bot("123:TEST", session=session)

    def build(transcriber: FakeTranscriber, *, code: str = "") -> Dispatcher:
        dispatcher = Dispatcher(
            transcriber=transcriber,
            gate=TranscriptionGate(store, GateLimits()),
            summaries=SummaryStore(),
            temp_dir=tmp_path,
            access=AccessList(store.connection, code),
        )
        dispatcher.include_router(create_router())
        return dispatcher

    yield bot, session, build
    await store.close()


def _voice_update(message_id: int = 7, **extra: Any) -> Update:
    voice = Voice(file_id="voice-file", file_unique_id="v", duration=3, mime_type="audio/ogg", file_size=1000)
    message = Message(message_id=message_id, date=NOW, chat=CHAT, from_user=USER, voice=voice, **extra)
    return Update(update_id=message_id, message=message)


async def test_voice_in_group_gets_single_status_replaced_by_transcript(app, tmp_path: Path) -> None:
    bot, session, build = app
    transcriber = FakeTranscriber(LONG_TEXT.strip())
    await build(transcriber).feed_update(bot, _voice_update())

    sent = session.of_type(SendMessage)
    assert len(sent) == 1
    assert sent[0].text == texts.PROCESSING
    assert sent[0].reply_parameters.message_id == 7
    edited = session.of_type(EditMessageText)
    assert edited[-1].text == render_variant(ModelTranscript("whisper-large-v3", LONG_TEXT.strip()))
    button = edited[-1].reply_markup.inline_keyboard[0][0]
    assert button.text == texts.SUMMARY_BUTTON
    assert not transcriber.seen_paths[0].exists()
    assert list(tmp_path.glob("voice-*")) == []


async def test_long_transcript_stays_in_one_message(app) -> None:
    bot, session, build = app
    text = ("абвг " * 900).strip() + "\n<кінець>"
    transcriber = FakeTranscriber(text)
    dispatcher = build(transcriber)
    await dispatcher.feed_update(bot, _voice_update())

    assert [message for message in session.of_type(SendMessage) if message.text != texts.PROCESSING] == []
    edited = session.of_type(EditMessageText)[-1]
    assert edited.text is None
    assert edited.rich_message is not None and edited.rich_message.html is not None
    assert "абвг" in edited.rich_message.html
    assert "&lt;кінець&gt;" in edited.rich_message.html
    assert "<br>" in edited.rich_message.html
    assert edited.reply_markup.inline_keyboard[0][0].text == texts.SUMMARY_BUTTON

    shown = Message(message_id=edited.message_id, date=NOW, chat=CHAT, text="x")
    data = SummaryCallback(action="summary").pack()
    query = CallbackQuery(id="200", from_user=USER, chat_instance="c", message=shown, data=data)
    await dispatcher.feed_update(bot, Update(update_id=200, callback_query=query))

    summary = session.of_type(EditMessageText)[-1]
    assert summary.message_id == edited.message_id
    assert summary.text == "• Плани на тиждень"
    assert summary.reply_markup.inline_keyboard[0][0].text == texts.FULL_TEXT_BUTTON
    assert session.of_type(DeleteMessage) == []

    full = Message(message_id=edited.message_id, date=NOW, chat=CHAT, text=summary.text)
    restore = SummaryCallback(action="full").pack()
    restore_query = CallbackQuery(id="201", from_user=USER, chat_instance="c", message=full, data=restore)
    await dispatcher.feed_update(bot, Update(update_id=201, callback_query=restore_query))
    restored = session.of_type(EditMessageText)[-1]
    assert restored.rich_message is not None and "абвг" in (restored.rich_message.html or "")
    assert restored.reply_markup.inline_keyboard[0][0].text == texts.SUMMARY_BUTTON
    assert [message for message in session.of_type(SendMessage) if message.text != texts.PROCESSING] == []


async def test_each_model_arrives_as_its_own_message(app) -> None:
    bot, session, build = app

    class Several(FakeTranscriber):
        async def transcribe_all(
            self, path: Path, mime: str, is_video: bool, on_model=None, on_variant=None
        ) -> list[ModelTranscript]:
            assert path.exists()
            self.seen_paths.append(path)
            return [
                ModelTranscript("whisper-large-v3", "перший варіант"),
                ModelTranscript("gemini-3.5-flash", "другий варіант"),
                ModelTranscript("gemini-3.8-flash", error="ліміт"),
            ]

    await build(Several()).feed_update(bot, _voice_update())
    texts_sent = [message.text for message in session.of_type(EditMessageText)]
    texts_sent += [message.text for message in session.of_type(SendMessage) if message.text != texts.PROCESSING]
    assert texts_sent[-3:] == [
        render_variant(ModelTranscript("whisper-large-v3", "перший варіант")),
        render_variant(ModelTranscript("gemini-3.5-flash", "другий варіант")),
        render_variant(ModelTranscript("gemini-3.8-flash", error="ліміт")),
    ]


async def test_finished_model_stays_while_the_next_one_runs(app) -> None:
    bot, session, build = app

    class Streaming(FakeTranscriber):
        async def transcribe_all(
            self, path: Path, mime: str, is_video: bool, on_model=None, on_variant=None
        ) -> list[ModelTranscript]:
            await on_model("gemini-transcribe-1")
            await on_variant(ModelTranscript("gemini-transcribe-1", "перший варіант"))
            await on_model("gemini-3.8-flash")
            await on_variant(ModelTranscript("gemini-3.8-flash", "другий варіант"))
            return []

    await build(Streaming()).feed_update(bot, _voice_update())
    edits = session.of_type(EditMessageText)
    sends = session.of_type(SendMessage)
    first = render_variant(ModelTranscript("gemini-transcribe-1", "перший варіант"))
    second = render_variant(ModelTranscript("gemini-3.8-flash", "другий варіант"))
    assert [item.text for item in edits] == ["⏳ gemini-transcribe-1", first, second]
    assert [item.text for item in sends] == [texts.PROCESSING, "⏳ gemini-3.8-flash"]
    assert edits[0].message_id == edits[1].message_id == session.outgoing_ids[0]
    assert edits[2].message_id == session.outgoing_ids[1]


async def test_short_transcript_has_no_summary_button(app) -> None:
    bot, session, build = app
    await build(FakeTranscriber("Коротко")).feed_update(bot, _voice_update())
    assert session.of_type(EditMessageText)[-1].reply_markup is None


async def test_errors_and_empty_speech(app) -> None:
    bot, session, build = app
    await build(FakeTranscriber(error=texts.QUOTA_EXHAUSTED)).feed_update(bot, _voice_update(1))
    assert session.of_type(EditMessageText)[-1].text == f"⚠️ {texts.QUOTA_EXHAUSTED}"
    await build(FakeTranscriber("")).feed_update(bot, _voice_update(2))
    assert session.of_type(EditMessageText)[-1].text == render_variant(ModelTranscript("whisper-large-v3"))


async def test_disappearing_messages_are_ignored(app) -> None:
    bot, session, build = app
    await build(FakeTranscriber()).feed_update(bot, _voice_update(9, ephemeral_message_id=5))
    assert session.requests == []


async def test_summary_toggle_and_repeat_press_ignored_while_loading(app) -> None:
    bot, session, build = app
    transcriber = FakeTranscriber(LONG_TEXT.strip())
    dispatcher = build(transcriber)
    await dispatcher.feed_update(bot, _voice_update())
    bot_message_id = session.of_type(EditMessageText)[-1].message_id
    shown = Message(message_id=bot_message_id, date=NOW, chat=CHAT, text=LONG_TEXT.strip())

    def press(action: str, update_id: int) -> Update:
        data = SummaryCallback(action=action).pack()
        query = CallbackQuery(id=str(update_id), from_user=USER, chat_instance="c", message=shown, data=data)
        return Update(update_id=update_id, callback_query=query)

    await asyncio.gather(
        dispatcher.feed_update(bot, press("summary", 100)), dispatcher.feed_update(bot, press("summary", 101))
    )
    assert transcriber.summary_calls == 1
    answers = [answer.text for answer in session.of_type(AnswerCallbackQuery)]
    assert answers.count(texts.SUMMARY_LOADING) == 2
    summary_edit = session.of_type(EditMessageText)[-1]
    assert summary_edit.text == "• Плани на тиждень"
    assert summary_edit.reply_markup.inline_keyboard[0][0].text == texts.FULL_TEXT_BUTTON

    await dispatcher.feed_update(bot, press("full", 102))
    assert session.of_type(EditMessageText)[-1].text == render_variant(
        ModelTranscript("whisper-large-v3", LONG_TEXT.strip())
    )
    await dispatcher.feed_update(bot, press("summary", 103))
    assert session.of_type(EditMessageText)[-1].text == "• Плани на тиждень"
    assert transcriber.summary_calls == 1


async def test_other_content_in_group_is_silent_but_private_gets_hint(app) -> None:
    bot, session, build = app
    dispatcher = build(FakeTranscriber())
    await dispatcher.feed_update(
        bot, Update(update_id=1, message=Message(message_id=1, date=NOW, chat=CHAT, from_user=USER, text="hi"))
    )
    assert session.requests == []
    private = Chat(id=42, type="private")
    await dispatcher.feed_update(
        bot, Update(update_id=2, message=Message(message_id=2, date=NOW, chat=private, from_user=USER, text="hi"))
    )
    assert session.of_type(SendMessage)[-1].text == texts.UNSUPPORTED_MEDIA


@needs_ffmpeg
async def test_round_video_audio_is_extracted_and_sent_as_voice(app, make_round_video) -> None:
    bot, session, build = app
    session.file_bytes = make_round_video("source.mp4").read_bytes()
    transcriber = FakeTranscriber("Текст з кружечка")
    note = VideoNote(file_id="note", file_unique_id="n", length=240, duration=1, file_size=len(session.file_bytes))
    message = Message(message_id=11, date=NOW, chat=CHAT, from_user=USER, video_note=note)
    await build(transcriber).feed_update(bot, Update(update_id=11, message=message))

    assert session.of_type(EditMessageText)[-1].text == render_variant(
        ModelTranscript("whisper-large-v3", "Текст з кружечка")
    )
    assert transcriber.seen_paths[0].suffix == ".ogg"
    assert not transcriber.seen_paths[0].exists()


async def test_invite_link_is_required_when_a_code_is_set(app) -> None:
    bot, session, build = app
    transcriber = FakeTranscriber("Привіт")
    dispatcher = build(transcriber, code="door-key")
    private = Chat(id=USER.id, type="private")

    def text_update(update_id: int, text: str) -> Update:
        message = Message(message_id=update_id, date=NOW, chat=private, from_user=USER, text=text)
        return Update(update_id=update_id, message=message)

    def voice_update(update_id: int) -> Update:
        voice = Voice(file_id="voice-file", file_unique_id="v", duration=3, mime_type="audio/ogg", file_size=1000)
        message = Message(message_id=update_id, date=NOW, chat=private, from_user=USER, voice=voice)
        return Update(update_id=update_id, message=message)

    await dispatcher.feed_update(bot, text_update(1, "/start"))
    assert session.of_type(SendMessage)[-1].text == texts.NO_ACCESS
    await dispatcher.feed_update(bot, voice_update(2))
    assert session.of_type(SendMessage)[-1].text == texts.NO_ACCESS
    assert transcriber.seen_paths == []

    sent = len(session.of_type(SendMessage))
    await dispatcher.feed_update(bot, _voice_update(3))
    assert len(session.of_type(SendMessage)) == sent

    await dispatcher.feed_update(bot, text_update(4, "/start wrong"))
    assert session.of_type(SendMessage)[-1].text == texts.NO_ACCESS
    await dispatcher.feed_update(bot, text_update(5, "/start door-key"))
    assert session.of_type(SendMessage)[-1].text == texts.START
    await dispatcher.feed_update(bot, voice_update(6))
    assert session.of_type(EditMessageText)[-1].text == render_variant(ModelTranscript("whisper-large-v3", "Привіт"))
