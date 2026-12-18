import asyncio
import logging

import httpx
from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.exceptions import TelegramAPIError
from aiogram.types import BotCommand

from voice_bot.access import AccessList
from voice_bot.config import Settings
from voice_bot.handlers import create_router
from voice_bot.limits import DailyUsageStore, GateLimits, TranscriptionGate
from voice_bot.logging_setup import configure_logging
from voice_bot.media import is_ffmpeg_available
from voice_bot.model_chain import ModelCooldowns
from voice_bot.providers import HTTP_TIMEOUT
from voice_bot.providers.gemini import GeminiClient
from voice_bot.providers.groq import GroqClient
from voice_bot.summaries import SummaryStore
from voice_bot.transcriber import Transcriber

logger = logging.getLogger("voice_bot")


async def _configure_bot(bot: Bot) -> None:
    """Voices in groups arrive only with privacy mode off; Bot API 10.5 lets the bot switch it itself."""
    try:
        # Allow Groups stays as set in BotFather. Privacy mode stays off so group voices still arrive.
        await bot.set_my_settings(can_read_all_group_messages=True, callback_query_mode="default")
        await bot.set_my_commands([BotCommand(command="start", description="Як користуватися ботом")])
    except TelegramAPIError as error:
        logger.warning("bot settings update failed error=%s", type(error).__name__)


async def run(settings: Settings) -> None:
    if not is_ffmpeg_available():
        logger.warning("ffmpeg not found: round videos will be sent to video models without audio extraction")
    if not (settings.has_groq or settings.has_gemini):
        logger.warning("no GROQ_API_KEY or GEMINI_API_KEY: recognition is unavailable")
    logger.info(
        "providers groq=%s gemini=%s access=%s",
        settings.has_groq,
        settings.has_gemini,
        "invite" if settings.access_code.get_secret_value() else "open",
    )

    store = DailyUsageStore(settings.database_path)
    await store.open()
    access = AccessList(store.connection, settings.access_code.get_secret_value())
    await access.setup()
    if settings.temp_dir is not None:
        settings.temp_dir.mkdir(parents=True, exist_ok=True)

    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as http:
        transcriber = Transcriber(
            groq=GroqClient(settings.groq_api_key.get_secret_value(), http) if settings.has_groq else None,
            gemini=GeminiClient(settings.gemini_api_key.get_secret_value(), http) if settings.has_gemini else None,
            cooldowns=ModelCooldowns(),
        )
        gate = TranscriptionGate(
            store,
            GateLimits(
                max_concurrent_per_user=settings.max_concurrent_per_user,
                max_pending_per_user=settings.max_pending_per_user,
                max_daily_per_user=settings.max_daily_per_user,
                max_concurrent_global=settings.max_concurrent_global,
                max_queued_global=settings.max_queued_global,
            ),
        )
        bot = Bot(
            settings.telegram_bot_token.get_secret_value(),
            default=DefaultBotProperties(link_preview_is_disabled=True),
        )
        dispatcher = Dispatcher(
            transcriber=transcriber,
            gate=gate,
            summaries=SummaryStore(),
            temp_dir=settings.temp_dir,
            access=access,
        )
        dispatcher.include_router(create_router())
        try:
            await _configure_bot(bot)
            await dispatcher.start_polling(bot, allowed_updates=["message", "callback_query"], handle_as_tasks=True)
        finally:
            await bot.session.close()
            await store.close()


def main() -> None:
    settings = Settings()  # type: ignore[call-arg]
    configure_logging(settings.log_level, settings.secrets)
    asyncio.run(run(settings))


if __name__ == "__main__":
    main()
