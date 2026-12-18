import json
import logging

import pytest

from voice_bot import texts
from voice_bot.errors import ApiError, describe_api_error
from voice_bot.logging_setup import SecretRedactingFilter
from voice_bot.media import groq_file_name, normalize_audio_mime
from voice_bot.providers.gemini import extract_text
from voice_bot.text_utils import (
    cyrillic_ratio,
    format_summary,
    is_suspiciously_english,
    normalize_bullets,
    split_for_telegram,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Hello there, how are you doing today?", True),
        ("Short ok", False),  # fewer than 12 letters: leave as is
        ("Привіт, як справи сьогодні у тебе?", False),
        ("Привіт hello world and some more english words", True),  # >= 80% latin
        ("Zażółć gęślą jaźń i jeszcze trochę", True),  # Latin with diacritics is still Latin
    ],
)
def test_is_suspiciously_english(text: str, expected: bool) -> None:
    assert is_suspiciously_english(text) is expected


def test_cyrillic_ratio_counts_letters_only() -> None:
    assert cyrillic_ratio("Привіт, 123!!!") == 1.0
    assert cyrillic_ratio("ab вг") == 0.5
    assert cyrillic_ratio("123") == 0.0


def test_normalize_bullets() -> None:
    assert normalize_bullets("- one\n  * two\n1. three\nthree - four") == "• one\n• two\n• three\nthree - four"


def test_format_summary_reads_as_a_lead_and_points() -> None:
    paragraph = (
        "Людина розповідає про роботу в іншому місті і про те, як вирішила переїхати. "
        "Зарплата там стабільна, і її це влаштовує. Квартиру доведеться оплачувати самій. "
        "Дівчина обіцяє допомогти з косою, коли та підросте."
    )
    formatted = format_summary(paragraph)
    assert formatted.startswith("Людина розповідає про роботу в іншому місті і про те, як вирішила переїхати.")
    assert formatted.count("• ") == 3
    wrapped = format_summary("<think>draft</think>\n```\nВижимка:\n- перше\n* друге\n```")
    assert wrapped == "• перше\n• друге"


def test_split_for_telegram_keeps_words() -> None:
    text = ("слово " * 2000).strip()
    chunks = split_for_telegram(text, limit=4096)
    assert all(len(chunk) <= 4096 for chunk in chunks)
    assert " ".join(chunks) == text


@pytest.mark.parametrize(
    ("raw", "mime", "file_name"),
    [
        ("audio/ogg", "audio/ogg", "voice.ogg"),
        ("audio/ogg; codecs=opus", "audio/ogg", "voice.ogg"),
        ("audio/opus", "audio/opus", "voice.ogg"),
        ("audio/x-m4a", "audio/m4a", "audio.m4a"),
        ("audio/mp4", "audio/m4a", "audio.m4a"),
        ("audio/mp3", "audio/mpeg", "audio.mp3"),
        ("audio/wave", "audio/wav", "audio.wav"),
        ("audio/x-flac", "audio/flac", "audio.flac"),
        ("audio/webm", "audio/webm", "audio.webm"),
        (None, "audio/ogg", "voice.ogg"),
    ],
)
def test_mime_and_groq_file_names(raw: str | None, mime: str, file_name: str) -> None:
    assert normalize_audio_mime(raw) == mime
    assert groq_file_name(mime) == file_name


def test_groq_video_file_name() -> None:
    assert groq_file_name("video/mp4") == "video.mp4"


def test_quota_backoff_from_retry_delay_and_header() -> None:
    body = json.dumps({"error": {"status": "RESOURCE_EXHAUSTED", "details": [{"retryDelay": "12s"}]}})
    assert ApiError("Gemini", 429, body).quota_backoff_s(3600) == 12
    assert ApiError("Groq", 429, "", retry_after_s=7).quota_backoff_s(3600) == 7
    assert ApiError("Groq", 429, "").quota_backoff_s(3600) == 3600
    assert ApiError("Gemini", 400, '{"error":{"status":"RESOURCE_EXHAUSTED"}}').is_quota


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (ApiError("Groq", 401, '{"error":{"message":"Invalid API Key"}}'), "Groq: недійсний ключ API"),
        (
            ApiError("Gemini", 400, '{"error":{"message":"API key not valid. Pass a valid key"}}'),
            "Gemini: недійсний ключ API",
        ),
        (ApiError("Gemini", 429, "{}"), texts.QUOTA_EXHAUSTED),
        (ApiError("Gemini", 503, "{}"), texts.SERVICE_BUSY),
        (ApiError("Gemini", 400, '{"error":{"message":"Bad audio"}}'), "Gemini: Bad audio"),
    ],
)
def test_describe_api_error(error: ApiError, expected: str) -> None:
    assert describe_api_error(error) == expected


def test_extract_text_skips_thoughts_and_reads_transcription_parts() -> None:
    response = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": "thinking", "thought": True},
                        {"audioTranscription": {"text": " Перша частина "}},
                        {"audioTranscription": {"words": [{"word": "друга"}, {"word": "частина"}]}},
                        {"text": "третя"},
                    ]
                }
            }
        ]
    }
    assert extract_text(response) == "Перша частина друга частина третя"
    assert extract_text({"candidates": []}) == ""


def test_secret_redacting_filter() -> None:
    record = logging.LogRecord("x", logging.INFO, __file__, 1, "url=%s", ("https://api/bot123:SECRET/getFile",), None)
    SecretRedactingFilter(["123:SECRET"]).filter(record)
    assert record.getMessage() == "url=https://api/bot***/getFile"
