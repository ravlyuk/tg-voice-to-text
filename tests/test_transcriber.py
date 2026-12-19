import json
from pathlib import Path

import httpx
import pytest
import respx

from voice_bot import texts
from voice_bot.errors import UserFacingError
from voice_bot.model_chain import ModelCooldowns
from voice_bot.providers.gemini import GEMINI_BASE_URL, GeminiClient
from voice_bot.providers.groq import GROQ_BASE_URL, GroqClient
from voice_bot.transcriber import GEMINI_AUDIO_MODELS, Transcriber, build_gemini_transcription_request

UPLOAD_URL = "https://upload.example/session/1"


@pytest.fixture
def audio_file(tmp_path: Path) -> Path:
    path = tmp_path / "voice.ogg"
    path.write_bytes(b"OggS" + b"\0" * 1000)
    return path


def _transcriber(http: httpx.AsyncClient, *, groq: bool = True, gemini: bool = True) -> Transcriber:
    return Transcriber(
        groq=GroqClient("groq-key", http) if groq else None,
        gemini=GeminiClient("gemini-key", http) if gemini else None,
        cooldowns=ModelCooldowns(),
    )


def _mock_gemini_files(router: respx.Router) -> respx.Route:
    router.post(f"{GEMINI_BASE_URL}/upload/v1beta/files").respond(200, headers={"X-Goog-Upload-URL": UPLOAD_URL})
    router.post(UPLOAD_URL).respond(
        200, json={"file": {"name": "files/abc", "uri": "https://files/abc", "state": "PROCESSING"}}
    )
    router.get(f"{GEMINI_BASE_URL}/v1beta/files/abc").respond(200, json={"state": "ACTIVE"})
    return router.delete(f"{GEMINI_BASE_URL}/v1beta/files/abc").respond(200, json={})


def _gemini_text(text: str) -> dict:
    return {"candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}]}


@respx.mock
async def test_first_gemini_model_wins_and_later_models_are_not_called(audio_file: Path) -> None:
    whisper = respx.post(f"{GROQ_BASE_URL}/audio/transcriptions").respond(
        200, json={"text": "Це не має піти", "language": "uk"}
    )
    delete = _mock_gemini_files(respx.mock)
    generate = respx.post(f"{GEMINI_BASE_URL}/v1beta/models/gemini-transcribe-1:generateContent").respond(
        200, json={"candidates": [{"content": {"parts": [{"audioTranscription": {"text": "Ну е-е привіт"}}]}}]}
    )
    later = respx.post(url__regex=r".*gemini-3\..*generateContent$")
    async with httpx.AsyncClient() as http:
        text = await _transcriber(http).transcribe(audio_file, "audio/ogg", is_video=False)
    assert text == "Ну е-е привіт"
    assert not whisper.called
    assert not later.called
    assert delete.called
    body = json.loads(generate.calls.last.request.content)
    assert generate.calls.last.request.headers["x-goog-api-key"] == "gemini-key"
    assert body == {
        "contents": [{"parts": [{"fileData": {"fileUri": "https://files/abc", "mimeType": "audio/ogg"}}]}],
        "generationConfig": {"audioTranscriptionConfig": {"languageCodes": ["uk", "ru", "en"]}},
    }


@respx.mock
async def test_gemini_model_chain_and_error_stop(audio_file: Path) -> None:
    _mock_gemini_files(respx.mock)
    quota = {"error": {"status": "RESOURCE_EXHAUSTED", "details": [{"retryDelay": "12s"}]}}
    respx.post(f"{GEMINI_BASE_URL}/v1beta/models/gemini-transcribe-1:generateContent").respond(429, json=quota)
    respx.post(f"{GEMINI_BASE_URL}/v1beta/models/gemini-3.5-transcribe:generateContent").respond(503, json={})
    respx.post(f"{GEMINI_BASE_URL}/v1beta/models/gemini-3.5-flash:generateContent").respond(503, json={})
    last = respx.post(f"{GEMINI_BASE_URL}/v1beta/models/gemini-3.8-flash:generateContent").respond(
        200, json=_gemini_text("Добрий день")
    )
    async with httpx.AsyncClient() as http:
        text = await _transcriber(http, groq=False).transcribe(audio_file, "audio/ogg", is_video=False)
    assert text == "Добрий день"
    body = json.loads(last.calls.last.request.content)
    parts = body["contents"][0]["parts"]
    assert "verbatim" in parts[0]["text"] and "this audio" in parts[0]["text"]
    assert parts[1]["fileData"]["mimeType"] == "audio/ogg"
    assert body["generationConfig"]["thinkingConfig"]["thinkingLevel"] == "LOW"
    assert GEMINI_AUDIO_MODELS == (
        "gemini-transcribe-1",
        "gemini-3.5-transcribe",
        "gemini-3.5-flash",
        "gemini-3.8-flash",
    )


@respx.mock
async def test_other_error_is_shown_and_next_model_not_tried(audio_file: Path) -> None:
    delete = _mock_gemini_files(respx.mock)
    respx.post(f"{GEMINI_BASE_URL}/v1beta/models/gemini-transcribe-1:generateContent").respond(
        400, json={"error": {"message": "Unsupported audio"}}
    )
    next_model = respx.post(f"{GEMINI_BASE_URL}/v1beta/models/gemini-3.5-transcribe:generateContent")
    async with httpx.AsyncClient() as http:
        with pytest.raises(UserFacingError) as error:
            await _transcriber(http, groq=False).transcribe(audio_file, "audio/ogg", is_video=False)
    assert error.value.message == "Gemini: Unsupported audio"
    assert not next_model.called
    assert delete.called


@respx.mock
async def test_round_video_fallback_uses_video_models_only(tmp_path: Path) -> None:
    video = tmp_path / "round.mp4"
    video.write_bytes(b"\0" * 100)
    _mock_gemini_files(respx.mock)
    transcribe_model = respx.post(f"{GEMINI_BASE_URL}/v1beta/models/gemini-transcribe-1:generateContent")
    flash = respx.post(f"{GEMINI_BASE_URL}/v1beta/models/gemini-3.5-flash:generateContent").respond(
        200, json=_gemini_text("Текст з кружечка")
    )
    async with httpx.AsyncClient() as http:
        text = await _transcriber(http, groq=False).transcribe(video, "video/mp4", is_video=True)
    assert text == "Текст з кружечка"
    assert not transcribe_model.called
    parts = json.loads(flash.calls.last.request.content)["contents"][0]["parts"]
    assert "this video" in parts[0]["text"]
    assert parts[1]["fileData"]["mimeType"] == "video/mp4"


def test_video_is_never_sent_to_transcribe_models() -> None:
    with pytest.raises(ValueError):
        build_gemini_transcription_request("gemini-transcribe-1", "uri", "video/mp4", is_video=True)


def test_gemini_38_flash_transcribes_with_low_thinking() -> None:
    request = build_gemini_transcription_request("gemini-3.8-flash", "uri", "audio/ogg", is_video=False)
    assert request["generationConfig"]["thinkingConfig"]["thinkingLevel"] == "LOW"
    earlier = build_gemini_transcription_request("gemini-3.5-flash", "uri", "audio/ogg", is_video=False)
    assert "generationConfig" not in earlier


async def test_large_file_without_gemini(tmp_path: Path) -> None:
    big = tmp_path / "big.ogg"
    with big.open("wb") as stream:
        stream.truncate(26 * 1024 * 1024)
    async with httpx.AsyncClient() as http:
        with pytest.raises(UserFacingError) as error:
            await _transcriber(http, gemini=False).transcribe(big, "audio/ogg", is_video=False)
    assert error.value.message == texts.UNAVAILABLE


async def test_no_keys_means_unavailable(audio_file: Path) -> None:
    async with httpx.AsyncClient() as http:
        with pytest.raises(UserFacingError) as error:
            await _transcriber(http, groq=False, gemini=False).transcribe(audio_file, "audio/ogg", is_video=False)
    assert error.value.message == texts.UNAVAILABLE


@respx.mock
async def test_all_quota_exhausted_message(audio_file: Path) -> None:
    _mock_gemini_files(respx.mock)
    for model in GEMINI_AUDIO_MODELS:
        respx.post(f"{GEMINI_BASE_URL}/v1beta/models/{model}:generateContent").respond(429, json={})
    async with httpx.AsyncClient() as http:
        transcriber = _transcriber(http, groq=False)
        with pytest.raises(UserFacingError) as first:
            await transcriber.transcribe(audio_file, "audio/ogg", is_video=False)
        with pytest.raises(UserFacingError) as second:
            await transcriber.transcribe(audio_file, "audio/ogg", is_video=False)
    assert first.value.message == second.value.message == texts.QUOTA_EXHAUSTED


@respx.mock
async def test_summary_groq_then_gemini_with_bullets() -> None:
    groq = respx.post(f"{GROQ_BASE_URL}/chat/completions").respond(500, json={"error": {"message": "boom"}})
    respx.post(f"{GEMINI_BASE_URL}/v1beta/models/gemini-3.5-flash:generateContent").respond(
        200, json=_gemini_text("- перше\n* друге")
    )
    async with httpx.AsyncClient() as http:
        summaries = await _transcriber(http).summarize_each("довгий текст")
    assert summaries[0].label == "openai/gpt-oss-120b"
    assert summaries[0].error
    assert summaries[1].label == "gemini-3.5-flash"
    assert summaries[1].text == "• перше\n• друге"
    body = json.loads(groq.calls.last.request.content)
    assert body["model"] == "openai/gpt-oss-120b"
    assert body["reasoning_effort"] == "low"
    assert body["messages"][0]["content"].endswith("Transcript:\nдовгий текст")
