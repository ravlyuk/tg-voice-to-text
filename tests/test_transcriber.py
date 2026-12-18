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
from voice_bot.transcriber import (
    COMPARE_GEMINI_AUDIO,
    COMPARE_GEMINI_VIDEO,
    ModelTranscript,
    Transcriber,
    build_gemini_transcription_request,
)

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


def _multipart_fields(request: httpx.Request) -> dict[str, str]:
    body = request.content.decode("latin-1")
    fields: dict[str, str] = {}
    for part in body.split("--")[1:]:
        if 'name="' not in part:
            continue
        name = part.split('name="', 1)[1].split('"', 1)[0]
        value = part.split("\r\n\r\n", 1)[1].rsplit("\r\n", 1)[0] if "\r\n\r\n" in part else ""
        fields[name] = value.encode("latin-1").decode("utf-8", errors="replace")
    return fields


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
async def test_groq_first_with_expected_multipart(audio_file: Path) -> None:
    route = respx.post(f"{GROQ_BASE_URL}/audio/transcriptions").respond(
        200, json={"text": "  Привіт, як справи?  ", "language": "ukrainian"}
    )
    async with httpx.AsyncClient() as http:
        text = await _transcriber(http).transcribe(audio_file, "audio/ogg", is_video=False)
    assert text == "Привіт, як справи?"
    request = route.calls.last.request
    assert request.headers["Authorization"] == "Bearer groq-key"
    fields = _multipart_fields(request)
    assert fields["model"] == "whisper-large-v3"
    assert fields["response_format"] == "verbose_json"
    assert fields["temperature"] == "0"
    assert "language" not in fields
    assert 'filename="voice.ogg"' in request.content.decode("latin-1")


@respx.mock
async def test_groq_english_decode_is_retried_in_ukrainian(audio_file: Path) -> None:
    responses = [
        httpx.Response(200, json={"text": "Privet, yak spravy, shcho robysh", "language": "english"}),
        httpx.Response(200, json={"text": "Привіт, як справи, що робиш", "language": "uk"}),
    ]
    route = respx.post(f"{GROQ_BASE_URL}/audio/transcriptions").mock(side_effect=responses)
    async with httpx.AsyncClient() as http:
        text = await _transcriber(http).transcribe(audio_file, "audio/ogg", is_video=False)
    assert text == "Привіт, як справи, що робиш"
    retry_fields = _multipart_fields(route.calls[1].request)
    assert retry_fields["language"] == "uk"
    assert retry_fields["prompt"] == "Дослівна розшифровка мовою мовлення, без перекладу."
    assert retry_fields["model"] == "whisper-large-v3"


@respx.mock
async def test_groq_keeps_first_latin_text_when_retries_stay_latin(audio_file: Path) -> None:
    english = {"text": "This is a real English voice message", "language": "english"}
    route = respx.post(f"{GROQ_BASE_URL}/audio/transcriptions").respond(200, json=english)
    async with httpx.AsyncClient() as http:
        text = await _transcriber(http).transcribe(audio_file, "audio/ogg", is_video=False)
    assert text == english["text"]
    assert [_multipart_fields(call.request).get("language") for call in route.calls] == [None, "uk", "ru"]


@respx.mock
async def test_groq_quota_falls_back_to_gemini_transcribe_and_deletes_file(audio_file: Path) -> None:
    groq = respx.post(f"{GROQ_BASE_URL}/audio/transcriptions").respond(
        429, headers={"retry-after": "30"}, json={"error": {"message": "rate limit"}}
    )
    delete = _mock_gemini_files(respx.mock)
    generate = respx.post(f"{GEMINI_BASE_URL}/v1beta/models/gemini-transcribe-1:generateContent").respond(
        200, json={"candidates": [{"content": {"parts": [{"audioTranscription": {"text": "Ну е-е привіт"}}]}}]}
    )
    cooldowns = ModelCooldowns()
    async with httpx.AsyncClient() as http:
        transcriber = Transcriber(GroqClient("groq-key", http), GeminiClient("gemini-key", http), cooldowns)
        text = await transcriber.transcribe(audio_file, "audio/ogg", is_video=False)
    assert text == "Ну е-е привіт"
    assert groq.call_count == 2  # both whisper models tried
    assert cooldowns.is_cooling_down("whisper-large-v3") and cooldowns.is_cooling_down("whisper-large-v3-turbo")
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
    flash = respx.post(f"{GEMINI_BASE_URL}/v1beta/models/gemini-3.5-flash:generateContent").respond(
        200, json=_gemini_text("Добрий день")
    )
    async with httpx.AsyncClient() as http:
        text = await _transcriber(http, groq=False).transcribe(audio_file, "audio/ogg", is_video=False)
    assert text == "Добрий день"
    parts = json.loads(flash.calls.last.request.content)["contents"][0]["parts"]
    assert "verbatim" in parts[0]["text"] and "this audio" in parts[0]["text"]
    assert parts[1]["fileData"]["mimeType"] == "audio/ogg"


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
    assert error.value.message == texts.FILE_TOO_LARGE_25MB_NO_GEMINI


async def test_no_keys_means_unavailable(audio_file: Path) -> None:
    async with httpx.AsyncClient() as http:
        with pytest.raises(UserFacingError) as error:
            await _transcriber(http, groq=False, gemini=False).transcribe(audio_file, "audio/ogg", is_video=False)
    assert error.value.message == texts.UNAVAILABLE


@respx.mock
async def test_all_quota_exhausted_message(audio_file: Path) -> None:
    respx.post(f"{GROQ_BASE_URL}/audio/transcriptions").respond(429, json={})
    async with httpx.AsyncClient() as http:
        transcriber = _transcriber(http, gemini=False)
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
        summary = await _transcriber(http).summarize("довгий текст")
    assert summary == "• перше\n• друге"
    body = json.loads(groq.calls.last.request.content)
    assert body["model"] == "openai/gpt-oss-120b"
    assert body["reasoning_effort"] == "low"
    assert body["messages"][0]["content"].endswith("Transcript:\nдовгий текст")


@respx.mock
async def test_compare_runs_every_gemini_model_and_skips_whisper(audio_file: Path) -> None:
    whisper = respx.post(f"{GROQ_BASE_URL}/audio/transcriptions").respond(
        200, json={"text": "Це не має піти", "language": "uk"}
    )
    delete = _mock_gemini_files(respx.mock)
    routes = {
        model: respx.post(f"{GEMINI_BASE_URL}/v1beta/models/{model}:generateContent").respond(
            200, json=_gemini_text(f"текст {model}")
        )
        for model in COMPARE_GEMINI_AUDIO
    }
    seen: list[str] = []

    async def on_variant(variant: ModelTranscript) -> None:
        seen.append(variant.model)

    async with httpx.AsyncClient() as http:
        variants = await _transcriber(http).transcribe_all(
            audio_file, "audio/ogg", is_video=False, on_variant=on_variant
        )
    assert [variant.model for variant in variants] == list(COMPARE_GEMINI_AUDIO)
    assert [variant.text for variant in variants] == [f"текст {model}" for model in COMPARE_GEMINI_AUDIO]
    assert seen == list(COMPARE_GEMINI_AUDIO)
    assert not whisper.called
    assert delete.called
    slow = json.loads(routes["gemini-3.8-flash"].calls.last.request.content)
    assert slow["generationConfig"]["thinkingConfig"]["thinkingLevel"] == "LOW"


@respx.mock
async def test_compare_does_not_send_video_to_audio_transcribe_models(tmp_path: Path) -> None:
    video = tmp_path / "round.mp4"
    video.write_bytes(b"\0" * 50)
    whisper = respx.post(f"{GROQ_BASE_URL}/audio/transcriptions").respond(
        200, json={"text": "Текст із відео", "language": "uk"}
    )
    _mock_gemini_files(respx.mock)
    for model in COMPARE_GEMINI_VIDEO:
        respx.post(f"{GEMINI_BASE_URL}/v1beta/models/{model}:generateContent").respond(200, json=_gemini_text(model))
    blocked = respx.post(url__regex=r".*gemini-transcribe.*generateContent$")
    async with httpx.AsyncClient() as http:
        variants = await _transcriber(http).transcribe_all(video, "video/mp4", is_video=True)
    assert [variant.model for variant in variants] == list(COMPARE_GEMINI_VIDEO)
    assert not blocked.called
    assert not whisper.called
