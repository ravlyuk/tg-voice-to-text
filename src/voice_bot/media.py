import asyncio
import enum
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

VIDEO_MP4 = "video/mp4"
AUDIO_OGG = "audio/ogg"

_AUDIO_MIME_ALIASES: dict[str, str] = {
    "audio/mp4": "audio/m4a",
    "audio/x-m4a": "audio/m4a",
    "audio/m4a": "audio/m4a",
    "audio/x-wav": "audio/wav",
    "audio/wave": "audio/wav",
    "audio/wav": "audio/wav",
    "audio/x-flac": "audio/flac",
    "audio/flac": "audio/flac",
    "audio/mp3": "audio/mpeg",
    "audio/x-mp3": "audio/mpeg",
    "audio/mpeg3": "audio/mpeg",
    "audio/x-mpeg": "audio/mpeg",
    "audio/mpeg": "audio/mpeg",
    "audio/aac": "audio/aac",
    "audio/aiff": "audio/aiff",
    "audio/opus": "audio/opus",
    "audio/webm": "audio/webm",
    "audio/ogg": "audio/ogg",
}

_GROQ_FILE_NAMES: dict[str, str] = {
    "video/mp4": "video.mp4",
    "audio/m4a": "audio.m4a",
    "audio/mpeg": "audio.mp3",
    "audio/wav": "audio.wav",
    "audio/flac": "audio.flac",
    "audio/webm": "audio.webm",
}

_FFMPEG_TIMEOUT_S = 60


def normalize_audio_mime(raw_mime: str | None) -> str:
    """Telegram reports the real container of a voice (usually ogg); providers decode by the declared type."""
    mime = (raw_mime or "").split(";", 1)[0].strip().lower()
    return _AUDIO_MIME_ALIASES.get(mime, AUDIO_OGG)


def groq_file_name(mime: str) -> str:
    return _GROQ_FILE_NAMES.get(mime, "voice.ogg")


class ExtractionStatus(enum.Enum):
    OK = "ok"
    NO_AUDIO = "no_audio"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class ExtractionResult:
    status: ExtractionStatus
    path: Path | None = None
    mime: str | None = None


def is_ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


async def _run(*command: str) -> tuple[int, str]:
    process = await asyncio.create_subprocess_exec(
        *command,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=_FFMPEG_TIMEOUT_S)
    except TimeoutError:
        process.kill()
        await process.wait()
        return -1, "timeout"
    output = stdout.decode(errors="replace") if process.returncode == 0 else stderr.decode(errors="replace")
    return process.returncode or 0, output


async def _has_audio_stream(video_path: Path) -> bool | None:
    """True/False when ffprobe answers, None when the container could not be probed."""
    code, output = await _run(
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a",
        "-show_entries",
        "stream=index",
        "-of",
        "csv=p=0",
        str(video_path),
    )
    if code != 0:
        return None
    return bool(output.strip())


async def extract_audio(video_path: Path) -> ExtractionResult:
    """Pull the sound track of a round video into ogg/opus (or m4a as a fallback) for audio-only models."""
    if not is_ffmpeg_available():
        logger.warning("ffmpeg/ffprobe not found, sending round video as is")
        return ExtractionResult(ExtractionStatus.FAILED)

    has_audio = await _has_audio_stream(video_path)
    if has_audio is False:
        return ExtractionResult(ExtractionStatus.NO_AUDIO)

    attempts = (
        (video_path.with_suffix(".ogg"), AUDIO_OGG, ("-c:a", "libopus", "-b:a", "48k", "-ac", "1")),
        (video_path.with_suffix(".m4a"), "audio/m4a", ("-c:a", "copy")),
    )
    for target, mime, codec_args in attempts:
        code, _ = await _run(
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-i",
            str(video_path),
            "-map",
            "0:a:0",
            "-vn",
            *codec_args,
            str(target),
        )
        if code == 0 and target.exists() and target.stat().st_size > 0:
            return ExtractionResult(ExtractionStatus.OK, target, mime)
        logger.warning("ffmpeg extraction to %s failed code=%s", target.suffix, code)
        target.unlink(missing_ok=True)
    return ExtractionResult(ExtractionStatus.FAILED)
