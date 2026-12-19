import asyncio
from pathlib import Path

import pytest

from tests.conftest import needs_ffmpeg
from voice_bot import texts
from voice_bot.limits import DAY_S, DailyUsageStore, GateLimits, Rejected, TranscriptionGate
from voice_bot.media import ExtractionStatus, extract_audio
from voice_bot.summaries import SummaryStore, can_summarize


class FakeClock:
    def __init__(self) -> None:
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
async def store(tmp_path: Path):
    clock = FakeClock()
    usage = DailyUsageStore(tmp_path / "usage.sqlite3", clock=clock)
    await usage.open()
    yield usage, clock
    await usage.close()


async def test_daily_limit_and_reset(store) -> None:
    usage, clock = store
    gate = TranscriptionGate(usage, GateLimits(max_daily_per_user=2), clock=clock)
    for _ in range(2):
        async with await gate.admit(1):
            pass
    with pytest.raises(Rejected) as rejected:
        await gate.admit(1)
    assert "2 розшифровок" in rejected.value.message
    clock.now += DAY_S
    async with await gate.admit(1):
        pass


async def test_refund_returns_daily_credit(store) -> None:
    usage, clock = store
    gate = TranscriptionGate(usage, GateLimits(max_daily_per_user=1), clock=clock)
    async with await gate.admit(7) as admission:
        await admission.refund()
        await admission.refund()
    async with await gate.admit(7):
        pass


async def test_counter_survives_restart(tmp_path: Path) -> None:
    clock = FakeClock()
    path = tmp_path / "usage.sqlite3"
    first = DailyUsageStore(path, clock=clock)
    await first.open()
    assert (await first.reserve(5, limit=3)).used == 1
    await first.close()
    second = DailyUsageStore(path, clock=clock)
    await second.open()
    reservation = await second.reserve(5, limit=3)
    await second.close()
    assert reservation.used == 2
    assert reservation.reset_at == clock.now + DAY_S


async def test_one_transcription_at_a_time_per_user_both_processed(store) -> None:
    usage, clock = store
    gate = TranscriptionGate(usage, GateLimits(), clock=clock)
    running: list[int] = []
    max_parallel = 0

    async def job() -> None:
        nonlocal max_parallel
        async with await gate.admit(1):
            running.append(1)
            max_parallel = max(max_parallel, len(running))
            await asyncio.sleep(0.01)
            running.pop()

    await asyncio.gather(job(), job())
    assert max_parallel == 1


async def test_user_queue_and_global_cap(store) -> None:
    usage, clock = store
    gate = TranscriptionGate(
        usage, GateLimits(max_pending_per_user=1, max_concurrent_global=1, max_queued_global=0), clock=clock
    )
    first = await gate.admit(1)
    with pytest.raises(Rejected) as user_busy:
        await gate.admit(1)
    assert user_busy.value.message == texts.USER_BUSY
    with pytest.raises(Rejected) as global_busy:
        await gate.admit(2)
    assert global_busy.value.message == texts.GLOBAL_BUSY
    async with first:
        pass
    async with await gate.admit(2):
        pass


def test_summary_store_keys_by_text() -> None:
    summaries = SummaryStore(capacity=2)
    key = summaries.summary_key(1, 2, "текст")
    assert key != summaries.summary_key(1, 2, "інший текст")
    summaries.start_loading(key)
    assert summaries.is_loading(key)
    summaries.finish_loading(key, ["вижимка"])
    assert not summaries.is_loading(key)
    assert summaries.summary(key) == ["вижимка"]
    assert not can_summarize("а" * 200)
    assert can_summarize("а" * 201)


@needs_ffmpeg
async def test_extract_audio_from_round_video(make_round_video) -> None:
    video = make_round_video()
    result = await extract_audio(video)
    assert result.status is ExtractionStatus.OK
    assert result.mime == "audio/ogg"
    assert result.path is not None and result.path.read_bytes()[:4] == b"OggS"


@needs_ffmpeg
async def test_round_video_without_audio(make_round_video) -> None:
    video = make_round_video("silent.mp4", with_audio=False)
    assert (await extract_audio(video)).status is ExtractionStatus.NO_AUDIO


async def test_broken_video_falls_back(tmp_path: Path) -> None:
    video = tmp_path / "broken.mp4"
    video.write_bytes(b"not a video")
    assert (await extract_audio(video)).status is ExtractionStatus.FAILED
