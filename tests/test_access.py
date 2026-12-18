from pathlib import Path

import pytest
from pydantic import ValidationError

from voice_bot.access import AccessList
from voice_bot.config import Settings
from voice_bot.limits import DailyUsageStore


def test_access_code_must_fit_a_start_link() -> None:
    Settings(telegram_bot_token="token", access_code="door-key")  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        Settings(telegram_bot_token="token", access_code="з пробілом")  # type: ignore[call-arg]


async def test_invite_is_remembered_across_restarts(tmp_path: Path) -> None:
    path = tmp_path / "usage.sqlite3"
    store = DailyUsageStore(path)
    await store.open()
    access = AccessList(store.connection, "door-key")
    await access.setup()
    assert not await access.is_allowed(7)
    assert not access.code_matches("Door-Key")
    await access.grant(7)
    await store.close()

    reopened = DailyUsageStore(path)
    await reopened.open()
    again = AccessList(reopened.connection, "door-key")
    await again.setup()
    assert await again.is_allowed(7)
    assert not await again.is_allowed(8)
    await reopened.close()


async def test_empty_code_allows_everyone(tmp_path: Path) -> None:
    store = DailyUsageStore(tmp_path / "usage.sqlite3")
    await store.open()
    access = AccessList(store.connection, "")
    await access.setup()
    assert not access.is_restricted
    assert await access.is_allowed(1)
    await store.close()
