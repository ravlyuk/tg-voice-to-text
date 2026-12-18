import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Self

import aiosqlite

from voice_bot import texts

DAY_S = 24 * 60 * 60


@dataclass(frozen=True, slots=True)
class DailyReservation:
    is_allowed: bool
    used: int
    reset_at: float


class DailyUsageStore:
    """Per-user daily counters; the reset time is stored with the counter so restarts keep the window."""

    def __init__(self, path: Path, clock: Callable[[], float] = time.time) -> None:
        self._path = path
        self._clock = clock
        self._db: aiosqlite.Connection | None = None
        self._lock = asyncio.Lock()

    async def open(self) -> None:
        if str(self._path) != ":memory:":
            self._path.parent.mkdir(parents=True, exist_ok=True)
        self._db = await aiosqlite.connect(self._path)
        await self._db.execute(
            "CREATE TABLE IF NOT EXISTS daily_usage ("
            " user_id INTEGER PRIMARY KEY, used INTEGER NOT NULL, reset_at REAL NOT NULL)"
        )
        await self._db.commit()

    async def close(self) -> None:
        if self._db is not None:
            await self._db.close()
            self._db = None

    @property
    def connection(self) -> aiosqlite.Connection:
        return self._connection

    @property
    def _connection(self) -> aiosqlite.Connection:
        if self._db is None:
            raise RuntimeError("DailyUsageStore is not open")
        return self._db

    async def reserve(self, user_id: int, limit: int) -> DailyReservation:
        async with self._lock:
            now = self._clock()
            async with self._connection.execute(
                "SELECT used, reset_at FROM daily_usage WHERE user_id = ?", (user_id,)
            ) as cursor:
                row = await cursor.fetchone()
            used, reset_at = (row[0], row[1]) if row else (0, now + DAY_S)
            if now >= reset_at:
                used, reset_at = 0, now + DAY_S
            if used >= limit:
                return DailyReservation(is_allowed=False, used=used, reset_at=reset_at)
            used += 1
            await self._connection.execute(
                "INSERT INTO daily_usage (user_id, used, reset_at) VALUES (?, ?, ?)"
                " ON CONFLICT(user_id) DO UPDATE SET used = excluded.used, reset_at = excluded.reset_at",
                (user_id, used, reset_at),
            )
            await self._connection.commit()
            return DailyReservation(is_allowed=True, used=used, reset_at=reset_at)

    async def refund(self, user_id: int) -> None:
        async with self._lock:
            await self._connection.execute(
                "UPDATE daily_usage SET used = MAX(used - 1, 0) WHERE user_id = ?", (user_id,)
            )
            await self._connection.commit()


@dataclass(frozen=True, slots=True)
class GateLimits:
    max_concurrent_per_user: int = 1
    max_pending_per_user: int = 3
    max_daily_per_user: int = 30
    max_concurrent_global: int = 6
    max_queued_global: int = 20


class Rejected(Exception):
    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class TranscriptionGate:
    """Shared keys must survive public use: per-user queue + daily cap, and a global concurrency cap."""

    def __init__(self, store: DailyUsageStore, limits: GateLimits, clock: Callable[[], float] = time.time) -> None:
        self._store = store
        self._limits = limits
        self._clock = clock
        self._global = asyncio.Semaphore(limits.max_concurrent_global)
        self._global_pending = 0
        self._user_slots: dict[int, asyncio.Semaphore] = {}
        self._user_pending: dict[int, int] = {}

    async def admit(self, user_id: int) -> "Admission":
        """Reserve a place for one transcription or raise Rejected with a user-facing reason."""
        if self._user_pending.get(user_id, 0) >= self._limits.max_pending_per_user:
            raise Rejected(texts.USER_BUSY)
        if self._global_pending >= self._limits.max_concurrent_global + self._limits.max_queued_global:
            raise Rejected(texts.GLOBAL_BUSY)
        reservation = await self._store.reserve(user_id, self._limits.max_daily_per_user)
        if not reservation.is_allowed:
            raise Rejected(
                texts.DAILY_LIMIT.format(
                    limit=self._limits.max_daily_per_user, reset_at=_format_wait(reservation.reset_at - self._clock())
                )
            )
        self._user_pending[user_id] = self._user_pending.get(user_id, 0) + 1
        self._global_pending += 1
        slot = self._user_slots.setdefault(user_id, asyncio.Semaphore(self._limits.max_concurrent_per_user))
        return Admission(self, user_id, slot)

    def _release(self, user_id: int) -> None:
        self._global_pending -= 1
        remaining = self._user_pending.get(user_id, 1) - 1
        if remaining > 0:
            self._user_pending[user_id] = remaining
        else:
            self._user_pending.pop(user_id, None)
            self._user_slots.pop(user_id, None)

    async def _refund(self, user_id: int) -> None:
        await self._store.refund(user_id)


class Admission:
    """Async context: waits for the user's slot, then a global slot; always releases the reservation."""

    def __init__(self, gate: TranscriptionGate, user_id: int, user_slot: asyncio.Semaphore) -> None:
        self._gate = gate
        self._user_id = user_id
        self._user_slot = user_slot
        self._is_refunded = False

    async def __aenter__(self) -> Self:
        await self._user_slot.acquire()
        try:
            await self._gate._global.acquire()
        except BaseException:
            self._user_slot.release()
            self._gate._release(self._user_id)
            raise
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self._gate._global.release()
        self._user_slot.release()
        self._gate._release(self._user_id)

    async def refund(self) -> None:
        """Give the daily credit back when the attempt never produced a transcript."""
        if not self._is_refunded:
            self._is_refunded = True
            await self._gate._refund(self._user_id)


def _format_wait(seconds: float) -> str:
    minutes = max(1, int(seconds // 60) + 1)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"через {hours} год {minutes} хв"
    return f"через {minutes} хв"
