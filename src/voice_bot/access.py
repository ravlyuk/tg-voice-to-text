import hmac
import re
import time

import aiosqlite

# Telegram puts this payload after ?start= and allows only these characters, up to 64.
START_PAYLOAD = re.compile(r"[A-Za-z0-9_-]{1,64}")


class AccessList:
    """Invite-link allowlist. An empty code leaves the bot open to everyone."""

    def __init__(self, db: aiosqlite.Connection, code: str) -> None:
        self._db = db
        self._code = code

    @property
    def is_restricted(self) -> bool:
        return bool(self._code)

    async def setup(self) -> None:
        await self._db.execute(
            "CREATE TABLE IF NOT EXISTS allowed_users (user_id INTEGER PRIMARY KEY, allowed_at REAL NOT NULL)"
        )
        await self._db.commit()

    def code_matches(self, given: str) -> bool:
        if not self._code or not given:
            return False
        return hmac.compare_digest(given.encode(), self._code.encode())

    async def is_allowed(self, user_id: int) -> bool:
        if not self.is_restricted:
            return True
        async with self._db.execute("SELECT 1 FROM allowed_users WHERE user_id = ?", (user_id,)) as cursor:
            return await cursor.fetchone() is not None

    async def grant(self, user_id: int) -> None:
        await self._db.execute(
            "INSERT INTO allowed_users (user_id, allowed_at) VALUES (?, ?) ON CONFLICT(user_id) DO NOTHING",
            (user_id, time.time()),
        )
        await self._db.commit()
