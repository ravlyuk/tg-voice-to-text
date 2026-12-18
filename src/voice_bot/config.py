from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from voice_bot.access import START_PAYLOAD

MEGABYTE = 1024 * 1024


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    telegram_bot_token: SecretStr
    groq_api_key: SecretStr = SecretStr("")
    gemini_api_key: SecretStr = SecretStr("")
    # Empty means anyone who finds the bot can use it. A value turns on invite-link access.
    access_code: SecretStr = SecretStr("")

    database_path: Path = Path("data/usage.sqlite3")
    temp_dir: Path | None = None
    log_level: str = "INFO"

    max_concurrent_per_user: int = Field(default=1, ge=1)
    max_pending_per_user: int = Field(default=3, ge=1)
    max_daily_per_user: int = Field(default=30, ge=1)
    max_concurrent_global: int = Field(default=6, ge=1)
    max_queued_global: int = Field(default=20, ge=0)

    @field_validator("groq_api_key", "gemini_api_key", "access_code", mode="before")
    @classmethod
    def strip_key(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value

    @field_validator("access_code")
    @classmethod
    def access_code_fits_start_link(cls, value: SecretStr) -> SecretStr:
        code = value.get_secret_value()
        if code and START_PAYLOAD.fullmatch(code) is None:
            raise ValueError("ACCESS_CODE must be 1-64 characters: letters, digits, _ or -")
        return value

    @property
    def has_groq(self) -> bool:
        return bool(self.groq_api_key.get_secret_value())

    @property
    def has_gemini(self) -> bool:
        return bool(self.gemini_api_key.get_secret_value())

    @property
    def secrets(self) -> list[str]:
        values = (self.telegram_bot_token, self.groq_api_key, self.gemini_api_key, self.access_code)
        return [secret.get_secret_value() for secret in values if secret.get_secret_value()]
