from __future__ import annotations

import json
import secrets
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict
from app.core.local_model import DEFAULT_OLLAMA_MODEL


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="WIT_", extra="ignore")

    host: str = "127.0.0.1"
    port: int = 8765
    data_dir: Path = Path.home() / ".web-image-translator"
    libretranslate_url: str = "http://127.0.0.1:5000"
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = DEFAULT_OLLAMA_MODEL
    # The program the user is signed in to; found automatically when empty.
    antigravity_path: str = ""
    request_timeout_seconds: float = 45
    max_text_items: int = 200
    max_text_chars: int = 100_000
    max_image_bytes: int = 15 * 1024 * 1024
    max_image_pixels: int = 16_000_000
    ocr_max_loaded_models: int = 2
    ocr_idle_unload_seconds: int = 900
    # Consecutive pages reuse loaded models; 0 restores release-after-each-page.
    model_keep_warm_seconds: float = 300
    # A local model that only stood in for another service is not worth keeping as long.
    stand_in_keep_warm_seconds: float = 90
    ocr_model_dir: Path = Path.home() / ".paddlex"
    # "cpu" reads pages without the GPU; empty takes the GPU when there is one.
    ocr_device: str = ""

    @property
    def cache_path(self) -> Path:
        return self.data_dir / "cache.sqlite3"

    @property
    def pairing_token_path(self) -> Path:
        return self.data_dir / "pairing-token"

    @property
    def preferences_path(self) -> Path:
        return self.data_dir / "preferences.json"

    def ensure_data_dir(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def get_or_create_pairing_token(self) -> str:
        self.ensure_data_dir()
        path = self.pairing_token_path
        if path.exists():
            return path.read_text(encoding="utf-8").strip()
        return self.rotate_pairing_token()

    def rotate_pairing_token(self) -> str:
        """Issue a new token atomically so every previous extension pairing is revoked."""
        self.ensure_data_dir()
        token = secrets.token_urlsafe(32)
        temporary = self.pairing_token_path.with_suffix(".tmp")
        temporary.write_text(token, encoding="utf-8")
        temporary.replace(self.pairing_token_path)
        return token

    def public_dict(self) -> dict[str, object]:
        return {
            "host": self.host,
            "port": self.port,
            "ollamaModel": self.ollama_model,
        }


@lru_cache
def get_settings() -> Settings:
    return Settings()
