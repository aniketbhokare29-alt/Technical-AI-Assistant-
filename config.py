"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True, slots=True)
class Settings:
    """Settings shared by the application and service modules."""

    google_api_key: str
    gemini_model: str
    gemini_embedding_model: str
    data_dir: Path

    @classmethod
    def from_environment(cls) -> "Settings":
        """Read settings without printing or exposing secret values."""
        return cls(
            google_api_key=os.getenv("GOOGLE_API_KEY", "").strip(),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip(),
            gemini_embedding_model=os.getenv(
                "GEMINI_EMBEDDING_MODEL", "gemini-embedding-2-preview"
            ).strip(),
            data_dir=PROJECT_ROOT / "data",
        )


settings = Settings.from_environment()
