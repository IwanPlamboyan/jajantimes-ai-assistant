from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[3]
ENV_FILE = BASE_DIR / ".env"


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env."""

    # Pinecone
    PINECONE_API_KEY: str
    PINECONE_INDEX_NAME: str = "jajantimes-knowledge-base"
    PINECONE_NAMESPACE: str = "faq"

    # Google AI
    GOOGLE_API_KEY: str
    GEMINI_MODEL_NAME: str = "gemini-3.5-flash-lite"
    EMBEDDING_MODEL_NAME: str = "models/gemini-embedding-001"
    EMBEDDING_DIMENSION: int = 768
    AI_TIMEOUT_SECONDS: int = 25

    # Application
    LOG_LEVEL: str = "INFO"
    CORS_ALLOW_ORIGINS: list[str] = ["*"]

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()


settings = get_settings()
