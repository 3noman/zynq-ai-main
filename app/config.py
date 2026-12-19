"""Centralized configuration and constants for ZynqAI.

All runtime parameters are loaded from environment variables or a local `.env`
file via Pydantic BaseSettings so that no secrets are ever hardcoded.
"""

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded strictly from environment variables."""

    # General application metadata
    APP_NAME: str = "ZynqAI"
    APP_VERSION: str = "1.0.0"
    APP_ENV: str = "development"

    # External LLM API credentials and inference parameters (OpenAI-compatible)
    LLM_API_KEY: str
    LLM_BASE_URL: str = "https://api.groq.com/openai/v1"
    LLM_MODEL: str = "llama-3.3-70b-versatile"
    LLM_TIMEOUT_SECONDS: float = 20.0
    LLM_MAX_RETRIES: int = 2
    LLM_TEMPERATURE: float = 0.1  # Low temperature minimizes hallucination

    # Local embedding model and ChromaDB persistence settings
    EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
    CHROMA_PERSIST_DIR: str = "./data/chroma"
    COLLECTION_NAME: str = "zynqai_documents"

    # Chunking and semantic retrieval hyperparameters
    CHUNK_SIZE: int = 800
    CHUNK_OVERLAP: int = 150
    TOP_K: int = 5
    SIMILARITY_THRESHOLD: float = 0.25  # Minimum cosine similarity to retain a chunk

    # File upload and input guardrail constraints
    MAX_FILE_SIZE_MB: int = 10
    ALLOWED_EXTENSIONS: tuple[str, ...] = (".pdf", ".docx", ".txt", ".md", ".pptx")
    MIN_QUESTION_LENGTH: int = 3
    MAX_QUESTION_LENGTH: int = 1000

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return a cached singleton instance of application settings."""
    return Settings()
