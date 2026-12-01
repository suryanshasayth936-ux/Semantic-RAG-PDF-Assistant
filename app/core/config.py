"""Application configuration powered by Pydantic BaseSettings."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application metadata
    app_name: str = "Semantic-RAG-PDF-Assistant"
    app_version: str = "1.0.0"
    app_env: Literal["development", "staging", "production", "test"] = "development"
    log_level: str = "INFO"
    log_format: Literal["console", "json"] = "console"
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])

    # Gemini API credentials & models
    gemini_api_key: str = Field(default="", description="Google Gemini API key")
    gemini_generation_model: str = Field(
        default="gemini-4-hydrogen",
        description="Gemini model used for grounded structured Q&A",
    )
    gemini_embedding_model: str = Field(
        default="gemini-embedding-001",
        description="Gemini model used for document and query embeddings",
    )
    embedding_dimensionality: int = Field(default=768, ge=128, le=3072)
    embedding_batch_size: int = Field(default=32, ge=1, le=250)
    embedding_max_retries: int = Field(default=3, ge=0, le=10)
    embedding_retry_base_delay: float = Field(default=1.0, ge=0.1, le=30.0)

    # Generation hyperparameters
    generation_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    generation_max_output_tokens: int = Field(default=2048, ge=128, le=65536)

    # PDF processing & chunking
    chunk_size: int = Field(default=1000, ge=100, le=8000)
    chunk_overlap: int = Field(default=200, ge=0, le=2000)
    max_upload_size_mb: int = Field(default=50, ge=1, le=500)

    # Retrieval & RAG grounding
    default_top_k: int = Field(default=5, ge=1, le=30)
    min_similarity_score: float = Field(default=0.25, ge=-1.0, le=1.0)
    max_context_chars: int = Field(default=24000, ge=1000, le=200000)

    # Vector store configuration
    vector_store_backend: Literal["auto", "faiss", "numpy"] = "auto"

    # Storage paths
    data_dir: Path = Path("data")
    upload_dir: Path = Path("data/uploads")
    vector_store_dir: Path = Path("data/vector_store")

    # Session memory
    session_max_turns: int = Field(default=10, ge=1, le=100)
    session_ttl_seconds: int = Field(default=3600, ge=60, le=86400)

    @field_validator("chunk_overlap")
    @classmethod
    def validate_overlap(cls, value: int, info) -> int:
        chunk_size = info.data.get("chunk_size", 1000)
        if value >= chunk_size:
            raise ValueError("chunk_overlap must be strictly smaller than chunk_size")
        return value

    def ensure_directories(self) -> None:
        """Create required local storage directories if they do not exist."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.vector_store_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
