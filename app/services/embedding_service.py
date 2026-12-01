"""Gemini embedding service with batching, L2 normalization, and exponential backoff."""

from __future__ import annotations

import asyncio
from typing import Any, Literal

import numpy as np
from google import genai
from google.genai import types

from app.core.exceptions import ConfigurationError, EmbeddingServiceError
from app.core.logging import get_logger

logger = get_logger(__name__)

TaskType = Literal["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"]


class EmbeddingService:
    """Generates normalized Gemini embeddings for PDF chunks and queries."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        dimensionality: int = 768,
        batch_size: int = 32,
        max_retries: int = 3,
        retry_base_delay: float = 1.0,
        client: Any | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.dimensionality = dimensionality
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        self._client = client

    @property
    def client(self) -> Any:
        """Lazily initialize the official Google GenAI client."""
        if self._client is None:
            if not self.api_key:
                raise ConfigurationError(
                    "GEMINI_API_KEY is not configured. Set it in your .env or environment."
                )
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    async def embed_documents(
        self,
        texts: list[str],
        titles: list[str | None] | None = None,
    ) -> list[list[float]]:
        """Embed document chunks in batches using RETRIEVAL_DOCUMENT task type."""
        if not texts:
            return []

        all_embeddings: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            # Note: batch API accepts a single optional title; individual titles are embedded in text if helpful.
            batch_title = None
            if titles and start < len(titles):
                first_title = titles[start]
                if first_title and all(t == first_title for t in titles[start : start + len(batch)]):
                    batch_title = first_title

            vectors = await self._embed_batch_with_retry(
                contents=batch,
                task_type="RETRIEVAL_DOCUMENT",
                title=batch_title,
            )
            all_embeddings.extend(vectors)

        return all_embeddings

    async def embed_query(self, query: str) -> list[float]:
        """Embed a user query using RETRIEVAL_QUERY task type."""
        cleaned = query.strip()
        if not cleaned:
            raise EmbeddingServiceError("Query text for embedding cannot be empty.")

        vectors = await self._embed_batch_with_retry(
            contents=[cleaned],
            task_type="RETRIEVAL_QUERY",
            title=None,
        )
        return vectors[0]

    async def _embed_batch_with_retry(
        self,
        contents: list[str],
        task_type: TaskType,
        title: str | None = None,
    ) -> list[list[float]]:
        """Call Gemini embed_content asynchronously with exponential backoff retries."""
        config_kwargs: dict[str, Any] = {
            "task_type": task_type,
            "output_dimensionality": self.dimensionality,
        }
        if title and task_type == "RETRIEVAL_DOCUMENT":
            config_kwargs["title"] = title

        config = types.EmbedContentConfig(**config_kwargs)

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = await self.client.aio.models.embed_content(
                    model=self.model,
                    contents=contents,
                    config=config,
                )
                raw_embeddings = getattr(response, "embeddings", None)
                if not raw_embeddings or len(raw_embeddings) != len(contents):
                    raise EmbeddingServiceError(
                        "Gemini embedding response count did not match input batch size.",
                        details={
                            "expected": len(contents),
                            "received": len(raw_embeddings) if raw_embeddings else 0,
                        },
                    )
                return [self._normalize_vector(emb.values) for emb in raw_embeddings]
            except ConfigurationError:
                raise
            except Exception as exc:
                last_exc = exc
                if attempt >= self.max_retries or not self._is_retryable(exc):
                    break
                delay = self.retry_base_delay * (2**attempt)
                logger.warning(
                    "Embedding request failed (attempt %d/%d): %s. Retrying in %.2fs",
                    attempt + 1,
                    self.max_retries + 1,
                    exc,
                    delay,
                )
                await asyncio.sleep(delay)

        raise EmbeddingServiceError(
            f"Failed to generate embeddings with model '{self.model}': {last_exc}",
            details={"model": self.model, "batch_size": len(contents)},
        ) from last_exc

    @staticmethod
    def _normalize_vector(values: list[float]) -> list[float]:
        """L2-normalize embedding vector so dot product equals cosine similarity."""
        arr = np.asarray(values, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        if norm > 0.0:
            arr = arr / norm
        return arr.tolist()

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        """Heuristic check for rate-limit and transient network/server errors."""
        msg = str(exc).lower()
        retry_markers = ("429", "rate limit", "resource_exhausted", "503", "500", "timeout", "temporarily")
        return any(marker in msg for marker in retry_markers)
