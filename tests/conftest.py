"""Shared pytest fixtures, deterministic fake Gemini client, and sample PDF builders."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from app.core.config import Settings
from app.main import create_app
from app.models.schemas import GroundedRAGOutput, StructuredCitationRef
from app.services.embedding_service import EmbeddingService
from app.services.pdf_processor import PDFProcessor
from app.services.rag_engine import RAGEngine
from app.services.session_memory import SessionMemoryManager
from app.services.vector_store import FaissVectorStore

EMBED_DIM = 128


def deterministic_text_embedding(text: str, dim: int = EMBED_DIM) -> list[float]:
    """Produce a deterministic L2-normalized bag-of-words hashed vector for testing."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    for tok in tokens:
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] % 2 == 0) else -1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    else:
        vec[0] = 1.0
    return vec.tolist()


@dataclass
class _FakeEmbeddingItem:
    values: list[float]


@dataclass
class _FakeEmbedResponse:
    embeddings: list[_FakeEmbeddingItem]


@dataclass
class _FakeInteractionResponse:
    output_text: str


@dataclass
class _FakeDelta:
    type: str
    text: str


@dataclass
class _FakeStreamEvent:
    event_type: str
    delta: _FakeDelta | None = None


class _FakeAsyncModels:
    async def embed_content(self, *, model: str, contents: Any, config: Any = None) -> _FakeEmbedResponse:
        items = [contents] if isinstance(contents, str) else list(contents)
        dim = getattr(config, "output_dimensionality", None) or EMBED_DIM
        return _FakeEmbedResponse(
            embeddings=[_FakeEmbeddingItem(values=deterministic_text_embedding(c, dim=dim)) for c in items]
        )


class _FakeAsyncInteractions:
    def __init__(self, mode: str = "grounded") -> None:
        self.mode = mode
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        stream = bool(kwargs.get("stream", False))
        prompt: str = kwargs.get("input", "")

        if stream:
            return self._stream_events(prompt)

        if self.mode == "ungrounded":
            payload = GroundedRAGOutput(
                answer="The uploaded documents do not contain information about Mars colonization.",
                is_grounded=False,
                confidence="none",
                citations=[],
                follow_up_questions=[],
            )
            return _FakeInteractionResponse(output_text=payload.model_dump_json())

        if self.mode == "hallucinated_citation":
            payload = GroundedRAGOutput(
                answer="Revenue grew by 42% [1] and something else [99].",
                is_grounded=True,
                confidence="high",
                citations=[
                    StructuredCitationRef(source_index=1, quote="Revenue grew by 42%"),
                    StructuredCitationRef(source_index=99, quote="Fabricated index"),
                ],
                follow_up_questions=["What drove the revenue growth?"],
            )
            return _FakeInteractionResponse(output_text=payload.model_dump_json())

        # Default grounded mode: extract first snippet text from prompt for realistic verification
        first_quote = "Retrieved document excerpt."
        match = re.search(r"\[1\] Source:[^\n]+\n([^\n]+)", prompt)
        if match:
            first_quote = match.group(1).strip()[:160]

        payload = GroundedRAGOutput(
            answer=f"Based on the uploaded document, {first_quote} [1]",
            is_grounded=True,
            confidence="high",
            citations=[StructuredCitationRef(source_index=1, quote=first_quote)],
            follow_up_questions=["Can you summarize the next section?"],
        )
        return _FakeInteractionResponse(output_text=payload.model_dump_json())

    async def _stream_events(self, prompt: str) -> AsyncIterator[_FakeStreamEvent]:
        chunks = ["Based on the document ", "[1], ", "quarterly revenue reached $12.4M."]
        for piece in chunks:
            yield _FakeStreamEvent(
                event_type="step.delta",
                delta=_FakeDelta(type="text", text=piece),
            )
        yield _FakeStreamEvent(event_type="interaction.completed")


class FakeGenAIClient:
    """Minimal mock of google.genai.Client exposing async models and interactions."""

    def __init__(self, mode: str = "grounded") -> None:
        self.interactions_api = _FakeAsyncInteractions(mode=mode)
        self.aio = type(
            "FakeAIO",
            (),
            {
                "models": _FakeAsyncModels(),
                "interactions": self.interactions_api,
            },
        )()


def build_sample_pdf_bytes(pages: list[tuple[str, str]] | None = None) -> bytes:
    """Create a multi-page PDF in memory with distinct headings and body paragraphs."""
    doc = pymupdf.open()
    sample_pages = pages or [
        (
            "1. Executive Overview",
            (
                "Acme Cloud Platform achieved quarterly revenue of $12.4 million in Q3 2026, "
                "representing a 42 percent year-over-year increase driven by enterprise RAG deployments. "
                "Customer retention remained strong at 97.5 percent across regulated industries."
            ),
        ),
        (
            "2. Architecture & Security",
            (
                "All uploaded PDF documents are encrypted at rest using AES-256 and processed in "
                "isolated stateless workers. Vector embeddings are stored with strict tenant separation "
                "and page-level provenance metadata for auditability."
            ),
        ),
    ]

    for heading, body in sample_pages:
        page = doc.new_page()
        page.insert_text((50, 72), heading, fontsize=18)
        rect = pymupdf.Rect(50, 110, 545, 760)
        page.insert_textbox(rect, body, fontsize=11)

    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


@pytest.fixture
def sample_pdf_bytes() -> bytes:
    """Return a clean two-page PDF byte payload."""
    return build_sample_pdf_bytes()


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    """Return isolated Settings rooted inside pytest's temporary directory."""
    return Settings(
        app_env="test",
        gemini_api_key="test-api-key",
        gemini_generation_model="gemini-4-hydrogen",
        gemini_embedding_model="gemini-embedding-001",
        embedding_dimensionality=EMBED_DIM,
        chunk_size=300,
        chunk_overlap=60,
        min_similarity_score=0.1,
        vector_store_backend="faiss",
        data_dir=tmp_path / "data",
        upload_dir=tmp_path / "data" / "uploads",
        vector_store_dir=tmp_path / "data" / "vector_store",
    )


@pytest.fixture
def fake_genai_client() -> FakeGenAIClient:
    return FakeGenAIClient(mode="grounded")


@pytest_asyncio.fixture
async def api_client(test_settings: Settings, fake_genai_client: FakeGenAIClient) -> AsyncIterator[AsyncClient]:
    """Provide an HTTPX AsyncClient backed by the FastAPI app with mocked Gemini client."""
    test_settings.ensure_directories()
    app = create_app(settings=test_settings)

    pdf_processor = PDFProcessor(
        chunk_size=test_settings.chunk_size,
        chunk_overlap=test_settings.chunk_overlap,
    )
    embedding_service = EmbeddingService(
        api_key=test_settings.gemini_api_key,
        model=test_settings.gemini_embedding_model,
        dimensionality=test_settings.embedding_dimensionality,
        client=fake_genai_client,
    )
    vector_store = FaissVectorStore(
        store_dir=test_settings.vector_store_dir,
        dimension=test_settings.embedding_dimensionality,
    )
    session_memory = SessionMemoryManager(
        max_turns=test_settings.session_max_turns,
        ttl_seconds=test_settings.session_ttl_seconds,
    )
    rag_engine = RAGEngine(
        embedding_service=embedding_service,
        vector_store=vector_store,
        session_memory=session_memory,
        api_key=test_settings.gemini_api_key,
        generation_model=test_settings.gemini_generation_model,
        default_top_k=test_settings.default_top_k,
        min_similarity_score=test_settings.min_similarity_score,
        client=fake_genai_client,
    )

    app.state.settings = test_settings
    app.state.pdf_processor = pdf_processor
    app.state.embedding_service = embedding_service
    app.state.vector_store = vector_store
    app.state.session_memory = session_memory
    app.state.rag_engine = rag_engine

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client
