"""Unit tests for RAG grounding, citation mapping, refusal, and vector persistence."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.models.domain import DocumentChunk, DocumentRecord
from app.services.embedding_service import EmbeddingService
from app.services.rag_engine import NO_CONTEXT_MESSAGE, RAGEngine
from app.services.session_memory import SessionMemoryManager
from app.services.vector_store import FaissVectorStore, NumpyVectorStore
from tests.conftest import EMBED_DIM, FakeGenAIClient, deterministic_text_embedding


def _seed_store(store: FaissVectorStore | NumpyVectorStore) -> None:
    doc = DocumentRecord(
        document_id="doc-finance",
        filename="finance_2026.pdf",
        page_count=2,
        chunk_count=2,
        file_size_bytes=2048,
        file_path="data/uploads/finance_2026.pdf",
        title="Finance Report",
        sections=["Revenue", "Security"],
    )
    chunks = [
        DocumentChunk(
            chunk_id="doc-finance_p1_c0",
            document_id="doc-finance",
            filename="finance_2026.pdf",
            page_number=1,
            chunk_index=0,
            section_heading="Revenue",
            text="Quarterly revenue grew 42% year-over-year to $12.4 million in Q3 2026.",
        ),
        DocumentChunk(
            chunk_id="doc-finance_p2_c1",
            document_id="doc-finance",
            filename="finance_2026.pdf",
            page_number=2,
            chunk_index=1,
            section_heading="Security",
            text="Customer PDFs are encrypted at rest with AES-256 and strict isolation.",
        ),
    ]
    embeddings = [deterministic_text_embedding(c.text) for c in chunks]
    store.upsert_document(doc, chunks, embeddings)


@pytest.mark.asyncio
async def test_rag_grounds_answer_and_filters_invalid_citations(tmp_path: Path) -> None:
    store = FaissVectorStore(store_dir=tmp_path / "vs", dimension=EMBED_DIM)
    _seed_store(store)

    fake_client = FakeGenAIClient(mode="hallucinated_citation")
    embedder = EmbeddingService(
        api_key="test",
        dimensionality=EMBED_DIM,
        client=fake_client,
    )
    memory = SessionMemoryManager()
    engine = RAGEngine(
        embedding_service=embedder,
        vector_store=store,
        session_memory=memory,
        api_key="test",
        min_similarity_score=0.0,
        client=fake_client,
    )

    result = await engine.ask("What was quarterly revenue growth?")

    assert result.is_grounded is True
    assert result.confidence == "high"
    # Invalid [99] citation must be stripped, leaving only verified [1]
    assert len(result.citations) == 1
    assert result.citations[0].citation_id == 1
    assert result.citations[0].document_id == "doc-finance"
    assert result.citations[0].page_number == 1
    assert result.citations[0].section_heading == "Revenue"


@pytest.mark.asyncio
async def test_rag_refuses_when_no_context_matches(tmp_path: Path) -> None:
    store = FaissVectorStore(store_dir=tmp_path / "vs_empty", dimension=EMBED_DIM)
    fake_client = FakeGenAIClient(mode="grounded")
    embedder = EmbeddingService(api_key="test", dimensionality=EMBED_DIM, client=fake_client)
    engine = RAGEngine(
        embedding_service=embedder,
        vector_store=store,
        session_memory=SessionMemoryManager(),
        api_key="test",
        client=fake_client,
    )

    result = await engine.ask("What is the weather in Tokyo?")
    assert result.is_grounded is False
    assert result.confidence == "none"
    assert result.citations == []
    assert result.answer == NO_CONTEXT_MESSAGE
    # Should not even invoke generation LLM when 0 chunks exist
    assert len(fake_client.interactions_api.calls) == 0


@pytest.mark.asyncio
async def test_rag_handles_llm_ungrounded_refusal(tmp_path: Path) -> None:
    store = FaissVectorStore(store_dir=tmp_path / "vs_ungrounded", dimension=EMBED_DIM)
    _seed_store(store)
    fake_client = FakeGenAIClient(mode="ungrounded")
    embedder = EmbeddingService(api_key="test", dimensionality=EMBED_DIM, client=fake_client)
    engine = RAGEngine(
        embedding_service=embedder,
        vector_store=store,
        session_memory=SessionMemoryManager(),
        api_key="test",
        min_similarity_score=-1.0,
        client=fake_client,
    )

    result = await engine.ask("Tell me about Mars colonization.")
    assert result.is_grounded is False
    assert result.confidence == "none"
    assert result.citations == []
    assert "do not contain" in result.answer.lower()


@pytest.mark.asyncio
async def test_multi_turn_session_memory_is_passed_in_prompt(tmp_path: Path) -> None:
    store = FaissVectorStore(store_dir=tmp_path / "vs_mem", dimension=EMBED_DIM)
    _seed_store(store)
    fake_client = FakeGenAIClient(mode="grounded")
    embedder = EmbeddingService(api_key="test", dimensionality=EMBED_DIM, client=fake_client)
    memory = SessionMemoryManager()
    engine = RAGEngine(
        embedding_service=embedder,
        vector_store=store,
        session_memory=memory,
        api_key="test",
        min_similarity_score=-1.0,
        client=fake_client,
    )

    first = await engine.ask("What was quarterly revenue?", use_session=True)
    assert first.session_id is not None

    second = await engine.ask(
        "And how is it secured?",
        session_id=first.session_id,
        use_session=True,
    )
    assert second.session_id == first.session_id
    history = memory.get_history(first.session_id)
    assert len(history) == 4
    # Verify conversation history was included in the 2nd LLM prompt
    second_prompt = fake_client.interactions_api.calls[1]["input"]
    assert "CONVERSATION HISTORY" in second_prompt
    assert "What was quarterly revenue?" in second_prompt


def test_faiss_vector_store_persists_across_reloads_and_deletes(tmp_path: Path) -> None:
    vs_dir = tmp_path / "persist_faiss"
    store1 = FaissVectorStore(store_dir=vs_dir, dimension=EMBED_DIM)
    _seed_store(store1)
    assert store1.count_chunks() == 2

    # Reload from disk in a fresh instance
    store2 = FaissVectorStore(store_dir=vs_dir, dimension=EMBED_DIM)
    assert store2.count_chunks() == 2
    assert len(store2.list_documents()) == 1

    hits = store2.search(
        query_embedding=deterministic_text_embedding("AES-256 encrypted PDF"),
        top_k=1,
        min_score=-1.0,
    )
    assert len(hits) == 1
    assert hits[0].chunk.page_number == 2

    deleted = store2.delete_document("doc-finance")
    assert deleted == 2
    assert store2.count_chunks() == 0
    assert store2.list_documents() == []


def test_numpy_vector_store_persists_and_filters_by_document(tmp_path: Path) -> None:
    vs_dir = tmp_path / "persist_numpy"
    store1 = NumpyVectorStore(store_dir=vs_dir, dimension=EMBED_DIM)
    _seed_store(store1)

    store2 = NumpyVectorStore(store_dir=vs_dir, dimension=EMBED_DIM)
    assert store2.count_chunks() == 2

    hits = store2.search(
        query_embedding=deterministic_text_embedding("quarterly revenue"),
        top_k=2,
        document_ids=["doc-finance"],
        min_score=-1.0,
    )
    assert len(hits) == 2

    miss = store2.search(
        query_embedding=deterministic_text_embedding("quarterly revenue"),
        top_k=2,
        document_ids=["other-doc"],
        min_score=-1.0,
    )
    assert miss == []


@pytest.mark.asyncio
async def test_embedding_service_retries_on_rate_limit() -> None:
    attempts = 0

    class _FlakyModels:
        async def embed_content(self, *, model: str, contents: list[str], config=None):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("429 RESOURCE_EXHAUSTED: rate limit exceeded")

            class _Emb:
                def __init__(self, vals: list[float]) -> None:
                    self.values = vals

            class _Resp:
                def __init__(self, embs) -> None:
                    self.embeddings = embs

            return _Resp([_Emb(deterministic_text_embedding(c)) for c in contents])

    flaky_client = type("FlakyClient", (), {"aio": type("AIO", (), {"models": _FlakyModels()})()})()
    service = EmbeddingService(
        api_key="test",
        dimensionality=EMBED_DIM,
        batch_size=1,
        max_retries=2,
        retry_base_delay=0.01,
        client=flaky_client,
    )

    vectors = await service.embed_documents(["first chunk", "second chunk"])
    assert len(vectors) == 2
    assert attempts == 3

