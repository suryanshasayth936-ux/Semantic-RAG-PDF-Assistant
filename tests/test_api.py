"""End-to-end API integration tests via FastAPI and HTTPX AsyncClient."""

from __future__ import annotations

import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_health_and_ui_endpoints(api_client: AsyncClient) -> None:
    res = await api_client.get("/api/v1/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["generation_model"] == "gemini-4-hydrogen"
    assert body["embedding_model"] == "gemini-embedding-001"
    assert body["vector_store_backend"] == "faiss"
    assert body["indexed_documents"] == 0

    ui_res = await api_client.get("/")
    assert ui_res.status_code == 200
    assert "Semantic-RAG PDF Assistant" in ui_res.text


@pytest.mark.asyncio
async def test_document_upload_list_inspect_and_delete(
    api_client: AsyncClient,
    sample_pdf_bytes: bytes,
) -> None:
    # Reject non-PDF upload
    bad_res = await api_client.post(
        "/api/v1/documents/upload",
        files={"file": ("notes.txt", b"plain text", "text/plain")},
    )
    assert bad_res.status_code == 400
    assert bad_res.json()["error"]["code"] == "invalid_pdf"

    # Upload valid PDF
    upload_res = await api_client.post(
        "/api/v1/documents/upload",
        files={"file": ("acme_q3.pdf", sample_pdf_bytes, "application/pdf")},
    )
    assert upload_res.status_code == 201
    uploaded = upload_res.json()
    doc_id = uploaded["document_id"]
    assert uploaded["filename"] == "acme_q3.pdf"
    assert uploaded["page_count"] == 2
    assert uploaded["chunk_count"] >= 2

    # List documents
    list_res = await api_client.get("/api/v1/documents")
    assert list_res.status_code == 200
    assert list_res.json()["total"] == 1

    # Inspect document chunks
    detail_res = await api_client.get(f"/api/v1/documents/{doc_id}")
    assert detail_res.status_code == 200
    detail = detail_res.json()
    assert detail["document"]["document_id"] == doc_id
    assert len(detail["chunks"]) == uploaded["chunk_count"]

    # Delete document
    del_res = await api_client.delete(f"/api/v1/documents/{doc_id}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted_chunks"] == uploaded["chunk_count"]

    # Confirm 404 after deletion
    missing_res = await api_client.get(f"/api/v1/documents/{doc_id}")
    assert missing_res.status_code == 404
    assert missing_res.json()["error"]["code"] == "document_not_found"


@pytest.mark.asyncio
async def test_single_turn_conversational_and_streaming_chat(
    api_client: AsyncClient,
    sample_pdf_bytes: bytes,
) -> None:
    upload_res = await api_client.post(
        "/api/v1/documents/upload",
        files={"file": ("acme_q3.pdf", sample_pdf_bytes, "application/pdf")},
    )
    assert upload_res.status_code == 201
    doc_id = upload_res.json()["document_id"]

    # 1. Single-turn grounded Q&A
    ask_res = await api_client.post(
        "/api/v1/chat/ask",
        json={
            "question": "What was the quarterly revenue of Acme Cloud Platform?",
            "document_ids": [doc_id],
            "top_k": 3,
            "min_score": -1.0,
        },
    )
    assert ask_res.status_code == 200
    ask_body = ask_res.json()
    assert ask_body["is_grounded"] is True
    assert ask_body["model"] == "gemini-4-hydrogen"
    assert len(ask_body["citations"]) >= 1
    assert ask_body["citations"][0]["document_id"] == doc_id
    assert ask_body["citations"][0]["filename"] == "acme_q3.pdf"

    # 2. Multi-turn conversational Q&A + session inspection & cleanup
    conv1 = await api_client.post(
        "/api/v1/chat/conversational",
        json={
            "question": "How are uploaded PDFs encrypted?",
            "min_score": -1.0,
        },
    )
    assert conv1.status_code == 200
    session_id = conv1.json()["session_id"]
    assert session_id

    conv2 = await api_client.post(
        "/api/v1/chat/conversational",
        json={
            "session_id": session_id,
            "question": "What about tenant separation?",
            "min_score": -1.0,
        },
    )
    assert conv2.status_code == 200
    assert conv2.json()["session_id"] == session_id

    hist_res = await api_client.get(f"/api/v1/chat/sessions/{session_id}")
    assert hist_res.status_code == 200
    assert hist_res.json()["turn_count"] == 4

    clear_res = await api_client.delete(f"/api/v1/chat/sessions/{session_id}")
    assert clear_res.status_code == 200
    assert clear_res.json()["cleared"] is True

    # 3. SSE streaming endpoint
    stream_res = await api_client.post(
        "/api/v1/chat/stream",
        json={
            "question": "What was quarterly revenue?",
            "min_score": -1.0,
        },
    )
    assert stream_res.status_code == 200
    assert "text/event-stream" in stream_res.headers["content-type"]
    sse_text = stream_res.text
    assert "event: metadata" in sse_text
    assert "event: delta" in sse_text
    assert "event: final" in sse_text
