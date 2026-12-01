"""API request/response Pydantic models and Gemini Structured Output schemas."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Gemini Structured Output Schemas (passed via Interactions API response_format)
# ---------------------------------------------------------------------------


class StructuredCitationRef(BaseModel):
    """Reference to one retrieved context block used to support the answer."""

    source_index: int = Field(
        ...,
        ge=1,
        description="1-based index [N] of the retrieved source chunk in the prompt context.",
    )
    quote: str = Field(
        ...,
        description="Short verbatim excerpt from that source chunk supporting the claim.",
    )


class GroundedRAGOutput(BaseModel):
    """Deterministic structured JSON output enforced by Gemini response_format."""

    answer: str = Field(
        ...,
        description=(
            "Grounded answer using inline citation markers like [1], [2]. "
            "If the provided sources do not contain the answer, clearly state that "
            "the uploaded documents do not contain sufficient information."
        ),
    )
    is_grounded: bool = Field(
        ...,
        description="True if the answer is fully supported by the provided sources; False if information is missing.",
    )
    confidence: Literal["high", "medium", "low", "none"] = Field(
        ...,
        description="Confidence in grounding based strictly on retrieved context.",
    )
    citations: list[StructuredCitationRef] = Field(
        default_factory=list,
        description="List of source indices and supporting quotes actually used in the answer.",
    )
    follow_up_questions: list[str] = Field(
        default_factory=list,
        description="Up to 3 concise follow-up questions answerable from the document context.",
    )


# ---------------------------------------------------------------------------
# Health & System Schemas
# ---------------------------------------------------------------------------


class HealthResponse(BaseModel):
    """Service health and configuration readiness summary."""

    status: Literal["ok", "degraded"]
    app_name: str
    version: str
    environment: str
    generation_model: str
    embedding_model: str
    embedding_dimensionality: int
    vector_store_backend: str
    indexed_documents: int
    indexed_chunks: int
    gemini_configured: bool


# ---------------------------------------------------------------------------
# Document Management Schemas
# ---------------------------------------------------------------------------


class DocumentUploadResponse(BaseModel):
    """Response returned after successfully parsing and indexing a PDF."""

    document_id: str
    filename: str
    title: str | None = None
    page_count: int
    chunk_count: int
    file_size_bytes: int
    sections: list[str] = Field(default_factory=list)
    uploaded_at: datetime
    message: str = "Document processed and indexed successfully."


class DocumentSummary(BaseModel):
    """Compact metadata representation of an indexed PDF document."""

    document_id: str
    filename: str
    title: str | None = None
    page_count: int
    chunk_count: int
    file_size_bytes: int
    sections: list[str] = Field(default_factory=list)
    uploaded_at: datetime


class DocumentListResponse(BaseModel):
    """List of all indexed documents."""

    total: int
    documents: list[DocumentSummary]


class ChunkInspectItem(BaseModel):
    """Detailed chunk view for inspecting indexed document slices."""

    chunk_id: str
    page_number: int
    chunk_index: int
    section_heading: str | None = None
    char_count: int
    token_estimate: int
    text: str


class DocumentDetailResponse(BaseModel):
    """Detailed inspection payload for a single indexed document."""

    document: DocumentSummary
    chunks: list[ChunkInspectItem]


class DocumentDeleteResponse(BaseModel):
    """Confirmation returned after deleting a document and its vectors."""

    document_id: str
    deleted_chunks: int
    message: str = "Document and associated embeddings deleted."


# ---------------------------------------------------------------------------
# Chat & Q&A Schemas
# ---------------------------------------------------------------------------


class CitationOut(BaseModel):
    """Verified citation returned to API consumers and UI."""

    citation_id: int
    document_id: str
    filename: str
    page_number: int
    section_heading: str | None = None
    chunk_id: str
    excerpt: str
    relevance_score: float = Field(..., ge=-1.0, le=1.0)


class ChatQueryRequest(BaseModel):
    """Single-turn stateless RAG query request."""

    question: str = Field(..., min_length=1, max_length=4000)
    document_ids: list[str] | None = Field(
        default=None,
        description="Optional list of document IDs to restrict retrieval scope.",
    )
    top_k: int | None = Field(default=None, ge=1, le=30)
    min_score: float | None = Field(default=None, ge=-1.0, le=1.0)


class ConversationalChatRequest(ChatQueryRequest):
    """Multi-turn conversational RAG request bound to a session_id."""

    session_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        description="Optional existing session ID; a new UUID is generated if omitted.",
    )


class ChatAnswerResponse(BaseModel):
    """Grounded, citation-backed RAG response."""

    session_id: str | None = None
    question: str
    answer: str
    is_grounded: bool
    confidence: Literal["high", "medium", "low", "none"]
    citations: list[CitationOut] = Field(default_factory=list)
    follow_up_questions: list[str] = Field(default_factory=list)
    retrieved_chunks_count: int
    model: str
    latency_ms: float


class SessionTurnOut(BaseModel):
    """One turn in a conversation session history."""

    role: Literal["user", "assistant"]
    content: str
    timestamp: datetime
    citations: list[CitationOut] = Field(default_factory=list)


class SessionHistoryResponse(BaseModel):
    """Full conversation history for a session."""

    session_id: str
    turn_count: int
    turns: list[SessionTurnOut]


class SessionDeleteResponse(BaseModel):
    """Confirmation after clearing a conversation session."""

    session_id: str
    cleared: bool
    message: str
