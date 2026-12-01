"""Internal domain models independent of HTTP transport."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal


@dataclass(slots=True)
class DocumentChunk:
    """A semantically bounded, page-aware text chunk extracted from a PDF."""

    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    chunk_index: int
    text: str
    section_heading: str | None = None
    char_count: int = 0
    token_estimate: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.char_count == 0:
            self.char_count = len(self.text)
        if self.token_estimate == 0:
            self.token_estimate = max(1, len(self.text) // 4)


@dataclass(slots=True)
class DocumentRecord:
    """Persisted metadata describing an ingested PDF document."""

    document_id: str
    filename: str
    page_count: int
    chunk_count: int
    file_size_bytes: int
    file_path: str
    title: str | None = None
    sections: list[str] = field(default_factory=list)
    uploaded_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass(slots=True)
class RetrievalResult:
    """A retrieved chunk paired with its cosine similarity score."""

    chunk: DocumentChunk
    score: float


@dataclass(slots=True)
class Citation:
    """Resolved citation linking an answer claim back to a PDF page and chunk."""

    citation_id: int
    document_id: str
    filename: str
    page_number: int
    chunk_id: str
    excerpt: str
    relevance_score: float
    section_heading: str | None = None


@dataclass(slots=True)
class ConversationTurn:
    """A single user or assistant turn stored in session memory."""

    role: Literal["user", "assistant"]
    content: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    citations: list[Citation] = field(default_factory=list)
