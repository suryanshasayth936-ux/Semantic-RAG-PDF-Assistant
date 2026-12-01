"""PDF upload, listing, inspection, and deletion endpoints."""

from __future__ import annotations

import asyncio
import re
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, UploadFile, status

from app.api.dependencies import (
    get_app_settings,
    get_embedding_service,
    get_pdf_processor,
    get_vector_store,
)
from app.core.config import Settings
from app.core.exceptions import DocumentNotFoundError, InvalidPDFError, PayloadTooLargeError
from app.core.logging import get_logger
from app.models.domain import DocumentRecord
from app.models.schemas import (
    ChunkInspectItem,
    DocumentDeleteResponse,
    DocumentDetailResponse,
    DocumentListResponse,
    DocumentSummary,
    DocumentUploadResponse,
)
from app.services.embedding_service import EmbeddingService
from app.services.pdf_processor import PDFProcessor
from app.services.vector_store import BaseVectorStore

logger = get_logger(__name__)

router = APIRouter(prefix="/documents", tags=["Documents"])

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _sanitize_filename(filename: str | None) -> str:
    base = Path(filename or "document.pdf").name
    cleaned = _SAFE_FILENAME_RE.sub("_", base).strip("._")
    if not cleaned:
        cleaned = "document.pdf"
    if not cleaned.lower().endswith(".pdf"):
        cleaned = f"{cleaned}.pdf"
    return cleaned


def _to_summary(doc: DocumentRecord) -> DocumentSummary:
    return DocumentSummary(
        document_id=doc.document_id,
        filename=doc.filename,
        title=doc.title,
        page_count=doc.page_count,
        chunk_count=doc.chunk_count,
        file_size_bytes=doc.file_size_bytes,
        sections=doc.sections,
        uploaded_at=doc.uploaded_at,
    )


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload, parse, chunk, and index a PDF document",
)
async def upload_document(
    file: UploadFile = File(..., description="PDF file to ingest"),
    settings: Settings = Depends(get_app_settings),
    pdf_processor: PDFProcessor = Depends(get_pdf_processor),
    embedding_service: EmbeddingService = Depends(get_embedding_service),
    vector_store: BaseVectorStore = Depends(get_vector_store),
) -> DocumentUploadResponse:
    """Parse an uploaded PDF into page-tagged chunks, embed them, and persist to vector store."""
    raw_name = file.filename or "document.pdf"
    if not raw_name.lower().endswith(".pdf") and file.content_type not in (
        "application/pdf",
        "application/x-pdf",
    ):
        raise InvalidPDFError(
            f"Unsupported file type for '{raw_name}'. Only PDF files are accepted.",
            details={"filename": raw_name, "content_type": file.content_type},
        )

    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    chunks_buf: list[bytes] = []
    total_read = 0
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        total_read += len(chunk)
        if total_read > max_bytes:
            raise PayloadTooLargeError(settings.max_upload_size_mb)
        chunks_buf.append(chunk)
    file_bytes = b"".join(chunks_buf)

    document_id = str(uuid.uuid4())
    safe_name = _sanitize_filename(raw_name)
    settings.ensure_directories()
    stored_path = settings.upload_dir / f"{document_id}_{safe_name}"

    processed = await asyncio.to_thread(
        pdf_processor.process_bytes,
        data=file_bytes,
        document_id=document_id,
        filename=raw_name,
    )

    await asyncio.to_thread(stored_path.write_bytes, file_bytes)
    try:
        chunk_texts = [chunk.text for chunk in processed.chunks]
        chunk_titles = [
            f"{processed.title or raw_name} - {chunk.section_heading}"
            if chunk.section_heading
            else (processed.title or raw_name)
            for chunk in processed.chunks
        ]
        embeddings = await embedding_service.embed_documents(
            texts=chunk_texts,
            titles=chunk_titles,
        )

        record = DocumentRecord(
            document_id=document_id,
            filename=raw_name,
            page_count=processed.page_count,
            chunk_count=len(processed.chunks),
            file_size_bytes=len(file_bytes),
            file_path=str(stored_path),
            title=processed.title,
            sections=processed.sections,
        )
        await asyncio.to_thread(
            vector_store.upsert_document,
            document=record,
            chunks=processed.chunks,
            embeddings=embeddings,
        )
    except Exception:
        # Clean up stored file if embedding or vector indexing failed
        if stored_path.exists():
            stored_path.unlink(missing_ok=True)
        raise

    logger.info("Indexed document '%s' as %s", raw_name, document_id)
    return DocumentUploadResponse(
        document_id=record.document_id,
        filename=record.filename,
        title=record.title,
        page_count=record.page_count,
        chunk_count=record.chunk_count,
        file_size_bytes=record.file_size_bytes,
        sections=record.sections,
        uploaded_at=record.uploaded_at,
    )


@router.get("", response_model=DocumentListResponse, summary="List all indexed PDF documents")
async def list_documents(
    vector_store: BaseVectorStore = Depends(get_vector_store),
) -> DocumentListResponse:
    """Return metadata for all currently indexed PDF documents."""
    docs = vector_store.list_documents()
    return DocumentListResponse(
        total=len(docs),
        documents=[_to_summary(doc) for doc in docs],
    )


@router.get(
    "/{document_id}",
    response_model=DocumentDetailResponse,
    summary="Inspect a document and its indexed chunks",
)
async def get_document_detail(
    document_id: str,
    vector_store: BaseVectorStore = Depends(get_vector_store),
) -> DocumentDetailResponse:
    """Return full document metadata and ordered chunks for inspection."""
    doc = vector_store.get_document(document_id)
    if doc is None:
        raise DocumentNotFoundError(document_id)

    chunks = vector_store.get_document_chunks(document_id)
    return DocumentDetailResponse(
        document=_to_summary(doc),
        chunks=[
            ChunkInspectItem(
                chunk_id=chunk.chunk_id,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                section_heading=chunk.section_heading,
                char_count=chunk.char_count,
                token_estimate=chunk.token_estimate,
                text=chunk.text,
            )
            for chunk in chunks
        ],
    )


@router.delete(
    "/{document_id}",
    response_model=DocumentDeleteResponse,
    summary="Delete a document and its embeddings",
)
async def delete_document(
    document_id: str,
    vector_store: BaseVectorStore = Depends(get_vector_store),
) -> DocumentDeleteResponse:
    """Remove a document's vectors, metadata, and uploaded file from disk."""
    doc = vector_store.get_document(document_id)
    if doc is None:
        raise DocumentNotFoundError(document_id)

    deleted_chunks = await asyncio.to_thread(vector_store.delete_document, document_id)
    stored_path = Path(doc.file_path)
    if stored_path.exists():
        stored_path.unlink(missing_ok=True)

    logger.info("Deleted document %s (%d chunks)", document_id, deleted_chunks)
    return DocumentDeleteResponse(
        document_id=document_id,
        deleted_chunks=deleted_chunks,
    )
