"""Unit tests for PDF extraction, heading detection, and overlap chunking."""

from __future__ import annotations

import pymupdf
import pytest

from app.core.exceptions import InvalidPDFError
from app.services.pdf_processor import PDFProcessor
from tests.conftest import build_sample_pdf_bytes


def test_extracts_exact_page_numbers_and_headings() -> None:
    pdf_bytes = build_sample_pdf_bytes()
    processor = PDFProcessor(chunk_size=500, chunk_overlap=100)

    processed = processor.process_bytes(
        data=pdf_bytes,
        document_id="doc-1",
        filename="quarterly_report.pdf",
    )

    assert processed.page_count == 2
    assert len(processed.chunks) >= 2
    assert "1. Executive Overview" in processed.sections
    assert "2. Architecture & Security" in processed.sections

    page_1_chunks = [c for c in processed.chunks if c.page_number == 1]
    page_2_chunks = [c for c in processed.chunks if c.page_number == 2]
    assert page_1_chunks
    assert page_2_chunks
    assert page_1_chunks[0].section_heading == "1. Executive Overview"
    assert page_2_chunks[0].section_heading == "2. Architecture & Security"
    assert "$12.4 million" in page_1_chunks[0].text
    assert "AES-256" in page_2_chunks[0].text


def test_chunk_overlap_preserves_continuity() -> None:
    sentences = [
        f"Sentence number {i} discusses semantic retrieval accuracy and token overlap."
        for i in range(1, 15)
    ]
    long_text = " ".join(sentences)
    processor = PDFProcessor(chunk_size=220, chunk_overlap=70)

    chunks = processor.split_text(long_text)

    assert len(chunks) >= 3
    for chunk in chunks:
        assert len(chunk) <= 220

    # Verify consecutive chunks share overlapping trailing/leading words
    for prev_chunk, next_chunk in zip(chunks, chunks[1:]):
        prev_words = prev_chunk.split()
        next_words = next_chunk.split()
        shared = set(prev_words[-8:]) & set(next_words[:8])
        assert shared, f"Expected overlap between '{prev_chunk}' and '{next_chunk}'"


def test_rejects_non_pdf_and_blank_pdf() -> None:
    processor = PDFProcessor(chunk_size=300, chunk_overlap=50)

    with pytest.raises(InvalidPDFError):
        processor.process_bytes(b"not a pdf file", document_id="bad-1", filename="fake.pdf")

    # Create a 1-page PDF with zero text
    blank_doc = pymupdf.open()
    blank_doc.new_page()
    blank_bytes = blank_doc.tobytes()
    blank_doc.close()

    with pytest.raises(InvalidPDFError, match="no extractable text"):
        processor.process_bytes(blank_bytes, document_id="bad-2", filename="blank.pdf")
