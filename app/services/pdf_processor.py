"""PDF extraction, heading detection, cleaning, and overlap-aware semantic chunking."""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from app.core.exceptions import InvalidPDFError
from app.core.logging import get_logger
from app.models.domain import DocumentChunk

logger = get_logger(__name__)

_NUMBERED_HEADING_RE = re.compile(
    r"^(?:chapter|section|part|appendix)?\s*(?:\d+(?:\.\d+)*\.?|[IVXLC]+\.)\s+[A-Z][^\n]{1,90}$",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


@dataclass(slots=True)
class ExtractedPage:
    """Cleaned text and detected headings for a single PDF page."""

    page_number: int
    text: str
    headings: list[str]


@dataclass(slots=True)
class ProcessedPDF:
    """Result of parsing and chunking a PDF file."""

    title: str | None
    page_count: int
    sections: list[str]
    chunks: list[DocumentChunk]


class PDFProcessor:
    """Extracts page-aware, section-tagged chunks from PDF documents."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200) -> None:
        if chunk_size < 50:
            raise ValueError("chunk_size must be at least 50 characters")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def process_file(
        self,
        file_path: Path,
        document_id: str,
        filename: str,
    ) -> ProcessedPDF:
        """Read a PDF from disk and return metadata plus chunked text."""
        try:
            doc = pymupdf.open(str(file_path))
        except Exception as exc:
            raise InvalidPDFError(
                f"Unable to open PDF '{filename}': {exc}",
                details={"filename": filename},
            ) from exc

        try:
            return self._process_fitz_doc(doc, document_id=document_id, filename=filename)
        finally:
            doc.close()

    def process_bytes(
        self,
        data: bytes,
        document_id: str,
        filename: str,
    ) -> ProcessedPDF:
        """Read PDF bytes in memory and return metadata plus chunked text."""
        if not data or b"%PDF-" not in data[:1024]:
            raise InvalidPDFError(
                f"File '{filename}' is not a valid PDF document.",
                details={"filename": filename},
            )

        try:
            doc = pymupdf.open(stream=data, filetype="pdf")
        except Exception as exc:
            raise InvalidPDFError(
                f"Unable to parse PDF '{filename}': {exc}",
                details={"filename": filename},
            ) from exc

        try:
            return self._process_fitz_doc(doc, document_id=document_id, filename=filename)
        finally:
            doc.close()

    def _process_fitz_doc(
        self,
        doc: pymupdf.Document,
        document_id: str,
        filename: str,
    ) -> ProcessedPDF:
        if doc.is_encrypted and not doc.authenticate(""):
            raise InvalidPDFError(
                f"PDF '{filename}' is password-protected and cannot be read.",
                details={"filename": filename},
            )

        page_count = len(doc)
        if page_count == 0:
            raise InvalidPDFError(
                f"PDF '{filename}' contains zero pages.",
                details={"filename": filename},
            )

        raw_title = (doc.metadata or {}).get("title") or ""
        title = raw_title.strip() or None

        pages: list[ExtractedPage] = []
        for idx in range(page_count):
            page = doc[idx]
            extracted = self._extract_page(page, page_number=idx + 1)
            if extracted.text:
                pages.append(extracted)

        if not pages:
            raise InvalidPDFError(
                f"PDF '{filename}' contains no extractable text (scanned images without OCR are not supported).",
                details={"filename": filename, "page_count": page_count},
            )

        chunks: list[DocumentChunk] = []
        discovered_sections: list[str] = []
        active_heading: str | None = None
        global_chunk_index = 0

        for page_data in pages:
            for heading in page_data.headings:
                if heading not in discovered_sections:
                    discovered_sections.append(heading)

            # Split page into heading-aware segments when multiple headings appear on a page
            segments = self._split_by_headings(
                page_data.text,
                page_data.headings,
                initial_heading=active_heading,
            )

            for seg_heading, seg_text in segments:
                if seg_heading:
                    active_heading = seg_heading

                text_slices = self.split_text(seg_text)
                for slice_text in text_slices:
                    chunk_id = f"{document_id}_p{page_data.page_number}_c{global_chunk_index}"
                    chunks.append(
                        DocumentChunk(
                            chunk_id=chunk_id,
                            document_id=document_id,
                            filename=filename,
                            page_number=page_data.page_number,
                            chunk_index=global_chunk_index,
                            section_heading=active_heading,
                            text=slice_text,
                            metadata={
                                "page_number": page_data.page_number,
                                "section_heading": active_heading or "",
                                "filename": filename,
                            },
                        )
                    )
                    global_chunk_index += 1

        if title is None and discovered_sections:
            title = discovered_sections[0]

        logger.info(
            "Processed PDF '%s' (%d pages -> %d chunks, %d sections)",
            filename,
            page_count,
            len(chunks),
            len(discovered_sections),
        )
        return ProcessedPDF(
            title=title,
            page_count=page_count,
            sections=discovered_sections,
            chunks=chunks,
        )

    def _extract_page(self, page: pymupdf.Page, page_number: int) -> ExtractedPage:
        """Extract cleaned text and heuristic/font-based headings from one page."""
        page_dict = page.get_text("dict")
        span_sizes: list[float] = []
        lines_info: list[tuple[str, float, bool]] = []

        for block in page_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                spans = line.get("spans", [])
                line_text = "".join(span.get("text", "") for span in spans).strip()
                if not line_text:
                    continue
                sizes = [float(span.get("size", 11.0)) for span in spans if span.get("text", "").strip()]
                flags = [int(span.get("flags", 0)) for span in spans if span.get("text", "").strip()]
                avg_size = sum(sizes) / len(sizes) if sizes else 11.0
                # PyMuPDF bit 4 (16) indicates bold font
                is_bold = any(bool(flag & 16) for flag in flags)
                span_sizes.extend(sizes)
                lines_info.append((line_text, avg_size, is_bold))

        median_size = statistics.median(span_sizes) if span_sizes else 11.0
        headings: list[str] = []
        for line_text, avg_size, is_bold in lines_info:
            if self._is_heading_candidate(line_text, avg_size, median_size, is_bold):
                cleaned_h = self._clean_line(line_text)
                if cleaned_h and cleaned_h not in headings:
                    headings.append(cleaned_h)

        raw_text = page.get_text("text")
        cleaned_text = self._clean_text(raw_text)
        return ExtractedPage(page_number=page_number, text=cleaned_text, headings=headings)

    @staticmethod
    def _is_heading_candidate(
        text: str,
        font_size: float,
        median_size: float,
        is_bold: bool,
    ) -> bool:
        """Determine whether a line is likely a section or chapter heading."""
        if len(text) < 3 or len(text) > 100:
            return False
        if text.endswith((".", ",", ";")) and not _NUMBERED_HEADING_RE.match(text):
            return False
        if _NUMBERED_HEADING_RE.match(text):
            return True
        if font_size >= median_size * 1.18:
            return True
        if is_bold and len(text.split()) <= 10 and text[0].isupper():
            return True
        if text.isupper() and 2 <= len(text.split()) <= 8:
            return True
        return False

    @staticmethod
    def _clean_line(text: str) -> str:
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def _clean_text(text: str) -> str:
        """Normalize PDF whitespace, fix hyphenated line wraps, keep paragraphs."""
        if not text:
            return ""
        # Normalize line endings
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        # Remove soft hyphens and rejoin end-of-line hyphenation
        text = text.replace("\u00ad", "")
        text = re.sub(r"([A-Za-z])-\n([a-z])", r"\1\2", text)
        # Collapse runs of spaces/tabs
        text = re.sub(r"[ \t]+", " ", text)
        # Collapse 3+ newlines into paragraph separator
        text = re.sub(r"\n{3,}", "\n\n", text)
        # Trim whitespace per line while keeping paragraph breaks
        lines = [line.strip() for line in text.split("\n")]
        cleaned_lines: list[str] = []
        for line in lines:
            if line == "" and (not cleaned_lines or cleaned_lines[-1] == ""):
                continue
            cleaned_lines.append(line)
        return "\n".join(cleaned_lines).strip()

    @staticmethod
    def _split_by_headings(
        text: str,
        headings: list[str],
        initial_heading: str | None,
    ) -> list[tuple[str | None, str]]:
        """Group page text under the nearest preceding heading on that page."""
        if not headings:
            return [(initial_heading, text)]

        heading_set = set(headings)
        segments: list[tuple[str | None, str]] = []
        current_heading = initial_heading
        buffer: list[str] = []

        for line in text.split("\n"):
            stripped = re.sub(r"\s+", " ", line).strip()
            if stripped in heading_set:
                if buffer:
                    joined = "\n".join(buffer).strip()
                    if joined:
                        segments.append((current_heading, joined))
                    buffer = []
                current_heading = stripped
                buffer.append(stripped)
            else:
                buffer.append(line)

        if buffer:
            joined = "\n".join(buffer).strip()
            if joined:
                segments.append((current_heading, joined))

        return segments or [(initial_heading, text)]

    def split_text(self, text: str) -> list[str]:
        """Recursively split text into semantically coherent chunks with overlap."""
        text = text.strip()
        if not text:
            return []
        if len(text) <= self.chunk_size:
            return [text]

        units = self._split_into_units(text)
        chunks: list[str] = []
        current_parts: list[str] = []
        current_len = 0

        for unit in units:
            unit_len = len(unit)
            sep_len = 1 if current_parts else 0

            if current_len + sep_len + unit_len <= self.chunk_size:
                current_parts.append(unit)
                current_len += sep_len + unit_len
                continue

            if current_parts:
                chunk_str = " ".join(current_parts).strip()
                if chunk_str:
                    chunks.append(chunk_str)

                # Build overlap tail from the end of the flushed chunk
                overlap_parts: list[str] = []
                overlap_len = 0
                if self.chunk_overlap > 0:
                    for prev in reversed(current_parts):
                        extra = len(prev) + (1 if overlap_parts else 0)
                        if overlap_len + extra <= self.chunk_overlap:
                            overlap_parts.insert(0, prev)
                            overlap_len += extra
                        else:
                            break
                    # Guarantee progress if overlap alone would exceed space for next unit
                    if not overlap_parts and len(chunk_str) > 0:
                        tail = chunk_str[-self.chunk_overlap :].lstrip()
                        if tail:
                            overlap_parts = [tail]
                            overlap_len = len(tail)

                current_parts = overlap_parts
                current_len = overlap_len

            # If a single unit exceeds chunk_size, split by character window
            if unit_len > self.chunk_size:
                if current_parts:
                    joined = " ".join(current_parts).strip()
                    if joined and (not chunks or chunks[-1] != joined):
                        chunks.append(joined)
                    current_parts = []
                    current_len = 0
                step = max(1, self.chunk_size - self.chunk_overlap)
                for start in range(0, unit_len, step):
                    piece = unit[start : start + self.chunk_size].strip()
                    if piece:
                        chunks.append(piece)
                continue

            # Ensure combined overlap + unit fits within chunk_size
            while current_parts and current_len + 1 + unit_len > self.chunk_size:
                removed = current_parts.pop(0)
                current_len = sum(len(p) for p in current_parts) + max(0, len(current_parts) - 1)
                if not current_parts:
                    current_len = 0
                    break
                _ = removed

            current_parts.append(unit)
            current_len = sum(len(p) for p in current_parts) + max(0, len(current_parts) - 1)

        if current_parts:
            final_chunk = " ".join(current_parts).strip()
            if final_chunk and (not chunks or chunks[-1] != final_chunk):
                chunks.append(final_chunk)

        return chunks

    def _split_into_units(self, text: str) -> list[str]:
        """Break text hierarchically: paragraphs -> lines -> sentences -> words."""
        units: list[str] = []
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        for para in paragraphs:
            if len(para) <= self.chunk_size:
                units.append(re.sub(r"\s+", " ", para))
                continue

            lines = [ln.strip() for ln in para.split("\n") if ln.strip()]
            for line in lines:
                if len(line) <= self.chunk_size:
                    units.append(line)
                    continue

                sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(line) if s.strip()]
                for sentence in sentences:
                    if len(sentence) <= self.chunk_size:
                        units.append(sentence)
                    else:
                        words = sentence.split()
                        units.extend(words)
        return units
