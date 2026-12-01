"""Modular persistent vector store repository with FAISS and NumPy backends."""

from __future__ import annotations

import json
import threading
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from app.core.exceptions import VectorStoreError
from app.core.logging import get_logger
from app.models.domain import DocumentChunk, DocumentRecord, RetrievalResult

logger = get_logger(__name__)

try:
    import faiss  # type: ignore

    FAISS_AVAILABLE = True
except ImportError:  # pragma: no cover - covered via NumpyVectorStore tests
    faiss = None
    FAISS_AVAILABLE = False


class BaseVectorStore(ABC):
    """Repository interface for persistent chunk vectors and document metadata."""

    backend_name: str = "base"

    @abstractmethod
    def upsert_document(
        self,
        document: DocumentRecord,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> None:
        """Persist a document record, its chunks, and their embedding vectors."""

    @abstractmethod
    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        document_ids: list[str] | None = None,
        min_score: float = 0.0,
    ) -> list[RetrievalResult]:
        """Return top-k most similar chunks ordered by descending cosine similarity."""

    @abstractmethod
    def delete_document(self, document_id: str) -> int:
        """Delete a document and all of its chunks/vectors. Returns deleted chunk count."""

    @abstractmethod
    def list_documents(self) -> list[DocumentRecord]:
        """Return all indexed documents sorted by newest first."""

    @abstractmethod
    def get_document(self, document_id: str) -> DocumentRecord | None:
        """Return document metadata by ID, or None if not found."""

    @abstractmethod
    def get_document_chunks(self, document_id: str) -> list[DocumentChunk]:
        """Return all chunks belonging to a document sorted by chunk_index."""

    @abstractmethod
    def count_chunks(self) -> int:
        """Return total number of indexed chunks."""


class _BaseLocalPersistentStore(BaseVectorStore):
    """Shared atomic JSON metadata persistence for local vector store backends."""

    def __init__(self, store_dir: Path, dimension: int) -> None:
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.dimension = dimension
        self._lock = threading.RLock()

        self._docs_path = self.store_dir / "documents.json"
        self._chunks_path = self.store_dir / "chunks.json"

        self._documents: dict[str, DocumentRecord] = {}
        self._chunks: list[DocumentChunk] = []

    @staticmethod
    def _atomic_write_json(path: Path, payload: Any) -> None:
        tmp_path = path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_path.replace(path)

    def _serialize_documents(self) -> list[dict[str, Any]]:
        return [
            {
                "document_id": doc.document_id,
                "filename": doc.filename,
                "page_count": doc.page_count,
                "chunk_count": doc.chunk_count,
                "file_size_bytes": doc.file_size_bytes,
                "file_path": doc.file_path,
                "title": doc.title,
                "sections": doc.sections,
                "uploaded_at": doc.uploaded_at.isoformat(),
            }
            for doc in self._documents.values()
        ]

    def _serialize_chunks(self) -> list[dict[str, Any]]:
        return [
            {
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "filename": chunk.filename,
                "page_number": chunk.page_number,
                "chunk_index": chunk.chunk_index,
                "section_heading": chunk.section_heading,
                "text": chunk.text,
                "char_count": chunk.char_count,
                "token_estimate": chunk.token_estimate,
                "metadata": chunk.metadata,
            }
            for chunk in self._chunks
        ]

    def _load_metadata(self) -> None:
        if self._docs_path.exists():
            raw_docs = json.loads(self._docs_path.read_text(encoding="utf-8"))
            self._documents = {
                item["document_id"]: DocumentRecord(
                    document_id=item["document_id"],
                    filename=item["filename"],
                    page_count=int(item["page_count"]),
                    chunk_count=int(item["chunk_count"]),
                    file_size_bytes=int(item["file_size_bytes"]),
                    file_path=item["file_path"],
                    title=item.get("title"),
                    sections=list(item.get("sections", [])),
                    uploaded_at=datetime.fromisoformat(item["uploaded_at"]),
                )
                for item in raw_docs
            }

        if self._chunks_path.exists():
            raw_chunks = json.loads(self._chunks_path.read_text(encoding="utf-8"))
            self._chunks = [
                DocumentChunk(
                    chunk_id=item["chunk_id"],
                    document_id=item["document_id"],
                    filename=item["filename"],
                    page_number=int(item["page_number"]),
                    chunk_index=int(item["chunk_index"]),
                    section_heading=item.get("section_heading"),
                    text=item["text"],
                    char_count=int(item.get("char_count", len(item["text"]))),
                    token_estimate=int(item.get("token_estimate", max(1, len(item["text"]) // 4))),
                    metadata=dict(item.get("metadata", {})),
                )
                for item in raw_chunks
            ]

    def _save_metadata(self) -> None:
        self._atomic_write_json(self._docs_path, self._serialize_documents())
        self._atomic_write_json(self._chunks_path, self._serialize_chunks())

    @staticmethod
    def _normalize_matrix(vectors: np.ndarray) -> np.ndarray:
        if vectors.size == 0:
            return vectors.astype(np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms > 0.0, norms, 1.0)
        return (vectors / norms).astype(np.float32)

    @staticmethod
    def _normalize_query(vector: list[float]) -> np.ndarray:
        arr = np.asarray(vector, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        if norm > 0.0:
            arr = arr / norm
        return arr

    def list_documents(self) -> list[DocumentRecord]:
        with self._lock:
            return sorted(
                self._documents.values(),
                key=lambda d: d.uploaded_at,
                reverse=True,
            )

    def get_document(self, document_id: str) -> DocumentRecord | None:
        with self._lock:
            return self._documents.get(document_id)

    def get_document_chunks(self, document_id: str) -> list[DocumentChunk]:
        with self._lock:
            doc_chunks = [c for c in self._chunks if c.document_id == document_id]
            doc_chunks.sort(key=lambda c: c.chunk_index)
            return doc_chunks

    def count_chunks(self) -> int:
        with self._lock:
            return len(self._chunks)


class FaissVectorStore(_BaseLocalPersistentStore):
    """FAISS IndexFlatIP persistent vector store using exact cosine similarity."""

    backend_name = "faiss"

    def __init__(self, store_dir: Path, dimension: int = 768) -> None:
        if not FAISS_AVAILABLE:
            raise VectorStoreError("faiss-cpu is not installed in the current environment.")
        super().__init__(store_dir=store_dir, dimension=dimension)
        self._index_path = self.store_dir / "index.faiss"
        self._index: Any = faiss.IndexFlatIP(self.dimension)
        self._load_state()

    def _load_state(self) -> None:
        with self._lock:
            self._load_metadata()
            if self._index_path.exists():
                loaded_index = faiss.read_index(str(self._index_path))
                if loaded_index.d != self.dimension:
                    logger.warning(
                        "Persisted FAISS index dimension (%d) differs from configured (%d); using persisted dimension.",
                        loaded_index.d,
                        self.dimension,
                    )
                    self.dimension = loaded_index.d
                self._index = loaded_index
            elif self._chunks:
                logger.warning("Metadata found without FAISS index; resetting orphaned chunk metadata.")
                self._chunks = []
                self._documents = {}
                self._save_metadata()

    def _persist_index(self) -> None:
        tmp_path = self._index_path.with_suffix(".faiss.tmp")
        faiss.write_index(self._index, str(tmp_path))
        tmp_path.replace(self._index_path)

    def upsert_document(
        self,
        document: DocumentRecord,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> None:
        if len(chunks) != len(embeddings):
            raise VectorStoreError("Chunks and embeddings counts must match.")
        if not chunks:
            raise VectorStoreError("Cannot index a document with zero chunks.")

        matrix = self._normalize_matrix(np.asarray(embeddings, dtype=np.float32))
        if matrix.ndim != 2 or matrix.shape[1] != self.dimension:
            raise VectorStoreError(
                f"Embedding dimension mismatch: expected {self.dimension}, got {matrix.shape[1] if matrix.ndim == 2 else 'invalid'}."
            )

        with self._lock:
            if document.document_id in self._documents:
                self._remove_document_unlocked(document.document_id)

            self._index.add(matrix)
            self._chunks.extend(chunks)
            self._documents[document.document_id] = document
            self._persist_index()
            self._save_metadata()
            logger.info(
                "FAISS indexed document '%s' (%d chunks, total=%d)",
                document.document_id,
                len(chunks),
                len(self._chunks),
            )

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        document_ids: list[str] | None = None,
        min_score: float = 0.0,
    ) -> list[RetrievalResult]:
        with self._lock:
            if self._index.ntotal == 0 or not self._chunks:
                return []

            q = self._normalize_query(query_embedding)
            if q.shape[0] != self.dimension:
                raise VectorStoreError(
                    f"Query embedding dimension mismatch: expected {self.dimension}, got {q.shape[0]}."
                )

            allowed_docs = set(document_ids) if document_ids else None
            # Fetch extra candidates when filtering by document_ids
            candidate_k = self._index.ntotal if allowed_docs else min(top_k, self._index.ntotal)
            scores, indices = self._index.search(q.reshape(1, -1), candidate_k)

            results: list[RetrievalResult] = []
            for score_val, idx in zip(scores[0], indices[0]):
                if idx < 0 or idx >= len(self._chunks):
                    continue
                score = float(score_val)
                if score < min_score:
                    continue
                chunk = self._chunks[idx]
                if allowed_docs is not None and chunk.document_id not in allowed_docs:
                    continue
                results.append(RetrievalResult(chunk=chunk, score=score))
                if len(results) >= top_k:
                    break
            return results

    def delete_document(self, document_id: str) -> int:
        with self._lock:
            if document_id not in self._documents:
                return 0
            deleted = self._remove_document_unlocked(document_id)
            self._persist_index()
            self._save_metadata()
            return deleted

    def _remove_document_unlocked(self, document_id: str) -> int:
        keep_indices: list[int] = []
        kept_chunks: list[DocumentChunk] = []
        deleted = 0

        for idx, chunk in enumerate(self._chunks):
            if chunk.document_id == document_id:
                deleted += 1
            else:
                keep_indices.append(idx)
                kept_chunks.append(chunk)

        new_index = faiss.IndexFlatIP(self.dimension)
        if keep_indices and self._index.ntotal > 0:
            vectors = np.vstack([self._index.reconstruct(i) for i in keep_indices]).astype(np.float32)
            new_index.add(vectors)

        self._index = new_index
        self._chunks = kept_chunks
        self._documents.pop(document_id, None)
        return deleted


class NumpyVectorStore(_BaseLocalPersistentStore):
    """Pure-NumPy persistent cosine similarity store (dependency-light fallback)."""

    backend_name = "numpy"

    def __init__(self, store_dir: Path, dimension: int = 768) -> None:
        super().__init__(store_dir=store_dir, dimension=dimension)
        self._vectors_path = self.store_dir / "vectors.npy"
        self._vectors: np.ndarray = np.empty((0, self.dimension), dtype=np.float32)
        self._load_state()

    def _load_state(self) -> None:
        with self._lock:
            self._load_metadata()
            if self._vectors_path.exists():
                loaded = np.load(self._vectors_path)
                if loaded.ndim == 2 and loaded.shape[1] > 0:
                    self.dimension = loaded.shape[1]
                    self._vectors = loaded.astype(np.float32)

    def _persist_vectors(self) -> None:
        tmp_path = self._vectors_path.with_suffix(".tmp.npy")
        np.save(tmp_path, self._vectors)
        tmp_path.replace(self._vectors_path)

    def upsert_document(
        self,
        document: DocumentRecord,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> None:
        if len(chunks) != len(embeddings):
            raise VectorStoreError("Chunks and embeddings counts must match.")
        if not chunks:
            raise VectorStoreError("Cannot index a document with zero chunks.")

        matrix = self._normalize_matrix(np.asarray(embeddings, dtype=np.float32))
        if matrix.ndim != 2 or matrix.shape[1] != self.dimension:
            raise VectorStoreError(
                f"Embedding dimension mismatch: expected {self.dimension}, got {matrix.shape[1] if matrix.ndim == 2 else 'invalid'}."
            )

        with self._lock:
            if document.document_id in self._documents:
                self._remove_document_unlocked(document.document_id)

            if self._vectors.size == 0:
                self._vectors = matrix
            else:
                self._vectors = np.vstack([self._vectors, matrix])

            self._chunks.extend(chunks)
            self._documents[document.document_id] = document
            self._persist_vectors()
            self._save_metadata()

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        document_ids: list[str] | None = None,
        min_score: float = 0.0,
    ) -> list[RetrievalResult]:
        with self._lock:
            if self._vectors.shape[0] == 0 or not self._chunks:
                return []

            q = self._normalize_query(query_embedding)
            if q.shape[0] != self.dimension:
                raise VectorStoreError(
                    f"Query embedding dimension mismatch: expected {self.dimension}, got {q.shape[0]}."
                )

            scores = self._vectors @ q
            allowed_docs = set(document_ids) if document_ids else None
            ranked_indices = np.argsort(-scores)

            results: list[RetrievalResult] = []
            for idx in ranked_indices:
                score = float(scores[idx])
                if score < min_score:
                    break
                chunk = self._chunks[int(idx)]
                if allowed_docs is not None and chunk.document_id not in allowed_docs:
                    continue
                results.append(RetrievalResult(chunk=chunk, score=score))
                if len(results) >= top_k:
                    break
            return results

    def delete_document(self, document_id: str) -> int:
        with self._lock:
            if document_id not in self._documents:
                return 0
            deleted = self._remove_document_unlocked(document_id)
            self._persist_vectors()
            self._save_metadata()
            return deleted

    def _remove_document_unlocked(self, document_id: str) -> int:
        keep_mask: list[bool] = []
        kept_chunks: list[DocumentChunk] = []
        deleted = 0

        for chunk in self._chunks:
            if chunk.document_id == document_id:
                keep_mask.append(False)
                deleted += 1
            else:
                keep_mask.append(True)
                kept_chunks.append(chunk)

        if self._vectors.shape[0] > 0:
            mask_arr = np.asarray(keep_mask, dtype=bool)
            self._vectors = self._vectors[mask_arr] if np.any(mask_arr) else np.empty((0, self.dimension), dtype=np.float32)

        self._chunks = kept_chunks
        self._documents.pop(document_id, None)
        return deleted


def create_vector_store(
    backend: str,
    store_dir: Path,
    dimension: int = 768,
) -> BaseVectorStore:
    """Instantiate the configured vector store repository implementation."""
    normalized = backend.lower().strip()
    if normalized == "auto":
        if FAISS_AVAILABLE:
            return FaissVectorStore(store_dir=store_dir, dimension=dimension)
        return NumpyVectorStore(store_dir=store_dir, dimension=dimension)
    if normalized == "faiss":
        return FaissVectorStore(store_dir=store_dir, dimension=dimension)
    if normalized == "numpy":
        return NumpyVectorStore(store_dir=store_dir, dimension=dimension)
    raise VectorStoreError(
        f"Unsupported vector store backend '{backend}'. Choose 'auto', 'faiss', or 'numpy'."
    )
