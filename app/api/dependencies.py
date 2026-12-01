"""FastAPI dependency injection providers backed by application state."""

from fastapi import Request

from app.core.config import Settings, get_settings
from app.services.embedding_service import EmbeddingService
from app.services.pdf_processor import PDFProcessor
from app.services.rag_engine import RAGEngine
from app.services.session_memory import SessionMemoryManager
from app.services.vector_store import BaseVectorStore


def get_app_settings(request: Request) -> Settings:
    """Return active Settings from app state or fallback cache."""
    return getattr(request.app.state, "settings", None) or get_settings()


def get_pdf_processor(request: Request) -> PDFProcessor:
    """Return initialized PDFProcessor instance."""
    return request.app.state.pdf_processor


def get_embedding_service(request: Request) -> EmbeddingService:
    """Return initialized EmbeddingService instance."""
    return request.app.state.embedding_service


def get_vector_store(request: Request) -> BaseVectorStore:
    """Return initialized BaseVectorStore instance."""
    return request.app.state.vector_store


def get_session_memory(request: Request) -> SessionMemoryManager:
    """Return initialized SessionMemoryManager instance."""
    return request.app.state.session_memory


def get_rag_engine(request: Request) -> RAGEngine:
    """Return initialized RAGEngine instance."""
    return request.app.state.rag_engine
