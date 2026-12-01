"""Health check and system status endpoints."""

from fastapi import APIRouter, Depends

from app.api.dependencies import get_app_settings, get_vector_store
from app.core.config import Settings
from app.models.schemas import HealthResponse
from app.services.vector_store import BaseVectorStore

router = APIRouter(prefix="/health", tags=["Health"])


@router.get("", response_model=HealthResponse, summary="Check API and vector store readiness")
async def health_check(
    settings: Settings = Depends(get_app_settings),
    vector_store: BaseVectorStore = Depends(get_vector_store),
) -> HealthResponse:
    """Return system status, model configuration, and indexed corpus metrics."""
    gemini_ready = bool(settings.gemini_api_key and settings.gemini_api_key.strip())
    docs = vector_store.list_documents()
    return HealthResponse(
        status="ok" if gemini_ready else "degraded",
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
        generation_model=settings.gemini_generation_model,
        embedding_model=settings.gemini_embedding_model,
        embedding_dimensionality=settings.embedding_dimensionality,
        vector_store_backend=vector_store.backend_name,
        indexed_documents=len(docs),
        indexed_chunks=vector_store.count_chunks(),
        gemini_configured=gemini_ready,
    )
