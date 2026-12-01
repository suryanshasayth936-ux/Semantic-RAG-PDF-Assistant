"""FastAPI application factory, lifespan wiring, middleware, and UI serving."""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import chat, documents, health
from app.core.config import Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging, get_logger
from app.services.embedding_service import EmbeddingService
from app.services.pdf_processor import PDFProcessor
from app.services.rag_engine import RAGEngine
from app.services.session_memory import SessionMemoryManager
from app.services.vector_store import create_vector_store

logger = get_logger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build and configure a FastAPI application instance."""
    resolved_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        configure_logging(
            level=resolved_settings.log_level,
            log_format=resolved_settings.log_format,
        )
        resolved_settings.ensure_directories()

        pdf_processor = PDFProcessor(
            chunk_size=resolved_settings.chunk_size,
            chunk_overlap=resolved_settings.chunk_overlap,
        )
        embedding_service = EmbeddingService(
            api_key=resolved_settings.gemini_api_key,
            model=resolved_settings.gemini_embedding_model,
            dimensionality=resolved_settings.embedding_dimensionality,
            batch_size=resolved_settings.embedding_batch_size,
            max_retries=resolved_settings.embedding_max_retries,
            retry_base_delay=resolved_settings.embedding_retry_base_delay,
        )
        vector_store = create_vector_store(
            backend=resolved_settings.vector_store_backend,
            store_dir=resolved_settings.vector_store_dir,
            dimension=resolved_settings.embedding_dimensionality,
        )
        session_memory = SessionMemoryManager(
            max_turns=resolved_settings.session_max_turns,
            ttl_seconds=resolved_settings.session_ttl_seconds,
        )
        rag_engine = RAGEngine(
            embedding_service=embedding_service,
            vector_store=vector_store,
            session_memory=session_memory,
            api_key=resolved_settings.gemini_api_key,
            generation_model=resolved_settings.gemini_generation_model,
            temperature=resolved_settings.generation_temperature,
            max_output_tokens=resolved_settings.generation_max_output_tokens,
            default_top_k=resolved_settings.default_top_k,
            min_similarity_score=resolved_settings.min_similarity_score,
            max_context_chars=resolved_settings.max_context_chars,
        )

        app_instance.state.settings = resolved_settings
        app_instance.state.pdf_processor = pdf_processor
        app_instance.state.embedding_service = embedding_service
        app_instance.state.vector_store = vector_store
        app_instance.state.session_memory = session_memory
        app_instance.state.rag_engine = rag_engine

        logger.info(
            "Started %s v%s (backend=%s, model=%s, embeddings=%s)",
            resolved_settings.app_name,
            resolved_settings.app_version,
            vector_store.backend_name,
            resolved_settings.gemini_generation_model,
            resolved_settings.gemini_embedding_model,
        )
        yield
        logger.info("Shutting down %s", resolved_settings.app_name)

    app = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        description=(
            "Production-grade Retrieval-Augmented Generation (RAG) API powered by "
            "Google GenAI SDK, Gemini vector embeddings, and structured citation-backed Q&A."
        ),
        lifespan=lifespan,
    )

    allow_credentials = "*" not in resolved_settings.cors_origins
    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins,
        allow_credentials=allow_credentials,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    register_exception_handlers(app)

    app.include_router(health.router, prefix="/api/v1")
    app.include_router(documents.router, prefix="/api/v1")
    app.include_router(chat.router, prefix="/api/v1")

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def serve_ui():
        index_file = STATIC_DIR / "index.html"
        if index_file.exists():
            return FileResponse(index_file)
        return {"message": f"{resolved_settings.app_name} is running. Visit /docs for OpenAPI."}

    return app


app = create_app()
