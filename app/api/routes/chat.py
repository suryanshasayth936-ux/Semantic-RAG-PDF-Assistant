"""Single-turn Q&A, multi-turn conversational RAG, streaming, and session endpoints."""

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from app.api.dependencies import get_rag_engine, get_session_memory
from app.models.domain import Citation
from app.models.schemas import (
    ChatAnswerResponse,
    ChatQueryRequest,
    CitationOut,
    ConversationalChatRequest,
    SessionDeleteResponse,
    SessionHistoryResponse,
    SessionTurnOut,
)
from app.services.rag_engine import RAGAnswerResult, RAGEngine
from app.services.session_memory import SessionMemoryManager

router = APIRouter(prefix="/chat", tags=["Chat & Q&A"])


def _serialize_citations(citations: list[Citation]) -> list[CitationOut]:
    return [
        CitationOut(
            citation_id=c.citation_id,
            document_id=c.document_id,
            filename=c.filename,
            page_number=c.page_number,
            section_heading=c.section_heading,
            chunk_id=c.chunk_id,
            excerpt=c.excerpt,
            relevance_score=c.relevance_score,
        )
        for c in citations
    ]


def _serialize_answer(result: RAGAnswerResult) -> ChatAnswerResponse:
    return ChatAnswerResponse(
        session_id=result.session_id,
        question=result.question,
        answer=result.answer,
        is_grounded=result.is_grounded,
        confidence=result.confidence,  # type: ignore[arg-type]
        citations=_serialize_citations(result.citations),
        follow_up_questions=result.follow_up_questions,
        retrieved_chunks_count=result.retrieved_chunks_count,
        model=result.model,
        latency_ms=result.latency_ms,
    )


@router.post("/ask", response_model=ChatAnswerResponse, summary="Single-turn grounded PDF Q&A")
async def ask_question(
    payload: ChatQueryRequest,
    rag_engine: RAGEngine = Depends(get_rag_engine),
) -> ChatAnswerResponse:
    """Answer a standalone question grounded strictly in uploaded PDFs."""
    result = await rag_engine.ask(
        question=payload.question,
        document_ids=payload.document_ids,
        top_k=payload.top_k,
        min_score=payload.min_score,
        use_session=False,
    )
    return _serialize_answer(result)


@router.post(
    "/conversational",
    response_model=ChatAnswerResponse,
    summary="Multi-turn conversational RAG with session memory",
)
async def conversational_ask(
    payload: ConversationalChatRequest,
    rag_engine: RAGEngine = Depends(get_rag_engine),
) -> ChatAnswerResponse:
    """Answer a question with persistent session conversation history and citations."""
    result = await rag_engine.ask(
        question=payload.question,
        document_ids=payload.document_ids,
        top_k=payload.top_k,
        min_score=payload.min_score,
        session_id=payload.session_id,
        use_session=True,
    )
    return _serialize_answer(result)


@router.post("/stream", summary="Stream grounded RAG answer via Server-Sent Events (SSE)")
async def stream_answer(
    payload: ConversationalChatRequest,
    rag_engine: RAGEngine = Depends(get_rag_engine),
) -> StreamingResponse:
    """Stream incremental answer tokens and final verified citations over SSE."""
    event_stream = rag_engine.stream_ask(
        question=payload.question,
        document_ids=payload.document_ids,
        top_k=payload.top_k,
        min_score=payload.min_score,
        session_id=payload.session_id,
        use_session=bool(payload.session_id is not None),
    )
    return StreamingResponse(
        event_stream,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get(
    "/sessions/{session_id}",
    response_model=SessionHistoryResponse,
    summary="Retrieve conversation history for a session",
)
async def get_session_history(
    session_id: str,
    session_memory: SessionMemoryManager = Depends(get_session_memory),
) -> SessionHistoryResponse:
    """Return recorded user/assistant turns and citations for the given session_id."""
    turns = session_memory.get_history(session_id)
    return SessionHistoryResponse(
        session_id=session_id,
        turn_count=len(turns),
        turns=[
            SessionTurnOut(
                role=t.role,
                content=t.content,
                timestamp=t.timestamp,
                citations=_serialize_citations(t.citations),
            )
            for t in turns
        ],
    )


@router.delete(
    "/sessions/{session_id}",
    response_model=SessionDeleteResponse,
    summary="Clear conversation history for a session",
)
async def clear_session_history(
    session_id: str,
    session_memory: SessionMemoryManager = Depends(get_session_memory),
) -> SessionDeleteResponse:
    """Clear stored conversation turns for a session_id."""
    cleared = session_memory.clear_session(session_id)
    return SessionDeleteResponse(
        session_id=session_id,
        cleared=cleared,
        message="Session cleared." if cleared else "Session was not found or already expired.",
    )
