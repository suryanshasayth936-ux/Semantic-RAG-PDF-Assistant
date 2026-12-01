"""Grounded RAG engine using Gemini Interactions API and Structured Outputs."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from google import genai

from app.core.exceptions import ConfigurationError, GenerationServiceError
from app.core.logging import get_logger
from app.models.domain import Citation, RetrievalResult
from app.models.schemas import GroundedRAGOutput
from app.services.embedding_service import EmbeddingService
from app.services.session_memory import SessionMemoryManager
from app.services.vector_store import BaseVectorStore

logger = get_logger(__name__)

_CITATION_TAG_RE = re.compile(r"\[(\d+)\]")

GROUNDED_SYSTEM_INSTRUCTION = (
    "You are a precise, citation-backed document Q&A assistant. "
    "Answer the user's question using ONLY the retrieved PDF excerpts provided in the prompt. "
    "Rules:\n"
    "1. Cite supporting sources inline using bracketed numbers like [1] or [2] that match the numbered context blocks.\n"
    "2. Never invent, extrapolate, or rely on outside knowledge beyond the provided excerpts.\n"
    "3. If the provided excerpts do not contain enough information to answer the question, "
    "set is_grounded=false, confidence='none', citations=[], and clearly state that the uploaded "
    "documents do not contain sufficient information to answer.\n"
    "4. Only include source indices in `citations` that exist in the numbered context blocks and "
    "actually support your answer, accompanied by a short verbatim quote from that block."
)

STREAMING_SYSTEM_INSTRUCTION = (
    "You are a precise, citation-backed document Q&A assistant. "
    "Answer the user's question using ONLY the retrieved PDF excerpts provided in the prompt. "
    "Cite supporting sources inline using bracketed numbers like [1], [2]. "
    "If the excerpts do not contain sufficient information, explicitly state that the uploaded "
    "documents do not contain enough information to answer and do not guess."
)

NO_CONTEXT_MESSAGE = (
    "I could not find relevant information in the uploaded PDF documents to answer this question."
)


@dataclass(slots=True)
class RAGAnswerResult:
    """Internal result produced by the RAG engine before HTTP serialization."""

    question: str
    answer: str
    is_grounded: bool
    confidence: str
    citations: list[Citation] = field(default_factory=list)
    follow_up_questions: list[str] = field(default_factory=list)
    retrieved_chunks_count: int = 0
    model: str = ""
    latency_ms: float = 0.0
    session_id: str | None = None


class RAGEngine:
    """Orchestrates semantic retrieval, prompt grounding, and structured Gemini Q&A."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: BaseVectorStore,
        session_memory: SessionMemoryManager,
        api_key: str,
        generation_model: str = "gemini-4-hydrogen",
        temperature: float = 0.1,
        max_output_tokens: int = 2048,
        default_top_k: int = 5,
        min_similarity_score: float = 0.25,
        max_context_chars: int = 24000,
        client: Any | None = None,
    ) -> None:
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.session_memory = session_memory
        self.api_key = api_key
        self.generation_model = generation_model
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.default_top_k = default_top_k
        self.min_similarity_score = min_similarity_score
        self.max_context_chars = max_context_chars
        self._client = client

    @property
    def client(self) -> Any:
        """Lazily initialize the official Google GenAI client."""
        if self._client is None:
            if not self.api_key:
                raise ConfigurationError(
                    "GEMINI_API_KEY is not configured. Set it in your .env or environment."
                )
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    async def ask(
        self,
        question: str,
        document_ids: list[str] | None = None,
        top_k: int | None = None,
        min_score: float | None = None,
        session_id: str | None = None,
        use_session: bool = False,
    ) -> RAGAnswerResult:
        """Execute end-to-end grounded RAG Q&A returning structured citations."""
        started = time.perf_counter()
        active_session_id: str | None = None
        history_block = ""
        retrieval_query = question

        if use_session:
            active_session_id = self.session_memory.ensure_session(session_id)
            history_block = self.session_memory.format_history_for_prompt(active_session_id)
            retrieval_query = self._contextualize_retrieval_query(question, active_session_id)

        selected_results = await self._retrieve_context(
            query=retrieval_query,
            document_ids=document_ids,
            top_k=top_k or self.default_top_k,
            min_score=self.min_similarity_score if min_score is None else min_score,
        )

        if not selected_results:
            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            result = RAGAnswerResult(
                session_id=active_session_id,
                question=question,
                answer=NO_CONTEXT_MESSAGE,
                is_grounded=False,
                confidence="none",
                citations=[],
                follow_up_questions=[],
                retrieved_chunks_count=0,
                model=self.generation_model,
                latency_ms=latency_ms,
            )
            if active_session_id is not None:
                self.session_memory.add_turn(active_session_id, "user", question)
                self.session_memory.add_turn(active_session_id, "assistant", result.answer)
            return result

        context_text, bounded_results = self._assemble_context(selected_results)
        prompt = self._build_prompt(
            question=question,
            context_text=context_text,
            history_block=history_block,
        )

        structured = await self._generate_structured_answer(prompt)
        verified_citations = self._map_structured_citations(structured, bounded_results)

        # Enforce consistency: if model marked grounded=False or no valid citations exist
        # while claiming groundedness without support, keep truthfulness intact.
        is_grounded = structured.is_grounded
        confidence = structured.confidence
        if not is_grounded:
            verified_citations = []
            if confidence != "none":
                confidence = "none"

        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        result = RAGAnswerResult(
            session_id=active_session_id,
            question=question,
            answer=structured.answer,
            is_grounded=is_grounded,
            confidence=confidence,
            citations=verified_citations,
            follow_up_questions=structured.follow_up_questions[:3],
            retrieved_chunks_count=len(bounded_results),
            model=self.generation_model,
            latency_ms=latency_ms,
        )

        if active_session_id is not None:
            self.session_memory.add_turn(active_session_id, "user", question)
            self.session_memory.add_turn(
                active_session_id,
                "assistant",
                result.answer,
                citations=result.citations,
            )

        return result

    async def stream_ask(
        self,
        question: str,
        document_ids: list[str] | None = None,
        top_k: int | None = None,
        min_score: float | None = None,
        session_id: str | None = None,
        use_session: bool = False,
    ) -> AsyncIterator[str]:
        """Yield Server-Sent Events (SSE) for streaming grounded RAG answers."""
        started = time.perf_counter()
        active_session_id: str | None = None
        history_block = ""
        retrieval_query = question

        if use_session:
            active_session_id = self.session_memory.ensure_session(session_id)
            history_block = self.session_memory.format_history_for_prompt(active_session_id)
            retrieval_query = self._contextualize_retrieval_query(question, active_session_id)

        selected_results = await self._retrieve_context(
            query=retrieval_query,
            document_ids=document_ids,
            top_k=top_k or self.default_top_k,
            min_score=self.min_similarity_score if min_score is None else min_score,
        )

        if not selected_results:
            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            if active_session_id is not None:
                self.session_memory.add_turn(active_session_id, "user", question)
                self.session_memory.add_turn(active_session_id, "assistant", NO_CONTEXT_MESSAGE)
            yield self._format_sse(
                "metadata",
                {
                    "session_id": active_session_id,
                    "retrieved_chunks_count": 0,
                    "model": self.generation_model,
                },
            )
            yield self._format_sse("delta", {"text": NO_CONTEXT_MESSAGE})
            yield self._format_sse(
                "final",
                {
                    "session_id": active_session_id,
                    "answer": NO_CONTEXT_MESSAGE,
                    "is_grounded": False,
                    "confidence": "none",
                    "citations": [],
                    "latency_ms": latency_ms,
                },
            )
            return

        context_text, bounded_results = self._assemble_context(selected_results)
        prompt = self._build_prompt(
            question=question,
            context_text=context_text,
            history_block=history_block,
        )

        yield self._format_sse(
            "metadata",
            {
                "session_id": active_session_id,
                "retrieved_chunks_count": len(bounded_results),
                "model": self.generation_model,
            },
        )

        full_text_parts: list[str] = []
        try:
            stream = await self.client.aio.interactions.create(
                model=self.generation_model,
                system_instruction=STREAMING_SYSTEM_INSTRUCTION,
                input=prompt,
                generation_config={
                    "temperature": self.temperature,
                    "max_output_tokens": self.max_output_tokens,
                },
                store=False,
                stream=True,
            )
            async for event in stream:
                if getattr(event, "event_type", None) == "step.delta":
                    delta = getattr(event, "delta", None)
                    if delta is not None and getattr(delta, "type", None) == "text":
                        text_piece = getattr(delta, "text", "") or ""
                        if text_piece:
                            full_text_parts.append(text_piece)
                            yield self._format_sse("delta", {"text": text_piece})
        except Exception as exc:
            logger.exception("Streaming generation failed")
            yield self._format_sse("error", {"message": f"Streaming failed: {exc}"})
            return

        answer_text = "".join(full_text_parts).strip()
        citations = self._extract_inline_citations(answer_text, bounded_results)
        is_grounded = bool(citations) or (
            "do not contain" not in answer_text.lower()
            and "could not find" not in answer_text.lower()
            and "not enough information" not in answer_text.lower()
        )
        latency_ms = round((time.perf_counter() - started) * 1000, 2)

        if active_session_id is not None:
            self.session_memory.add_turn(active_session_id, "user", question)
            self.session_memory.add_turn(
                active_session_id,
                "assistant",
                answer_text,
                citations=citations,
            )

        yield self._format_sse(
            "final",
            {
                "session_id": active_session_id,
                "answer": answer_text,
                "is_grounded": is_grounded,
                "confidence": "high" if citations else ("medium" if is_grounded else "none"),
                "citations": [
                    {
                        "citation_id": c.citation_id,
                        "document_id": c.document_id,
                        "filename": c.filename,
                        "page_number": c.page_number,
                        "section_heading": c.section_heading,
                        "chunk_id": c.chunk_id,
                        "excerpt": c.excerpt,
                        "relevance_score": c.relevance_score,
                    }
                    for c in citations
                ],
                "latency_ms": latency_ms,
            },
        )

    async def _retrieve_context(
        self,
        query: str,
        document_ids: list[str] | None,
        top_k: int,
        min_score: float,
    ) -> list[RetrievalResult]:
        if self.vector_store.count_chunks() == 0:
            return []
        query_embedding = await self.embedding_service.embed_query(query)
        return await asyncio.to_thread(
            self.vector_store.search,
            query_embedding=query_embedding,
            top_k=top_k,
            document_ids=document_ids,
            min_score=min_score,
        )

    def _contextualize_retrieval_query(self, question: str, session_id: str) -> str:
        """Include prior user question for short follow-up queries to aid retrieval."""
        if len(question.split()) >= 10:
            return question
        prev_q = self.session_memory.get_last_user_question(session_id)
        if not prev_q:
            return question
        return f"{prev_q}\nFollow-up: {question}"

    def _assemble_context(
        self,
        results: list[RetrievalResult],
    ) -> tuple[str, list[RetrievalResult]]:
        """Format numbered context excerpts within max_context_chars budget."""
        blocks: list[str] = []
        included: list[RetrievalResult] = []
        total_chars = 0

        for idx, item in enumerate(results, start=1):
            chunk = item.chunk
            section_part = f" | Section: {chunk.section_heading}" if chunk.section_heading else ""
            block = (
                f"[{idx}] Source: {chunk.filename} | Page: {chunk.page_number}{section_part} "
                f"| Similarity: {item.score:.3f}\n"
                f"{chunk.text}"
            )
            if blocks and total_chars + len(block) + 2 > self.max_context_chars:
                break
            blocks.append(block)
            included.append(item)
            total_chars += len(block) + 2

        return "\n\n---\n\n".join(blocks), included

    @staticmethod
    def _build_prompt(
        question: str,
        context_text: str,
        history_block: str = "",
    ) -> str:
        sections = [
            "RETRIEVED DOCUMENT CONTEXT:",
            context_text,
        ]
        if history_block:
            sections.extend(
                [
                    "CONVERSATION HISTORY (for resolving follow-up references only; facts must still come from the retrieved context):",
                    history_block,
                ]
            )
        sections.extend(
            [
                "USER QUESTION:",
                question,
            ]
        )
        return "\n\n".join(sections)

    async def _generate_structured_answer(self, prompt: str) -> GroundedRAGOutput:
        """Invoke Gemini Interactions API with Pydantic JSON schema enforcement."""
        try:
            interaction = await self.client.aio.interactions.create(
                model=self.generation_model,
                system_instruction=GROUNDED_SYSTEM_INSTRUCTION,
                input=prompt,
                generation_config={
                    "temperature": self.temperature,
                    "max_output_tokens": self.max_output_tokens,
                },
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": GroundedRAGOutput.model_json_schema(),
                },
                store=False,
            )
        except ConfigurationError:
            raise
        except Exception as exc:
            raise GenerationServiceError(
                f"Gemini generation request failed: {exc}",
                details={"model": self.generation_model},
            ) from exc

        raw_output = getattr(interaction, "output_text", None)
        if not raw_output:
            raise GenerationServiceError(
                "Gemini returned an empty response.",
                details={"model": self.generation_model},
            )

        try:
            return GroundedRAGOutput.model_validate_json(raw_output)
        except Exception as exc:
            raise GenerationServiceError(
                f"Failed to parse structured JSON output from Gemini: {exc}",
                details={"model": self.generation_model},
            ) from exc

    @staticmethod
    def _map_structured_citations(
        structured: GroundedRAGOutput,
        results: list[RetrievalResult],
    ) -> list[Citation]:
        """Resolve and validate 1-based structured citations against retrieved chunks."""
        citations: list[Citation] = []
        seen_indices: set[int] = set()

        for ref in structured.citations:
            idx = ref.source_index
            if idx < 1 or idx > len(results) or idx in seen_indices:
                continue
            seen_indices.add(idx)
            matched = results[idx - 1]
            chunk = matched.chunk
            excerpt = ref.quote.strip() if ref.quote.strip() else chunk.text[:240].strip()
            citations.append(
                Citation(
                    citation_id=idx,
                    document_id=chunk.document_id,
                    filename=chunk.filename,
                    page_number=chunk.page_number,
                    section_heading=chunk.section_heading,
                    chunk_id=chunk.chunk_id,
                    excerpt=excerpt,
                    relevance_score=round(matched.score, 4),
                )
            )

        # Fallback: if model wrote [1] inline in answer and grounded=True but omitted citations list
        if structured.is_grounded and not citations:
            return RAGEngine._extract_inline_citations(structured.answer, results)

        return citations

    @staticmethod
    def _extract_inline_citations(
        answer_text: str,
        results: list[RetrievalResult],
    ) -> list[Citation]:
        """Extract unique valid `[N]` citations referenced inside an answer."""
        citations: list[Citation] = []
        seen: set[int] = set()
        for match in _CITATION_TAG_RE.finditer(answer_text):
            idx = int(match.group(1))
            if 1 <= idx <= len(results) and idx not in seen:
                seen.add(idx)
                matched = results[idx - 1]
                chunk = matched.chunk
                citations.append(
                    Citation(
                        citation_id=idx,
                        document_id=chunk.document_id,
                        filename=chunk.filename,
                        page_number=chunk.page_number,
                        section_heading=chunk.section_heading,
                        chunk_id=chunk.chunk_id,
                        excerpt=chunk.text[:240].strip(),
                        relevance_score=round(matched.score, 4),
                    )
                )
        return citations

    @staticmethod
    def _format_sse(event_name: str, payload: dict[str, Any]) -> str:
        return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
