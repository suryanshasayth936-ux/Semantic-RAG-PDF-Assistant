"""In-memory multi-turn conversation session manager with TTL and turn limits."""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Literal

from app.models.domain import Citation, ConversationTurn


@dataclass(slots=True)
class _SessionState:
    session_id: str
    turns: list[ConversationTurn] = field(default_factory=list)
    updated_at: float = field(default_factory=time.monotonic)


class SessionMemoryManager:
    """Thread-safe conversation history store keyed by session_id."""

    def __init__(self, max_turns: int = 10, ttl_seconds: int = 3600) -> None:
        self.max_turns = max_turns
        self.ttl_seconds = ttl_seconds
        self._lock = threading.RLock()
        self._sessions: dict[str, _SessionState] = {}

    def ensure_session(self, session_id: str | None = None) -> str:
        """Return an existing active session ID or create a new UUID4 session."""
        with self._lock:
            self._evict_expired_unlocked()
            sid = session_id.strip() if session_id else str(uuid.uuid4())
            if sid not in self._sessions:
                self._sessions[sid] = _SessionState(session_id=sid)
            else:
                self._sessions[sid].updated_at = time.monotonic()
            return sid

    def add_turn(
        self,
        session_id: str,
        role: Literal["user", "assistant"],
        content: str,
        citations: list[Citation] | None = None,
    ) -> None:
        """Append a turn to the session and trim to configured rolling window."""
        with self._lock:
            self._evict_expired_unlocked()
            state = self._sessions.get(session_id)
            if state is None:
                state = _SessionState(session_id=session_id)
                self._sessions[session_id] = state

            state.turns.append(
                ConversationTurn(
                    role=role,
                    content=content,
                    citations=list(citations or []),
                )
            )
            # Each full exchange is 2 turns (user + assistant)
            max_messages = self.max_turns * 2
            if len(state.turns) > max_messages:
                state.turns = state.turns[-max_messages:]
            state.updated_at = time.monotonic()

    def get_history(self, session_id: str) -> list[ConversationTurn]:
        """Return all active turns for a session (empty list if missing or expired)."""
        with self._lock:
            self._evict_expired_unlocked()
            state = self._sessions.get(session_id)
            if state is None:
                return []
            state.updated_at = time.monotonic()
            return list(state.turns)

    def format_history_for_prompt(
        self,
        session_id: str,
        max_messages: int = 8,
    ) -> str:
        """Render recent turns as a compact transcript for prompt grounding."""
        turns = self.get_history(session_id)
        if not turns:
            return ""
        recent = turns[-max_messages:]
        lines = []
        for turn in recent:
            speaker = "User" if turn.role == "user" else "Assistant"
            lines.append(f"{speaker}: {turn.content}")
        return "\n".join(lines)

    def get_last_user_question(self, session_id: str) -> str | None:
        """Return the most recent user message in a session, if any."""
        turns = self.get_history(session_id)
        for turn in reversed(turns):
            if turn.role == "user":
                return turn.content
        return None

    def clear_session(self, session_id: str) -> bool:
        """Delete a session. Returns True if it existed."""
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def active_session_count(self) -> int:
        """Return number of non-expired sessions."""
        with self._lock:
            self._evict_expired_unlocked()
            return len(self._sessions)

    def _evict_expired_unlocked(self) -> None:
        now = time.monotonic()
        expired = [
            sid
            for sid, state in self._sessions.items()
            if (now - state.updated_at) > self.ttl_seconds
        ]
        for sid in expired:
            del self._sessions[sid]
