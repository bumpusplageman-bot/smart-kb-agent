"""Conversation memory management for multi-turn dialogue."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from collections import OrderedDict


@dataclass
class Turn:
    """A single conversation turn."""

    user_query: str
    assistant_response: str
    sources: list[str] = field(default_factory=list)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


class ConversationMemory:
    """Manage multi-turn conversation history with sliding window."""

    def __init__(self, max_turns: int = 10):
        self.max_turns = max_turns
        self._sessions: dict[str, list[Turn]] = OrderedDict()

    def add_turn(
        self,
        session_id: str,
        user_query: str,
        assistant_response: str,
        sources: list[str] | None = None,
    ) -> None:
        """Add a conversation turn to the session."""
        if session_id not in self._sessions:
            self._sessions[session_id] = []

        turn = Turn(
            user_query=user_query,
            assistant_response=assistant_response,
            sources=sources or [],
        )
        self._sessions[session_id].append(turn)

        # Sliding window: keep only the last max_turns
        if len(self._sessions[session_id]) > self.max_turns:
            self._sessions[session_id] = self._sessions[session_id][
                -self.max_turns :
            ]

    def get_history(self, session_id: str) -> list[Turn]:
        """Get conversation history for a session."""
        return self._sessions.get(session_id, [])

    def get_context_messages(self, session_id: str) -> list[dict[str, str]]:
        """Format history as message list for LLM context."""
        messages = []
        for turn in self.get_history(session_id):
            messages.append({"role": "user", "content": turn.user_query})
            messages.append({"role": "assistant", "content": turn.assistant_response})
        return messages

    def get_summary(self, session_id: str) -> str:
        """Generate a brief summary of the conversation so far."""
        history = self.get_history(session_id)
        if not history:
            return ""

        topics = []
        for turn in history[-5:]:  # Last 5 turns
            # Extract first 50 chars of each query as topic hint
            topics.append(turn.user_query[:50])

        return f"对话历史摘要（最近 {len(topics)} 轮）：\n" + "\n".join(
            f"- {t}" for t in topics
        )

    def clear_session(self, session_id: str) -> None:
        """Clear a session's history."""
        self._sessions.pop(session_id, None)

    def clear_all(self) -> None:
        """Clear all sessions."""
        self._sessions.clear()

    @property
    def active_sessions(self) -> int:
        """Number of active sessions."""
        return len(self._sessions)
