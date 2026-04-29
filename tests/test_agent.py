"""Tests for KBAgent (integration-level, mocked LLM)."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from src.memory import ConversationMemory


class TestConversationMemory:
    """Test conversation memory management."""

    def test_add_and_get_turns(self):
        mem = ConversationMemory(max_turns=5)
        mem.add_turn("s1", "Hello", "Hi there!", ["doc1.txt"])
        mem.add_turn("s1", "What is X?", "X is ...", ["doc2.txt"])

        history = mem.get_history("s1")
        assert len(history) == 2
        assert history[0].user_query == "Hello"
        assert history[1].assistant_response == "X is ..."

    def test_sliding_window(self):
        mem = ConversationMemory(max_turns=3)
        for i in range(10):
            mem.add_turn("s1", f"Q{i}", f"A{i}")

        history = mem.get_history("s1")
        assert len(history) == 3
        assert history[0].user_query == "Q7"  # Oldest kept

    def test_separate_sessions(self):
        mem = ConversationMemory()
        mem.add_turn("s1", "Q1", "A1")
        mem.add_turn("s2", "Q2", "A2")

        assert len(mem.get_history("s1")) == 1
        assert len(mem.get_history("s2")) == 1
        assert mem.active_sessions == 2

    def test_clear_session(self):
        mem = ConversationMemory()
        mem.add_turn("s1", "Q", "A")
        mem.clear_session("s1")
        assert len(mem.get_history("s1")) == 0

    def test_clear_all(self):
        mem = ConversationMemory()
        mem.add_turn("s1", "Q", "A")
        mem.add_turn("s2", "Q", "A")
        mem.clear_all()
        assert mem.active_sessions == 0

    def test_get_context_messages(self):
        mem = ConversationMemory()
        mem.add_turn("s1", "Hello", "Hi")
        mem.add_turn("s1", "What?", "This.")

        messages = mem.get_context_messages("s1")
        assert len(messages) == 4
        assert messages[0]["role"] == "user"
        assert messages[1]["role"] == "assistant"

    def test_empty_session_history(self):
        mem = ConversationMemory()
        assert len(mem.get_history("nonexistent")) == 0

    def test_summary(self):
        mem = ConversationMemory()
        mem.add_turn("s1", "What is machine learning?", "ML is ...")
        summary = mem.get_summary("s1")
        assert "machine learning" in summary
