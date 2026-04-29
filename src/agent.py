"""Core Agent orchestrator — coordinates retrieval, LLM, memory, and tools."""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field

import yaml

from .chunker import DocumentChunker
from .document_parser import DocumentParser
from .embeddings import EmbeddingConfig, EmbeddingModel
from .llm_client import LLMClient, LLMConfig, Message, load_llm_config
from .memory import ConversationMemory
from .prompts import (
    CONDENSE_QUESTION_TEMPLATE,
    NO_CONTEXT_RESPONSE,
    RAG_PROMPT_TEMPLATE,
    SYSTEM_PROMPT,
)
from .retriever import VectorRetriever
from .tools import ToolRegistry


@dataclass
class AgentResponse:
    """Response from the KB Agent."""

    answer: str
    sources: list[str] = field(default_factory=list)
    session_id: str = ""
    retrieval_scores: list[float] = field(default_factory=list)


class KBAgent:
    """Knowledge Base Agent — the central orchestrator.

    Workflow:
    1. Parse user query (with conversation context if multi-turn)
    2. Retrieve relevant document chunks via vector search
    3. Construct augmented prompt with retrieved context
    4. Generate answer via LLM
    5. Store turn in conversation memory
    """

    def __init__(self, config_path: str = "configs/config.yaml"):
        self._config = self._load_config(config_path)

        # Initialize components
        llm_cfg = load_llm_config(config_path)
        self.llm = LLMClient(llm_cfg)

        emb_data = self._config.get("embedding", {})
        emb_cfg = EmbeddingConfig(
            provider=emb_data.get("provider", "openai"),
            model=emb_data.get("model", "text-embedding-3-small"),
            api_key=emb_data.get("api_key", ""),
            dimension=emb_data.get("dimension", 1536),
        )
        self.embedding_model = EmbeddingModel(emb_cfg)

        ret_data = self._config.get("retriever", {})
        self.retriever = VectorRetriever(
            embedding_model=self.embedding_model,
            index_path=ret_data.get("index_path", "./data/vector_index"),
            top_k=ret_data.get("top_k", 5),
            score_threshold=ret_data.get("score_threshold", 0.7),
        )

        chunk_data = self._config.get("chunking", {})
        self.chunker = DocumentChunker(
            chunk_size=chunk_data.get("chunk_size", 512),
            overlap=chunk_data.get("overlap", 64),
            strategy=chunk_data.get("strategy", "semantic"),
        )

        mem_data = self._config.get("memory", {})
        self.memory = ConversationMemory(
            max_turns=mem_data.get("max_turns", 10),
        )

        self.parser = DocumentParser()
        self.tools = ToolRegistry()

    def _load_config(self, config_path: str) -> dict:
        """Load full YAML config."""
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    # ── Document Ingestion ────────────────────────────────────────

    def ingest(self, path: str) -> int:
        """Ingest documents from a file or directory.

        Returns the number of chunks created.
        """
        import os

        if os.path.isdir(path):
            documents = self.parser.parse_directory(path)
        else:
            documents = [self.parser.parse(path)]

        total_chunks = 0
        for doc in documents:
            chunks = self.chunker.chunk_text(doc.content, source=doc.source)
            self.retriever.add_chunks(chunks)
            total_chunks += len(chunks)

        # Persist index
        self.retriever.save()
        return total_chunks

    # ── Chat Interface ────────────────────────────────────────────

    def chat(
        self,
        query: str,
        session_id: str | None = None,
    ) -> AgentResponse:
        """Synchronous chat interface."""
        return asyncio.run(self.achat(query, session_id))

    async def achat(
        self,
        query: str,
        session_id: str | None = None,
    ) -> AgentResponse:
        """Async chat: retrieve → augment → generate → memorize."""
        session_id = session_id or str(uuid.uuid4())

        # Step 1: Condense question with history context
        effective_query = await self._condense_query(query, session_id)

        # Step 2: Retrieve relevant chunks
        results = self.retriever.search(effective_query)

        # Step 3: Build augmented prompt
        if results:
            context_parts = []
            sources = []
            scores = []
            for r in results:
                context_parts.append(
                    f"[来源: {r.chunk.source}]\n{r.chunk.text}"
                )
                if r.chunk.source not in sources:
                    sources.append(r.chunk.source)
                scores.append(r.score)

            context = "\n\n---\n\n".join(context_parts)
            user_prompt = RAG_PROMPT_TEMPLATE.format(
                context=context, query=query
            )
        else:
            sources = []
            scores = []
            user_prompt = query

        # Step 4: Call LLM
        messages = [Message(role="system", content=SYSTEM_PROMPT)]

        # Add conversation history
        for turn in self.memory.get_history(session_id):
            messages.append(Message(role="user", content=turn.user_query))
            messages.append(
                Message(role="assistant", content=turn.assistant_response)
            )

        messages.append(Message(role="user", content=user_prompt))

        if results:
            response = await self.llm.chat(messages)
            answer = response.content
        else:
            answer = NO_CONTEXT_RESPONSE

        # Step 5: Store in memory
        self.memory.add_turn(session_id, query, answer, sources)

        return AgentResponse(
            answer=answer,
            sources=sources,
            session_id=session_id,
            retrieval_scores=scores,
        )

    async def _condense_query(self, query: str, session_id: str) -> str:
        """Rewrite query to include conversation context."""
        history = self.memory.get_history(session_id)
        if not history:
            return query

        history_text = "\n".join(
            f"用户：{t.user_query}\n助手：{t.assistant_response[:200]}..."
            for t in history[-3:]  # Last 3 turns
        )

        prompt = CONDENSE_QUESTION_TEMPLATE.format(
            history=history_text, question=query
        )

        response = await self.llm.chat(
            [Message(role="user", content=prompt)]
        )
        return response.content.strip()

    # ── Cleanup ───────────────────────────────────────────────────

    async def close(self) -> None:
        """Release resources."""
        await self.llm.close()
        self.embedding_model.close()
