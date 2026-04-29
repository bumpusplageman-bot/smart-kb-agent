"""FastAPI REST API server for Smart-KB-Agent."""

from __future__ import annotations

import os
import uuid
import tempfile
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from .agent import KBAgent


_agent: KBAgent | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage agent lifecycle."""
    global _agent
    config_path = os.getenv("KB_CONFIG", "configs/config.yaml")
    _agent = KBAgent(config_path=config_path)
    yield
    if _agent:
        await _agent.close()


app = FastAPI(
    title="Smart-KB-Agent API",
    description="AI-driven Knowledge Base Q&A Agent",
    version="0.1.0",
    lifespan=lifespan,
)


# ── Request / Response Models ─────────────────────────────────


class ChatRequest(BaseModel):
    query: str
    session_id: str | None = None


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]
    session_id: str
    retrieval_scores: list[float]


class IngestResponse(BaseModel):
    message: str
    chunks_created: int
    total_chunks: int


class HealthResponse(BaseModel):
    status: str
    total_chunks: int
    active_sessions: int


# ── Endpoints ─────────────────────────────────────────────────


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="ok",
        total_chunks=_agent.retriever.total_chunks if _agent else 0,
        active_sessions=_agent.memory.active_sessions if _agent else 0,
    )


@app.post("/api/v1/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Chat with the knowledge base agent."""
    if not _agent:
        raise HTTPException(status_code=503, detail="Agent not initialized")

    session_id = request.session_id or str(uuid.uuid4())

    try:
        response = await _agent.achat(
            query=request.query,
            session_id=session_id,
        )
        return ChatResponse(
            answer=response.answer,
            sources=response.sources,
            session_id=response.session_id,
            retrieval_scores=response.retrieval_scores,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/documents", response_model=IngestResponse)
async def upload_document(file: UploadFile = File(...)):
    """Upload and ingest a document into the knowledge base."""
    if not _agent:
        raise HTTPException(status_code=503, detail="Agent not initialized")

    # Save uploaded file to temp directory
    suffix = os.path.splitext(file.filename or "doc.txt")[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        chunks_created = _agent.ingest(tmp_path)
        return IngestResponse(
            message=f"Successfully ingested {file.filename}",
            chunks_created=chunks_created,
            total_chunks=_agent.retriever.total_chunks,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        os.unlink(tmp_path)


@app.delete("/api/v1/sessions/{session_id}")
async def clear_session(session_id: str):
    """Clear conversation history for a session."""
    if _agent:
        _agent.memory.clear_session(session_id)
    return {"message": f"Session {session_id} cleared"}


def main():
    """Launch the API server."""
    import uvicorn

    port = int(os.getenv("API_PORT", "8000"))
    uvicorn.run(
        "src.api_server:app",
        host="0.0.0.0",
        port=port,
        reload=False,
    )


if __name__ == "__main__":
    main()
