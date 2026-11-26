"""FastAPI wrapper: POST /run starts a thread, POST /resume answers a human-review interrupt.

Run with:  uvicorn demo.api:app --reload
"""

from __future__ import annotations

try:  # optional: load .env if present
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import runner
from .graph import build_graph


class RunRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    thread_id: str | None = None
    require_approval: bool = False
    max_iterations: int = Field(default=3, ge=1, le=6)


class ResumeRequest(BaseModel):
    thread_id: str
    action: Literal["approve", "revise"] = "approve"
    feedback: str | None = None


class RunResponse(BaseModel):
    thread_id: str
    status: Literal["completed", "awaiting_approval"]
    route: str | None
    iterations: int | None
    score: float | None
    answer: str | None
    draft: str | None
    interrupt: dict[str, Any] | None
    trace: list[str]


def create_app(graph=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.graph = graph or build_graph()
        yield

    app = FastAPI(title="LangGraph Agentic Workflow Demo", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/graph")
    def graph_mermaid() -> dict:
        return {"mermaid": app.state.graph.get_graph().draw_mermaid()}

    # Sync endpoints run in FastAPI's threadpool, so blocking LLM calls don't stall the event loop.
    @app.post("/run", response_model=RunResponse)
    def run(req: RunRequest) -> dict:
        return runner.run(
            app.state.graph,
            req.question,
            thread_id=req.thread_id,
            require_approval=req.require_approval,
            max_iterations=req.max_iterations,
        )

    @app.post("/resume", response_model=RunResponse)
    def resume(req: ResumeRequest) -> dict:
        try:
            return runner.resume(app.state.graph, req.thread_id, action=req.action, feedback=req.feedback)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return app


app = create_app()
