"""Thin service layer shared by the CLI and the FastAPI app."""

from __future__ import annotations

import uuid
from typing import Any

from langgraph.types import Command


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def _summarize(graph, thread_id: str, result: dict[str, Any]) -> dict[str, Any]:
    interrupts = result.get("__interrupt__") or []
    status = "awaiting_approval" if interrupts else "completed"
    return {
        "thread_id": thread_id,
        "status": status,
        "route": result.get("route"),
        "iterations": result.get("iterations"),
        "score": result.get("score"),
        "answer": result.get("final_answer") if status == "completed" else None,
        "draft": result.get("draft"),
        "interrupt": interrupts[0].value if interrupts else None,
        "trace": result.get("trace", []),
    }


def run(graph, question: str, *, thread_id: str | None = None, require_approval: bool = False, max_iterations: int = 3) -> dict:
    thread_id = thread_id or f"thread-{uuid.uuid4().hex[:8]}"
    state = {"question": question, "require_approval": require_approval, "max_iterations": max_iterations, "trace": []}
    return _summarize(graph, thread_id, graph.invoke(state, _config(thread_id)))


def pending_interrupt(graph, thread_id: str) -> bool:
    snapshot = graph.get_state(_config(thread_id))
    return bool(snapshot.interrupts)


def resume(graph, thread_id: str, *, action: str = "approve", feedback: str | None = None) -> dict:
    if not pending_interrupt(graph, thread_id):
        raise LookupError(f"Thread '{thread_id}' has no pending human review")
    decision = {"action": action, "feedback": feedback}
    return _summarize(graph, thread_id, graph.invoke(Command(resume=decision), _config(thread_id)))
