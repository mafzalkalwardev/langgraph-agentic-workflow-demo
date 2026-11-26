"""Graph state shared by every node."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

Route = Literal["rag", "tools"]


class RetrievedDoc(TypedDict):
    source: str
    text: str
    score: float


class AgentState(TypedDict, total=False):
    # Input
    question: str
    require_approval: bool
    max_iterations: int

    # Supervisor
    route: Route
    route_reason: str

    # RAG
    context: list[RetrievedDoc]

    # Tool agent conversation (AI tool calls + ToolMessages)
    messages: Annotated[list[AnyMessage], add_messages]

    # Writer / critic loop
    draft: str
    score: float
    feedback: str
    iterations: int

    # Human-in-the-loop
    human_decision: dict[str, Any]

    # Output
    final_answer: str
    trace: Annotated[list[str], operator.add]
