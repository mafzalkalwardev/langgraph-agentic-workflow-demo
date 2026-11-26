"""Assemble the StateGraph and its checkpointer."""

from __future__ import annotations

import os
import sqlite3

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from .llm import get_llm
from .nodes import make_nodes, route_after_agent, route_after_critic, route_after_supervisor
from .state import AgentState
from .tools import TOOLS


def make_checkpointer(kind: str | None = None, path: str | None = None) -> BaseCheckpointSaver:
    """'memory' (default) or 'sqlite' (persists threads across restarts)."""
    kind = (kind or os.getenv("CHECKPOINTER", "memory")).lower()
    if kind == "sqlite":
        from langgraph.checkpoint.sqlite import SqliteSaver

        conn = sqlite3.connect(path or os.getenv("SQLITE_PATH", "checkpoints.sqlite"), check_same_thread=False)
        return SqliteSaver(conn)
    if kind == "memory":
        return InMemorySaver()
    raise ValueError(f"Unknown CHECKPOINTER '{kind}' (use 'memory' or 'sqlite')")


def build_graph(llm: BaseChatModel | None = None, checkpointer: BaseCheckpointSaver | None = None):
    nodes = make_nodes(llm or get_llm())
    g = StateGraph(AgentState)

    g.add_node("supervisor", nodes["supervisor"])
    g.add_node("retriever", nodes["retriever"])
    g.add_node("agent", nodes["agent"])
    g.add_node("tools", ToolNode(TOOLS))
    g.add_node("writer", nodes["writer"])
    g.add_node("critic", nodes["critic"])
    g.add_node("human_review", nodes["human_review"], destinations=("writer", "finalize"))
    g.add_node("finalize", nodes["finalize"])

    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", route_after_supervisor, ["retriever", "agent"])
    g.add_edge("retriever", "writer")
    g.add_conditional_edges("agent", route_after_agent, ["tools", "writer"])
    g.add_edge("tools", "agent")
    g.add_edge("writer", "critic")
    g.add_conditional_edges("critic", route_after_critic, ["writer", "human_review", "finalize"])
    g.add_edge("finalize", END)

    return g.compile(checkpointer=checkpointer if checkpointer is not None else make_checkpointer())
