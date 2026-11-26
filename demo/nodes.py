"""Graph nodes. Each node is a small, testable function over AgentState."""

from __future__ import annotations

from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.types import Command, interrupt

from .llm import parse_json_object
from .retriever import get_retriever
from .state import AgentState
from .tools import LOOKUP_KEYS, TOOLS

PASS_SCORE = 0.7
MAX_TOOL_ROUNDS = 4

ROUTE_PROMPT = """TASK: ROUTE
You are the supervisor of a small agent team. Decide who handles the user's question.
- "rag": policy/product questions answered from the knowledge base documents.
- "tools": questions that need exact reference values (prices, rate limits) or arithmetic.
Reply with JSON only: {"route": "rag" | "tools", "reason": "<one short sentence>"}"""

AGENT_PROMPT = f"""TASK: AGENT
You are a precise tool-using agent. Use the tools to get exact values, then do any arithmetic
with the calculator. Never guess numbers. Valid lookup keys: {", ".join(LOOKUP_KEYS)}.
When you have everything you need, reply with a short summary and no tool calls."""

WRITE_PROMPT = """TASK: WRITE
Write a concise, factual answer using ONLY the evidence provided.
Cite every claim with the tag shown next to its evidence, e.g. [source: refund-policy.md] or [tool: calculator].
If the evidence does not answer the question, say you could not find it instead of guessing.
If reviewer feedback is present, revise the previous draft to address it."""

REVIEW_PROMPT = """TASK: REVIEW
You are a strict reviewer. Grade the draft answer against the question and evidence.
Check: grounded in the evidence, answers the question, every claim cited, no invented facts.
Reply with JSON only: {"score": <0.0-1.0>, "feedback": "<what to fix, or why it passes>"}"""


def make_nodes(llm: BaseChatModel) -> dict:
    agent_llm = llm.bind_tools(TOOLS)

    def supervisor(state: AgentState) -> dict:
        reply = llm.invoke([SystemMessage(ROUTE_PROMPT), HumanMessage(state["question"])])
        data = parse_json_object(str(reply.content))
        route = data.get("route") if data.get("route") in ("rag", "tools") else "rag"
        reason = str(data.get("reason", "default route"))
        return {
            "route": route,
            "route_reason": reason,
            "iterations": 0,
            "messages": [HumanMessage(state["question"])],
            "trace": [f"supervisor: route={route} ({reason})"],
        }

    def retriever(state: AgentState) -> dict:
        docs = get_retriever().search(state["question"], k=3)
        sources = ", ".join(f"{d['source']}({d['score']})" for d in docs) or "none"
        return {"context": docs, "trace": [f"retriever: {len(docs)} chunks -> {sources}"]}

    def agent(state: AgentState) -> dict:
        reply = agent_llm.invoke([SystemMessage(AGENT_PROMPT), *state["messages"]])
        calls = ", ".join(f"{c['name']}({c['args']})" for c in getattr(reply, "tool_calls", []) or [])
        note = f"agent: tool calls -> {calls}" if calls else "agent: finished tool use"
        return {"messages": [reply], "trace": [note]}

    def writer(state: AgentState) -> dict:
        parts = [f"Question:\n{state['question']}"]
        if state.get("context"):
            parts.append("Context:\n" + "\n".join(f"[source: {d['source']}] {d['text']}" for d in state["context"]))
        tool_lines = _tool_result_lines(state)
        if tool_lines:
            parts.append("Tool results:\n" + "\n".join(tool_lines))
        if state.get("feedback") and state.get("draft"):
            parts.append(f"Previous draft:\n{state['draft']}")
            parts.append(f"Reviewer feedback:\n{state['feedback']}")
        reply = llm.invoke([SystemMessage(WRITE_PROMPT), HumanMessage("\n\n".join(parts))])
        iteration = state.get("iterations", 0) + 1
        return {"draft": str(reply.content).strip(), "iterations": iteration, "trace": [f"writer: draft v{iteration}"]}

    def critic(state: AgentState) -> dict:
        evidence = [f"[source: {d['source']}] {d['text']}" for d in state.get("context", [])] + _tool_result_lines(state)
        prompt = (
            f"Question:\n{state['question']}\n\nEvidence:\n" + ("\n".join(evidence) or "(none)") + f"\n\nDraft answer:\n{state['draft']}"
        )
        data = parse_json_object(str(llm.invoke([SystemMessage(REVIEW_PROMPT), HumanMessage(prompt)]).content))
        try:
            score = max(0.0, min(1.0, float(data.get("score", 0.0))))
        except (TypeError, ValueError):
            score = 0.0
        feedback = str(data.get("feedback", "Reviewer returned no feedback."))
        return {"score": score, "feedback": feedback, "trace": [f"critic: score={score:.2f} ({feedback})"]}

    def human_review(state: AgentState) -> Command[Literal["writer", "finalize"]]:
        decision = interrupt(
            {
                "question": state["question"],
                "draft": state["draft"],
                "score": state.get("score"),
                "instructions": "Resume with {'action': 'approve'} or {'action': 'revise', 'feedback': '...'}",
            }
        )
        decision = decision if isinstance(decision, dict) else {"action": str(decision)}
        if decision.get("action") == "revise":
            fb = decision.get("feedback") or "Please improve the answer."
            return Command(
                goto="writer",
                update={"feedback": f"Human reviewer: {fb}", "human_decision": decision, "trace": [f"human_review: revise ({fb})"]},
            )
        return Command(goto="finalize", update={"human_decision": decision, "trace": ["human_review: approved"]})

    def finalize(state: AgentState) -> dict:
        answer = state["draft"]
        if state.get("score", 0.0) < PASS_SCORE and not state.get("human_decision"):
            answer += "\n\n(Note: returned after reaching the revision limit; reviewer score below threshold.)"
        return {"final_answer": answer, "trace": ["finalize: done"]}

    return {
        "supervisor": supervisor,
        "retriever": retriever,
        "agent": agent,
        "writer": writer,
        "critic": critic,
        "human_review": human_review,
        "finalize": finalize,
    }


def _tool_result_lines(state: AgentState) -> list[str]:
    msgs = state.get("messages", [])
    args_by_id = {c["id"]: c["args"] for m in msgs if isinstance(m, AIMessage) for c in (m.tool_calls or [])}
    lines = []
    for m in msgs:
        if isinstance(m, ToolMessage):
            args = ", ".join(str(v) for v in args_by_id.get(m.tool_call_id, {}).values())
            lines.append(f"[tool: {m.name}] {args} -> {m.content}")
    return lines


# ---- conditional edge functions -------------------------------------------------------


def route_after_supervisor(state: AgentState) -> Literal["retriever", "agent"]:
    return "agent" if state.get("route") == "tools" else "retriever"


def route_after_agent(state: AgentState) -> Literal["tools", "writer"]:
    msgs = state.get("messages", [])
    last = msgs[-1] if msgs else None
    rounds = sum(1 for m in msgs if isinstance(m, AIMessage) and m.tool_calls)
    if isinstance(last, AIMessage) and last.tool_calls and rounds <= MAX_TOOL_ROUNDS:
        return "tools"
    return "writer"


def route_after_critic(state: AgentState) -> Literal["writer", "human_review", "finalize"]:
    passed = state.get("score", 0.0) >= PASS_SCORE
    exhausted = state.get("iterations", 0) >= state.get("max_iterations", 3)
    if not passed and not exhausted:
        return "writer"
    return "human_review" if state.get("require_approval") else "finalize"
