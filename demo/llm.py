"""LLM provider switch: OpenAI, Ollama (open-source models) or a deterministic mock.

Set ``LLM_PROVIDER`` to ``mock`` (default), ``openai`` or ``ollama``.
Every node talks to the model through the standard LangChain ``BaseChatModel``
interface, so swapping providers never touches graph code.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

PROVIDERS = ("mock", "openai", "ollama")


def get_llm(provider: str | None = None) -> BaseChatModel:
    provider = (provider or os.getenv("LLM_PROVIDER", "mock")).lower()
    if provider == "mock":
        return MockChatModel()
    if provider == "openai":
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("pip install -e '.[openai]' to use LLM_PROVIDER=openai") from exc
        return ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)
    if provider == "ollama":
        try:
            from langchain_ollama import ChatOllama
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("pip install -e '.[ollama]' to use LLM_PROVIDER=ollama") from exc
        return ChatOllama(
            model=os.getenv("OLLAMA_MODEL", "llama3.1"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            temperature=0,
        )
    raise ValueError(f"Unknown LLM_PROVIDER '{provider}'. Choose one of {PROVIDERS}.")


def parse_json_object(text: str) -> dict[str, Any]:
    """Pull the first JSON object out of a model reply (models often wrap JSON in prose/fences)."""
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return {}
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


# --------------------------------------------------------------------------------------
# Deterministic mock model
# --------------------------------------------------------------------------------------

_PLANS = ("starter", "pro", "business")
_TOOL_HINTS = ("calculate", "price", "cost", "how much", "%", "per hour", "per day", "difference", "rate limit")


def _section(text: str, name: str) -> str:
    """Return the body of a 'Name:' section from the structured prompts built in nodes.py."""
    match = re.search(rf"^{name}:\n(.*?)(?=^\w[\w ]*:\n|\Z)", text, flags=re.DOTALL | re.MULTILINE)
    return match.group(1).strip() if match else ""


class MockChatModel(BaseChatModel):
    """A rule-based stand-in for an LLM so the whole graph runs offline and in CI.

    It follows the same prompt contract as a real model (route JSON, tool calls,
    cited answers, review JSON). Its first draft deliberately omits citations so the
    critic -> writer revision loop is exercised deterministically.
    """

    @property
    def _llm_type(self) -> str:
        return "mock-chat-model"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> MockChatModel:
        return self

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        system = next((m.content for m in messages if isinstance(m, SystemMessage)), "")
        human = next((m.content for m in messages if isinstance(m, HumanMessage)), "")
        if "TASK: ROUTE" in system:
            message = AIMessage(content=self._route(human))
        elif "TASK: AGENT" in system:
            message = self._agent(human, messages)
        elif "TASK: WRITE" in system:
            message = AIMessage(content=self._write(human))
        elif "TASK: REVIEW" in system:
            message = AIMessage(content=self._review(human))
        else:
            message = AIMessage(content="(mock) no task marker found")
        return ChatResult(generations=[ChatGeneration(message=message)])

    # -- supervisor -------------------------------------------------------------------
    @staticmethod
    def _route(question: str) -> str:
        q = question.lower()
        needs_tools = any(h in q for h in _TOOL_HINTS) or bool(re.search(r"\d+\s*[-+*/^]\s*\d+", q))
        route = "tools" if needs_tools else "rag"
        reason = "question needs exact values or arithmetic" if needs_tools else "question is answered by the knowledge base"
        return json.dumps({"route": route, "reason": reason})

    # -- tool agent -------------------------------------------------------------------
    @staticmethod
    def _lookup_keys(question: str) -> list[str]:
        q = question.lower()
        plans = sorted((q.index(p), p) for p in _PLANS if re.search(rf"\b{p}\b", q))
        if "rate limit" in q or "requests" in q:
            attr = "rate_limit_per_minute"
        elif "annual" in q or "year" in q:
            attr = "annual_price_usd"
        else:
            attr = "monthly_price_usd"
        return [f"{p}_{attr}" for _, p in plans]

    def _agent(self, question: str, messages: list[BaseMessage]) -> AIMessage:
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        step = sum(1 for m in messages if isinstance(m, AIMessage))
        q = question.lower()

        if not tool_msgs:
            keys = self._lookup_keys(question)
            if keys:  # parallel tool calls: one lookup per plan mentioned
                calls = [{"name": "lookup", "args": {"key": k}, "id": f"call_{step}_{i}"} for i, k in enumerate(keys)]
                return AIMessage(content="", tool_calls=calls)
            expr = re.search(r"[\d.]+(?:\s*[-+*/]\s*[\d.]+)+", question)
            if expr:
                return AIMessage(
                    content="", tool_calls=[{"name": "calculator", "args": {"expression": expr.group(0)}, "id": f"call_{step}_0"}]
                )
            return AIMessage(content="No tool is needed for this question.")

        if not any(m.name == "calculator" for m in tool_msgs):
            values = [float(v) for m in tool_msgs for v in re.findall(r"= ([\d.]+)$", str(m.content))]
            pct = re.search(r"(\d+(?:\.\d+)?)\s*%", q)
            expr = None
            if values and pct:
                expr = f"{pct.group(1)} / 100 * {values[0]:g}"
            elif len(values) >= 2 and any(w in q for w in ("difference", "more", "save", "saving")):
                expr = f"{max(values):g} - {min(values):g}"
            elif values and "per hour" in q:
                expr = f"{values[0]:g} * 60"
            elif values and "per day" in q:
                expr = f"{values[0]:g} * 60 * 24"
            if expr:
                return AIMessage(content="", tool_calls=[{"name": "calculator", "args": {"expression": expr}, "id": f"call_{step}_0"}])

        summary = "; ".join(str(m.content) for m in tool_msgs)
        return AIMessage(content=f"Tool work complete: {summary}")

    # -- writer -----------------------------------------------------------------------
    @staticmethod
    def _write(prompt: str) -> str:
        context = _section(prompt, "Context")
        tool_results = _section(prompt, "Tool results")
        cite = bool(_section(prompt, "Reviewer feedback"))
        sentences: list[str] = []

        if context:
            # Context arrives ranked by the retriever; answer from the best-matching document only.
            lines = [ln for ln in context.splitlines() if ln.startswith("[source:")]
            top_source = lines[0].split("]", 1)[0] if lines else ""
            for ln in [ln for ln in lines if ln.startswith(top_source)][:2]:
                tag, text = ln.split("]", 1)
                sentences.append(text.strip() + (f" {tag}]" if cite else ""))

        if tool_results:
            calc = None
            for ln in tool_results.splitlines():
                m = re.match(r"\[tool: (\w+)\] (.*?) -> (.*)", ln)
                if not m:
                    continue
                name, args, output = m.groups()
                tag = f" [tool: {name}]" if cite else ""
                if name == "lookup":
                    sentences.append(f"Reference value: {output}.{tag}")
                else:
                    calc = (args, output, tag)
            if calc:
                sentences.append(f"Calculation: {calc[0]} = {calc[1]}.{calc[2]}")

        if not sentences:
            return "I could not find this in the knowledge base or tools, so I will not guess."
        return " ".join(sentences)

    # -- critic -----------------------------------------------------------------------
    @staticmethod
    def _review(prompt: str) -> str:
        draft = _section(prompt, "Draft answer")
        if not draft:
            return json.dumps({"score": 0.0, "feedback": "The draft is empty."})
        if "could not find" in draft.lower():
            return json.dumps({"score": 0.8, "feedback": "Correctly declines when evidence is missing."})
        if "[source:" not in draft and "[tool:" not in draft:
            return json.dumps(
                {"score": 0.5, "feedback": "Cite the supporting evidence for each claim using [source: file] or [tool: name] tags."}
            )
        return json.dumps({"score": 0.9, "feedback": "Grounded in the evidence and every claim is cited."})
