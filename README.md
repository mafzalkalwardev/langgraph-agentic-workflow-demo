# LangGraph Agentic Workflow Demo

[![CI](https://github.com/mafzalkalwardev/langgraph-agentic-workflow-demo/actions/workflows/ci.yml/badge.svg)](https://github.com/mafzalkalwardev/langgraph-agentic-workflow-demo/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A compact, production-style **multi-agent workflow built on LangGraph's `StateGraph`**. A supervisor routes each
question either to a **RAG retriever** or to a **tool-calling agent**; a **writer** drafts a cited answer; a
**critic** grades it and loops back for revisions (bounded by `max_iterations`); an optional **human-in-the-loop
interrupt** pauses for approval; and every thread is **checkpointed** (in-memory or SQLite) by `thread_id`.

It runs **with no API key**: a deterministic mock LLM drives the full graph locally and in CI. Switch to
**OpenAI** or to **open-source models via Ollama** with one environment variable.

**Author:** [@mafzalkalwardev](https://github.com/mafzalkalwardev) · Rust & Python Automation Engineer

## What it shows

| LangGraph concept | Where |
| --- | --- |
| `StateGraph` with typed state and reducers (`add_messages`, `operator.add`) | [`demo/state.py`](demo/state.py) |
| Supervisor / router node with conditional edges | `supervisor` → `route_after_supervisor` in [`demo/nodes.py`](demo/nodes.py) |
| RAG over a bundled docs folder (BM25, no embeddings or keys) | [`demo/retriever.py`](demo/retriever.py), [`demo/docs/`](demo/docs) |
| Tool-calling agent loop with `bind_tools` + prebuilt `ToolNode` (parallel tool calls) | `agent` ⇄ `tools` |
| Offline tools: AST-safe calculator and a local `lookup` table | [`demo/tools.py`](demo/tools.py) |
| Reflection: critic scores the draft and loops back to the writer, capped by `max_iterations` | `writer` → `critic` → `route_after_critic` |
| Human-in-the-loop with `interrupt()` and `Command(resume=...)` / `Command(goto=...)` | `human_review` |
| Checkpointing with `InMemorySaver` or `SqliteSaver`, keyed by `thread_id` (resume after restart) | [`demo/graph.py`](demo/graph.py) |
| Provider switch: `mock` / `openai` / `ollama` behind `BaseChatModel` | [`demo/llm.py`](demo/llm.py) |
| FastAPI `/run` + `/resume`, CLI, pytest suite, GitHub Actions CI | [`demo/api.py`](demo/api.py), [`demo/__main__.py`](demo/__main__.py), [`tests/`](tests) |

## Architecture

Generated from the compiled graph with `graph.get_graph().draw_mermaid()` (`python -m demo --mermaid`):

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	supervisor(supervisor)
	retriever(retriever)
	agent(agent)
	tools(tools<hr/><small><em>__tools = calculator, lookup</em></small>)
	writer(writer)
	critic(critic)
	human_review(human_review)
	finalize(finalize)
	__end__([<p>__end__</p>]):::last
	__start__ --> supervisor;
	agent -.-> tools;
	agent -.-> writer;
	critic -.-> finalize;
	critic -.-> human_review;
	critic -.-> writer;
	human_review -.-> finalize;
	human_review -.-> writer;
	retriever --> writer;
	supervisor -.-> agent;
	supervisor -.-> retriever;
	tools --> agent;
	writer --> critic;
	finalize --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

Flow:

1. **supervisor** asks the LLM for `{"route": "rag" | "tools", "reason": ...}` (JSON parsed defensively, safe default).
2. **retriever** (RAG path) returns the top BM25 chunks from `demo/docs/`, dropping weak matches.
3. **agent** (tools path) calls `lookup` / `calculator` through native tool calling; **tools** (`ToolNode`) executes
   them and loops back until the agent stops calling tools (guarded by `MAX_TOOL_ROUNDS`).
4. **writer** drafts an answer from the evidence only, citing `[source: file]` / `[tool: name]`.
5. **critic** returns `{"score": 0-1, "feedback": ...}`. Below `0.7` it sends feedback back to the writer until
   `max_iterations` is reached.
6. **human_review** (when `require_approval=true`) calls `interrupt()`; the thread is checkpointed and resumed later with
   `approve` or `revise` + feedback (which routes back to the writer).
7. **finalize** sets `final_answer` (flags it if the revision cap was hit without passing).

The bundled documents and lookup values describe a fictional company ("Example Cloud") and exist only as sample data.

## Quickstart

```bash
git clone https://github.com/mafzalkalwardev/langgraph-agentic-workflow-demo
cd langgraph-agentic-workflow-demo
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python -m demo                     # 3 scripted runs: RAG, parallel tools, human-in-the-loop (mock LLM, no key)
python -m demo "Is SSO available on the Business plan?"
python -m demo "What is 15% of the Pro annual plan price?" --approve     # pause for your approval
python -m demo --mermaid           # print the graph
pytest -q
```

### Use a real model

```bash
cp .env.example .env
# OpenAI
pip install -e ".[openai]"  && LLM_PROVIDER=openai OPENAI_API_KEY=sk-... python -m demo
# Open-source models via Ollama (use a tool-calling model such as llama3.1 or qwen2.5)
pip install -e ".[ollama]"  && ollama pull llama3.1 && LLM_PROVIDER=ollama python -m demo
```

### Persist threads in SQLite

```bash
CHECKPOINTER=sqlite SQLITE_PATH=checkpoints.sqlite python -m demo "What is 15% of the Pro annual plan price?" --approve --thread-id t1
```

### HTTP API

```bash
uvicorn demo.api:app --reload
curl -s localhost:8000/run -H 'content-type: application/json' \
  -d '{"question": "What is 15% of the Pro annual plan price?", "require_approval": true}'
# -> {"status": "awaiting_approval", "thread_id": "thread-...", "draft": "...", ...}
curl -s localhost:8000/resume -H 'content-type: application/json' \
  -d '{"thread_id": "thread-...", "action": "revise", "feedback": "Show the formula"}'
curl -s localhost:8000/resume -H 'content-type: application/json' \
  -d '{"thread_id": "thread-...", "action": "approve"}'
```

Endpoints: `GET /health`, `GET /graph` (Mermaid), `POST /run`, `POST /resume`. Interactive docs at `/docs`.

## Example run (real output, mock LLM)

`python -m demo`:

```text
provider=mock checkpointer=memory

=== [1/3] How long do I have to get a refund on an annual plan?
thread_id : example-1
route     : rag   iterations: 2   score: 0.9
trace:
  - supervisor: route=rag (question is answered by the knowledge base)
  - retriever: 2 chunks -> refund-policy.md(4.318), support-and-sla.md(2.666)
  - writer: draft v1
  - critic: score=0.50 (Cite the supporting evidence for each claim using [source: file] or [tool: name] tags.)
  - writer: draft v2
  - critic: score=0.90 (Grounded in the evidence and every claim is cited.)
  - finalize: done
answer    : Annual plans are eligible for a full refund within 30 days of purchase. After 30 days, annual plans can be cancelled to stop renewal, but the remaining term is not refunded. [source: refund-policy.md]

=== [2/3] How much more does the Business annual plan cost than the Pro annual plan?
thread_id : example-2
route     : tools   iterations: 2   score: 0.9
trace:
  - supervisor: route=tools (question needs exact values or arithmetic)
  - agent: tool calls -> lookup({'key': 'business_annual_price_usd'}), lookup({'key': 'pro_annual_price_usd'})
  - agent: tool calls -> calculator({'expression': '990 - 290'})
  - agent: finished tool use
  - writer: draft v1
  - critic: score=0.50 (Cite the supporting evidence for each claim using [source: file] or [tool: name] tags.)
  - writer: draft v2
  - critic: score=0.90 (Grounded in the evidence and every claim is cited.)
  - finalize: done
answer    : Reference value: business_annual_price_usd = 990. [tool: lookup] Reference value: pro_annual_price_usd = 290. [tool: lookup] Calculation: 990 - 290 = 700. [tool: calculator]

=== [3/3] What is 15% of the Pro annual plan price?  (human-in-the-loop)
[interrupt] paused at human_review (thread example-3, critic score 0.9)
[interrupt] draft: Reference value: pro_annual_price_usd = 290. [tool: lookup] Calculation: 15 / 100 * 290 = 43.5. [tool: calculator]
[human] scripted decision: {'action': 'approve'}
thread_id : example-3
route     : tools   iterations: 2   score: 0.9
trace:
  - supervisor: route=tools (question needs exact values or arithmetic)
  - agent: tool calls -> lookup({'key': 'pro_annual_price_usd'})
  - agent: tool calls -> calculator({'expression': '15 / 100 * 290'})
  - agent: finished tool use
  - writer: draft v1
  - critic: score=0.50 (Cite the supporting evidence for each claim using [source: file] or [tool: name] tags.)
  - writer: draft v2
  - critic: score=0.90 (Grounded in the evidence and every claim is cited.)
  - human_review: approved
  - finalize: done
answer    : Reference value: pro_annual_price_usd = 290. [tool: lookup] Calculation: 15 / 100 * 290 = 43.5. [tool: calculator]
```

In mock mode the first draft deliberately leaves out citations, so you can see the critic reject it and the writer
revise it. With a real model the loop only runs when the critic actually finds a problem.

## Project layout

```text
demo/
  state.py       typed graph state + reducers
  llm.py         provider switch (mock / openai / ollama) + deterministic MockChatModel
  retriever.py   BM25 retriever over demo/docs
  tools.py       calculator (AST-safe) + lookup tools
  nodes.py       prompts, nodes and conditional-edge functions
  graph.py       StateGraph assembly + checkpointer factory
  runner.py      run / resume helpers shared by CLI and API
  api.py         FastAPI app
  __main__.py    CLI (python -m demo)
tests/           pytest suite (graph paths, HITL, SQLite resume, API, CLI)
```

## Extending it

- Swap BM25 for embeddings (e.g. a local sentence-transformers model + FAISS/Chroma) in `retriever.py`; the node contract stays the same.
- Add a node by writing a function over `AgentState` and wiring it in `graph.py`.
- Use `langgraph.checkpoint.postgres` for multi-instance deployments.

## License

[MIT](LICENSE)
