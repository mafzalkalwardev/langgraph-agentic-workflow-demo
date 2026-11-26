from demo import runner
from demo.graph import build_graph, make_checkpointer
from demo.llm import MockChatModel


def test_rag_route_with_critic_revision_loop(graph):
    res = runner.run(graph, "How long do I have to get a refund on an annual plan?", thread_id="t-rag")
    assert res["status"] == "completed"
    assert res["route"] == "rag"
    assert "30 days" in res["answer"] and "[source: refund-policy.md]" in res["answer"]
    # first draft fails review (no citations), second passes
    assert res["iterations"] == 2
    assert any("critic: score=0.50" in t for t in res["trace"])
    assert res["score"] >= 0.7


def test_tool_route_uses_parallel_lookups_then_calculator(graph):
    res = runner.run(graph, "How much more does the Business annual plan cost than the Pro annual plan?", thread_id="t-tools")
    assert res["route"] == "tools"
    assert "990 - 290 = 700" in res["answer"]
    assert any("lookup" in t and t.count("lookup(") == 2 for t in res["trace"])


def test_max_iterations_caps_the_loop(graph):
    res = runner.run(graph, "How long do I have to get a refund on an annual plan?", thread_id="t-cap", max_iterations=1)
    assert res["iterations"] == 1
    assert "revision limit" in res["answer"]


def test_human_in_the_loop_interrupt_and_approve(graph):
    res = runner.run(graph, "What is 15% of the Pro annual plan price?", thread_id="t-hitl", require_approval=True)
    assert res["status"] == "awaiting_approval"
    assert res["interrupt"]["draft"].endswith("43.5. [tool: calculator]")
    assert res["answer"] is None

    done = runner.resume(graph, "t-hitl", action="approve")
    assert done["status"] == "completed"
    assert "43.5" in done["answer"]
    assert "human_review: approved" in done["trace"]


def test_human_revise_loops_back_to_writer(graph):
    runner.run(graph, "Is SSO available on the Business plan?", thread_id="t-rev", require_approval=True)
    res = runner.resume(graph, "t-rev", action="revise", feedback="Mention the plan name explicitly.")
    assert res["status"] == "awaiting_approval"  # writer -> critic -> human_review again
    assert any(t.startswith("human_review: revise") for t in res["trace"])
    done = runner.resume(graph, "t-rev", action="approve")
    assert done["status"] == "completed" and "SSO" in done["answer"]


def test_resume_without_pending_interrupt_raises(graph):
    import pytest

    with pytest.raises(LookupError):
        runner.resume(graph, "never-started")


def test_sqlite_checkpointer_persists_threads_across_graph_instances(tmp_path):
    db = str(tmp_path / "cp.sqlite")
    g1 = build_graph(MockChatModel(), make_checkpointer("sqlite", db))
    first = runner.run(g1, "What is 15% of the Pro annual plan price?", thread_id="persist", require_approval=True)
    assert first["status"] == "awaiting_approval"

    # A brand-new graph (e.g. after a server restart) resumes the same thread from SQLite.
    g2 = build_graph(MockChatModel(), make_checkpointer("sqlite", db))
    done = runner.resume(g2, "persist", action="approve")
    assert done["status"] == "completed" and "43.5" in done["answer"]


def test_mermaid_diagram_contains_all_nodes(graph):
    mermaid = graph.get_graph().draw_mermaid()
    for node in ("supervisor", "retriever", "agent", "tools", "writer", "critic", "human_review", "finalize"):
        assert node in mermaid
