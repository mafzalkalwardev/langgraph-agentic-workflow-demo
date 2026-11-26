from fastapi.testclient import TestClient

from demo.__main__ import main
from demo.api import create_app
from demo.graph import build_graph, make_checkpointer
from demo.llm import MockChatModel


def _client():
    return TestClient(create_app(build_graph(MockChatModel(), make_checkpointer("memory"))))


def test_api_run_and_resume():
    with _client() as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert "supervisor" in client.get("/graph").json()["mermaid"]

        r = client.post("/run", json={"question": "What is 15% of the Pro annual plan price?", "require_approval": True})
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "awaiting_approval"

        r2 = client.post("/resume", json={"thread_id": body["thread_id"], "action": "approve"})
        assert r2.status_code == 200 and "43.5" in r2.json()["answer"]


def test_api_resume_unknown_thread_404():
    with _client() as client:
        assert client.post("/resume", json={"thread_id": "missing"}).status_code == 404


def test_api_validates_input():
    with _client() as client:
        assert client.post("/run", json={"question": ""}).status_code == 422


def test_cli_runs_examples(capsys):
    assert main(["--provider", "mock"]) == 0
    out = capsys.readouterr().out
    assert out.count("answer    :") == 3
    assert "[interrupt] paused at human_review" in out


def test_cli_revise_flag(capsys):
    assert main(["Is SSO available on the Business plan?", "--approve", "--revise", "Be brief."]) == 0
    out = capsys.readouterr().out
    assert "human_review: revise (Be brief.)" in out and "human_review: approved" in out
