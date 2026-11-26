import json

import pytest

from demo.llm import MockChatModel, get_llm, parse_json_object
from demo.retriever import get_retriever, tokenize
from demo.tools import calculator, lookup, safe_calculate


def test_retriever_ranks_relevant_doc_first():
    hits = get_retriever().search("refund annual plan", k=3)
    assert hits and hits[0]["source"] == "refund-policy.md"
    assert all(h["score"] > 0 for h in hits)


def test_retriever_returns_nothing_for_unrelated_query():
    assert get_retriever().search("zebra migration patterns") == []


def test_tokenize_drops_stopwords():
    assert tokenize("What is the SLA for the Business plan?") == ["sla", "business", "plan"]


@pytest.mark.parametrize(
    "expr,expected",
    [("2 + 3 * 4", 14), ("15 / 100 * 290", 43.5), ("-(4 - 10)", 6), ("2 ** 10", 1024)],
)
def test_safe_calculate(expr, expected):
    assert safe_calculate(expr) == expected


@pytest.mark.parametrize("expr", ["__import__('os')", "open('x')", "a + 1", "2 ** 1000"])
def test_calculator_rejects_unsafe_input(expr):
    assert calculator.invoke({"expression": expr}).startswith("error:")


def test_lookup_tool():
    assert lookup.invoke({"key": "pro annual price usd"}) == "pro_annual_price_usd = 290"
    assert "unknown key" in lookup.invoke({"key": "nope"})


def test_parse_json_object_handles_fenced_output():
    assert parse_json_object('Sure!\n```json\n{"route": "rag"}\n```') == {"route": "rag"}
    assert parse_json_object("no json here") == {}


def test_provider_switch():
    assert isinstance(get_llm("mock"), MockChatModel)
    with pytest.raises(ValueError):
        get_llm("does-not-exist")


def test_mock_router_is_deterministic():
    m = MockChatModel()
    assert json.loads(m._route("What is 15% of the Pro price?"))["route"] == "tools"
    assert json.loads(m._route("Is SSO available?"))["route"] == "rag"
