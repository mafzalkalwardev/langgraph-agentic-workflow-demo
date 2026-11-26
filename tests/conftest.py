import pytest

from demo.graph import build_graph, make_checkpointer
from demo.llm import MockChatModel


@pytest.fixture
def graph():
    return build_graph(MockChatModel(), make_checkpointer("memory"))
