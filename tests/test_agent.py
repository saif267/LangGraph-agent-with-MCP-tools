"""Offline tests: real MCP server and graph, scripted model (no API key needed)."""
import asyncio

from langchain_core.messages import AIMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

from graph import ask, build_graph
from main import CONNECTIONS


class ScriptedModel:
    """Returns prepared replies and records what it was sent."""

    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        self.seen.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def call(expression):
    tool_call = {"name": "calculate", "args": {"expression": expression}, "id": "c1"}
    return AIMessage("", tool_calls=[tool_call])


def run(model, *questions):
    async def go():
        async with MultiServerMCPClient(CONNECTIONS).session("demo") as session:
            graph = build_graph(model, await load_mcp_tools(session))
            return [await ask(graph, q, "test") for q in questions]

    return asyncio.run(go())


def test_tool_call_and_memory():
    model = ScriptedModel(call("6*7"), AIMessage("42"), AIMessage("84"))
    assert run(model, "What is 6*7?", "Double it") == ["42", "84"]
    assert "42" in model.seen[1][-1].text  # real MCP result reached the model
    assert any(m.content == "What is 6*7?" for m in model.seen[2])  # memory


def test_direct_answer_skips_tools():
    model = ScriptedModel(AIMessage("Hello!"))
    assert run(model, "Hi") == ["Hello!"]
    assert len(model.seen) == 1


def test_tool_failure_is_handled():
    model = ScriptedModel(call("1/0"), AIMessage("Sorry, I can't divide by zero."))
    assert run(model, "1/0?") == ["Sorry, I can't divide by zero."]
    assert model.seen[1][-1].status == "error"  # the model is told it failed
    assert "division by zero" in model.seen[1][-1].text


def test_invalid_input_and_model_failure():
    model = ScriptedModel(RuntimeError("down"), AIMessage("Back"))
    empty, failed, ok = run(model, "   ", "first", "second")
    assert empty.startswith("Sorry") and failed.startswith("Sorry") and ok == "Back"
    assert all(m.content != "first" for m in model.seen[-1])  # failed turn removed
