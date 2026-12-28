"""LangGraph agent: agent node -> (conditional edge) -> tools node or END."""
from langchain_core.messages import HumanMessage, RemoveMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

SYSTEM_PROMPT = (
    "You are a polite, helpful assistant. Use the available tools for arithmetic, "
    "current time and word counting; otherwise answer directly. Use the earlier "
    "conversation to understand follow-up questions. If a tool fails or the request "
    "is unclear, apologise briefly and say what you need. Never invent tool results."
)
MAX_INPUT_CHARS = 2000


def should_continue(state: MessagesState) -> str:
    """Route to the tools node if the model requested a tool, else finish."""
    messages = state["messages"]  # can be empty after a rolled-back first turn
    return "tools" if messages and getattr(messages[-1], "tool_calls", None) else END


def tool_error_message(error: Exception) -> str:
    return f"Sorry, the tool failed: {error}. Explain this politely to the user."


def build_graph(model, tools, checkpointer=None):
    model_with_tools = model.bind_tools(tools)

    async def agent_node(state: MessagesState):
        messages = [SystemMessage(SYSTEM_PROMPT)] + state["messages"]
        return {"messages": [await model_with_tools.ainvoke(messages)]}

    builder = StateGraph(MessagesState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", ToolNode(tools, handle_tool_errors=tool_error_message))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    builder.add_edge("tools", "agent")
    return builder.compile(checkpointer=checkpointer or InMemorySaver())


async def ask(graph, text: str, thread_id: str) -> str:
    """Run one conversation turn. Always returns a polite, printable string."""
    text = text.strip()
    if not any(ch.isalnum() for ch in text):
        return "Sorry, I didn't catch that. Could you please type a question?"
    if len(text) > MAX_INPUT_CHARS:
        return f"Sorry, please keep your message under {MAX_INPUT_CHARS} characters."

    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 12}
    before = (await graph.aget_state(config)).values.get("messages", [])
    known_ids = {m.id for m in before}
    try:
        result = await graph.ainvoke({"messages": [HumanMessage(text)]}, config)
        return result["messages"][-1].text or "Sorry, I have no answer. Please rephrase."
    except Exception as error:
        # Remove the half-finished turn so it cannot corrupt the memory.
        after = (await graph.aget_state(config)).values.get("messages", [])
        new = [RemoveMessage(id=m.id) for m in after if m.id not in known_ids]
        if new:
            await graph.aupdate_state(config, {"messages": new}, as_node="agent")
        return (
            "Sorry, something went wrong and I couldn't complete that. "
            f"Please try again. (Details: {type(error).__name__})"
        )
