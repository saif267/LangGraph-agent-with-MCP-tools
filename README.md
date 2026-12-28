# LangGraph Agent with MCP Tools

A command-line chat agent built with LangGraph that uses tools served by a local MCP server.

## How it works

    START -> agent --(tool requested?)--> tools --> agent
                    \--(no)-------------> END

| Requirement | Where |
|---|---|
| MCP integration | `mcp_server.py` (server), `main.py` (stdio client) |
| Tool loading | `load_mcp_tools()` in `main.py` |
| Tool calling | `bind_tools` and `ToolNode` in `graph.py` |
| Conditional edges | `should_continue` in `graph.py` |
| Memory | `InMemorySaver` with a `thread_id` in `graph.py` |
| Error handling | `ask()` and `tool_error_message()` in `graph.py` |

Tools: `calculate`, `get_current_time`, `count_words`.

## Setup (Python 3.10 or newer)

    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    cp .env.example .env             # Windows: copy .env.example .env

Edit `.env` and add your API key (Groq or Gemini).

## Run

    python main.py

The MCP server starts automatically. Type `new` to clear memory, `exit` to quit.

## Example questions

1. `What is (125 + 75) * 4?`
2. `Now divide that by 5` (follow-up, uses memory)
3. `What time is it in Asia/Karachi?`
4. `And in London?` (follow-up)
5. `What is 10 / 0?` (tool failure)
6. `???` (invalid input)

## Test (no API key or internet needed)

    python -m pytest -v

The tests use the real MCP server and graph with a scripted model in place of the LLM.

## Limitations

- Memory lasts only while the program is running.
- Answers from the live model can vary in wording.
