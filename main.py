"""Command-line chat. Run: python main.py"""
import asyncio
import os
import sys
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

from graph import ask, build_graph

SERVER = Path(__file__).with_name("mcp_server.py")
CONNECTIONS = {
    "demo": {"transport": "stdio", "command": sys.executable, "args": [str(SERVER)]}
}


async def main():
    load_dotenv()
    model_name = os.getenv("MODEL", "groq:openai/gpt-oss-20b")
    try:
        model = init_chat_model(model_name, temperature=0)
    except Exception as error:
        print(f"Could not start the model '{model_name}'. Check your .env file.\n{error}")
        return

    try:
        # One session keeps a single MCP server process alive for the whole chat.
        async with MultiServerMCPClient(CONNECTIONS).session("demo") as session:
            tools = await load_mcp_tools(session)
            print("Loaded MCP tools:", ", ".join(t.name for t in tools))
            print("Type 'new' to clear the conversation or 'exit' to quit.\n")

            graph = build_graph(model, tools)
            thread_id = str(uuid.uuid4())
            while True:
                try:
                    text = input("You: ")
                except (EOFError, KeyboardInterrupt):
                    break
                command = text.strip().lower()
                if command in {"exit", "quit"}:
                    break
                if command == "new":
                    thread_id = str(uuid.uuid4())
                    print("Agent: Started a new conversation.\n")
                    continue
                print(f"Agent: {await ask(graph, text, thread_id)}\n")
    except Exception as error:
        print(f"Sorry, I couldn't connect to the MCP server: {error}")
    print("Goodbye!")


if __name__ == "__main__":
    asyncio.run(main())
