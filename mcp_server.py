"""MCP server exposing three tools over stdio."""
import ast
import operator
from datetime import datetime
from zoneinfo import ZoneInfo

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("demo-tools", log_level="WARNING")

OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _evaluate(node):
    """Safely evaluate an arithmetic syntax tree (no eval())."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > 100 or abs(left) > 1e6):
            raise ValueError("Power is too large")
        return OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in OPERATORS:
        return OPERATORS[type(node.op)](_evaluate(node.operand))
    raise ValueError("Only numbers and + - * / % ** ( ) are allowed")


@mcp.tool()
def calculate(expression: str) -> str:
    """Evaluate an arithmetic expression, for example '(12 + 8) * 3'."""
    if len(expression) > 200:
        raise ValueError("Expression is too long")
    return str(_evaluate(ast.parse(expression, mode="eval").body))


@mcp.tool()
def get_current_time(timezone: str = "UTC") -> str:
    """Get the current date and time in an IANA timezone, e.g. 'Asia/Karachi'."""
    return datetime.now(ZoneInfo(timezone)).strftime("%A, %d %B %Y, %H:%M %Z")


@mcp.tool()
def count_words(text: str) -> str:
    """Count the words and characters in a piece of text."""
    return f"{len(text.split())} words, {len(text)} characters"


if __name__ == "__main__":
    mcp.run(transport="stdio")
