"""Tools available to the tool-using agent. Both are offline and deterministic."""

from __future__ import annotations

import ast
import json
import operator
from pathlib import Path

from langchain_core.tools import tool

_LOOKUP_PATH = Path(__file__).parent / "data_lookup.json"

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval(node.operand))
    raise ValueError(f"unsupported expression element: {type(node).__name__}")


def safe_calculate(expression: str) -> float:
    """Evaluate arithmetic without eval(): only numbers and + - * / % // ** are allowed."""
    if len(expression) > 200:
        raise ValueError("expression too long")
    result = _eval(ast.parse(expression, mode="eval"))
    return round(result, 6) if isinstance(result, float) else result


@tool
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression, e.g. '0.15 * 290' or '(600 - 60) / 60'."""
    try:
        return str(safe_calculate(expression))
    except (ValueError, SyntaxError, ZeroDivisionError) as exc:
        return f"error: {exc}"


def _lookup_table() -> dict:
    data = json.loads(_LOOKUP_PATH.read_text(encoding="utf-8"))
    data.pop("_note", None)
    return data


@tool
def lookup(key: str) -> str:
    """Look up a reference value (plan prices, rate limits) from the local sample dataset.

    Use snake_case keys such as 'pro_annual_price_usd' or 'business_rate_limit_per_minute'.
    Returns 'unknown key' plus the list of valid keys if the key is not found.
    """
    table = _lookup_table()
    norm = key.strip().lower().replace(" ", "_").replace("-", "_")
    if norm in table:
        return f"{norm} = {table[norm]}"
    return f"unknown key '{key}'. valid keys: {', '.join(sorted(table))}"


TOOLS = [calculator, lookup]
LOOKUP_KEYS = sorted(_lookup_table())
