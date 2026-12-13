"""Safe arithmetic formulas the organization proposes for its own decision models.

Agents may propose how a team member's chance of contributing accepted work depends on
measured quantities; the formula is then scored against recorded outcomes next to the
built-in ones (``adaptive.team_model``). A formula is data, never code: it is parsed into a
small arithmetic tree over whitelisted variables and functions and evaluated without
``eval``. Constants are floats (so ``**`` cannot build huge integers) and any arithmetic
error makes the formula invalid for that input rather than raising into the organization.
"""
from __future__ import annotations

import ast
import math
from typing import Callable, Mapping

#: Variables a team-member formula may use.
TEAM_MEMBER_VARIABLES = {
    "p": "this member's posterior chance of producing accepted work in the task's family",
    "c": "this member's measured complementarity with the team's best member (1 for the best)",
    "p_best": "the best member's chance",
    "n": "team size",
    "rank": "0 for the best member, then 1, 2, ... by decreasing p",
}
_FUNCTIONS: dict[str, Callable[..., float]] = {
    "min": min, "max": max, "exp": math.exp, "log": math.log, "sqrt": math.sqrt, "abs": abs,
}
_BINARY = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
           ast.Div: lambda a, b: a / b, ast.Pow: lambda a, b: a ** b}
MAX_EXPRESSION_CHARS = 400  # a formula is a short model, not a program
MAX_NODES = 80


def compile_formula(expression: str, variables: Mapping[str, str] = TEAM_MEMBER_VARIABLES) -> Callable[[Mapping[str, float]], float]:
    """Parse ``expression`` into an evaluator; raise ``ValueError`` if it is not a safe formula."""
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("formula must be non-empty text")
    if len(expression) > MAX_EXPRESSION_CHARS:
        raise ValueError(f"formula exceeds {MAX_EXPRESSION_CHARS} characters")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"formula is not an arithmetic expression: {exc.msg}") from None
    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_NODES:
        raise ValueError(f"formula has more than {MAX_NODES} terms")
    for node in nodes:
        if isinstance(node, (ast.Expression, ast.Load, ast.operator, ast.unaryop)):
            if isinstance(node, ast.operator) and type(node) not in _BINARY:
                raise ValueError(f"operator {type(node).__name__} is not allowed")
            if isinstance(node, ast.unaryop) and not isinstance(node, (ast.USub, ast.UAdd)):
                raise ValueError(f"operator {type(node).__name__} is not allowed")
            continue
        if isinstance(node, ast.BinOp) or isinstance(node, ast.UnaryOp):
            continue
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError("only numeric constants are allowed")
            continue
        if isinstance(node, ast.Name):
            if node.id not in variables and node.id not in _FUNCTIONS:
                raise ValueError(f"unknown name {node.id!r}; allowed: {sorted(variables)} and {sorted(_FUNCTIONS)}")
            continue
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCTIONS or node.keywords:
                raise ValueError("only min, max, exp, log, sqrt and abs may be called")
            continue
        raise ValueError(f"{type(node).__name__} is not allowed in a formula")

    def evaluate(node: ast.AST, env: Mapping[str, float]) -> float:
        if isinstance(node, ast.Expression):
            return evaluate(node.body, env)
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, ast.Name):
            return float(env[node.id])
        if isinstance(node, ast.UnaryOp):
            value = evaluate(node.operand, env)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp):
            result = _BINARY[type(node.op)](evaluate(node.left, env), evaluate(node.right, env))
            if isinstance(result, complex):
                raise ValueError("complex result")
            return float(result)
        if isinstance(node, ast.Call):
            return float(_FUNCTIONS[node.func.id](*[evaluate(a, env) for a in node.args]))  # type: ignore[union-attr]
        raise ValueError("unsupported node")

    def run(env: Mapping[str, float]) -> float:
        return evaluate(tree, env)

    return run


def evaluate_probability(fn: Callable[[Mapping[str, float]], float], env: Mapping[str, float]) -> float | None:
    """A formula's value as a probability in [0, 1]; None when it is undefined for ``env``."""
    try:
        value = fn(env)
    except (ArithmeticError, ValueError, TypeError, KeyError):
        return None
    if value != value or value in (math.inf, -math.inf):  # NaN or infinite
        return None
    return min(1.0, max(0.0, value))


__all__ = ["TEAM_MEMBER_VARIABLES", "MAX_EXPRESSION_CHARS", "compile_formula", "evaluate_probability"]
