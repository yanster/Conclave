"""Check explicit numerical equalities in visible answers without executing model code."""

import ast
from fractions import Fraction
import operator
import re


OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
NUMBER_EXPR = re.compile(r"[0-9.() +*/\-]+")


def value(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return Fraction(str(node.value))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        operand = value(node.operand)
        return -operand if isinstance(node.op, ast.USub) else operand
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        return OPS[type(node.op)](value(node.left), value(node.right))
    raise ValueError("unsupported expression")


def arithmetic_errors(answer):
    errors = []
    for original in answer.splitlines():
        line = original.strip()
        if "=" not in line or len(line) > 350:
            continue
        # Only compare complete, purely numeric sides. Substrings of a symbolic
        # equation or an approximation could have a different meaning.
        # Only strip a leading prose label ('Total: 2 + 2 = 4'), never numeric ratios ('16:9 = 1.78').
        label_match = re.match(r"^[^=]*?:\s+(.+)$", line)
        if label_match:
            line = label_match.group(1).strip()
        elif line.startswith("- "):
            continue
        line = re.sub(r"(?<![\d)])\*\*([-+]?\d+(?:\.\d+)?)\*\*(?![\d(])", r"\1", line)
        line = line.replace("$", "").replace("`", "").rstrip(". ")
        for mark, op in [(r"\times", "*"), (r"\cdot", "*"), ("×", "*"), ("÷", "/"), ("−", "-")]:
            line = line.replace(mark, op)
        line = line.replace("[", "(").replace("]", ")")
        sides = [part.strip() for part in line.split("=")]
        if len(sides) >= 3 and not NUMBER_EXPR.fullmatch(sides[0]):
            sides = sides[1:]  # An assignment like P(high|+) = expr1 = expr2.
        if not all(NUMBER_EXPR.fullmatch(part) for part in sides):
            continue
        try:
            values = [value(ast.parse(part, mode="eval").body) for part in sides]
        except (SyntaxError, ValueError, ArithmeticError, RecursionError):
            continue
        for left, right, a, b in zip(sides, sides[1:], values, values[1:]):
            # Allow ordinary decimal rounding. Flag only disagreements large
            # enough to be useful as feedback for the next round.
            if abs(a - b) > max(Fraction(1, 100), max(abs(a), abs(b)) / 200):
                errors.append(f"Recheck {left} = {right}. The sides evaluate to {a} and {b}.")
                break
    return errors
