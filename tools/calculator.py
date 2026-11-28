"""A small calculator that evaluates arithmetic syntax without using eval()."""

import ast
import math
import operator

OPERATORS = {
	ast.Add: operator.add,
	ast.Sub: operator.sub,
	ast.Mult: operator.mul,
	ast.Div: operator.truediv,
	ast.FloorDiv: operator.floordiv,
	ast.Mod: operator.mod,
	ast.Pow: operator.pow,
}


def _evaluate(node: ast.AST) -> float:
	if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
		return float(node.value)
	if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
		value = _evaluate(node.operand)
		return value if isinstance(node.op, ast.UAdd) else -value
	if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
		left, right = _evaluate(node.left), _evaluate(node.right)
		if isinstance(node.op, ast.Pow) and abs(right) > 10:
			raise ValueError("Exponent magnitude is limited to 10")
		result = OPERATORS[type(node.op)](left, right)
		if not math.isfinite(result) or abs(result) > 1e100:
			raise ValueError("Result is outside the supported numeric range")
		return float(result)
	raise ValueError("Only basic arithmetic expressions are allowed")


def calculate(expression: str) -> int | float:
	"""Evaluate bounded arithmetic using numbers and +, -, *, /, //, %, **."""
	if not isinstance(expression, str) or not expression.strip() or len(expression) > 200:
		raise ValueError("Enter an arithmetic expression of at most 200 characters")
	try:
		tree = ast.parse(expression, mode="eval")
	except SyntaxError as exc:
		raise ValueError("Invalid arithmetic expression") from exc
	if sum(1 for _ in ast.walk(tree)) > 40:
		raise ValueError("Expression is too complex")
	result = _evaluate(tree.body)
	return int(result) if result.is_integer() else result
