"""
calculator.py — Safe arithmetic calculator tool.

Detection:
  Regex patterns match questions that contain evaluatable math expressions:
    - Basic arithmetic:   "234 * 456", "100 / 4 + 3"
    - Powers:             "2 ^ 10", "2 ** 10"
    - Math functions:     "sqrt(144)", "log(1000)", "sin(90)"
    - Percentages:        "15% of 200"  →  normalised to "15/100 * 200"
    - Bracketed groups:   "(3 + 4) * 7"

Evaluation:
  Uses Python's `ast` module with a strict SafeEvaluator visitor.
  No use of eval() or exec() — only whitelisted AST node types are permitted.
  Any attempt to access names, attributes, or call non-whitelisted functions
  raises ValueError, which is caught and returned as an error string.

Supported operators:   +  -  *  /  //  %  ** (and ^ rewritten to **)
Supported functions:   sqrt, abs, round, floor, ceil, log, log10,
                       sin, cos, tan, pi, e
"""

from __future__ import annotations

import re
import ast
import math
import operator
import logging

from app.agents.tools.base import BaseTool

logger = logging.getLogger(__name__)


# ── Safe evaluator ─────────────────────────────────────────────────────────────

_SAFE_BINARY_OPS = {
    ast.Add:      operator.add,
    ast.Sub:      operator.sub,
    ast.Mult:     operator.mul,
    ast.Div:      operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod:      operator.mod,
    ast.Pow:      operator.pow,
}

_SAFE_UNARY_OPS = {
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

_SAFE_FUNCTIONS: dict[str, callable] = {
    "sqrt":  math.sqrt,
    "abs":   abs,
    "round": round,
    "floor": math.floor,
    "ceil":  math.ceil,
    "log":   math.log,
    "log10": math.log10,
    "sin":   math.sin,
    "cos":   math.cos,
    "tan":   math.tan,
}

_SAFE_NAMES: dict[str, float] = {
    "pi": math.pi,
    "e":  math.e,
}


class _SafeEvaluator(ast.NodeVisitor):
    """
    Walks an AST and evaluates only whitelisted node types.
    Raises ValueError for anything not explicitly permitted.
    """

    def visit_Expression(self, node):
        return self.visit(node.body)

    def visit_Constant(self, node):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"Unsupported constant type: {type(node.value).__name__}")

    # Python < 3.8 compatibility
    def visit_Num(self, node):
        return node.n

    def visit_BinOp(self, node):
        op_type = type(node.op)
        if op_type not in _SAFE_BINARY_OPS:
            raise ValueError(f"Unsupported operator: {ast.dump(node.op)}")
        left = self.visit(node.left)
        right = self.visit(node.right)
        return _SAFE_BINARY_OPS[op_type](left, right)

    def visit_UnaryOp(self, node):
        op_type = type(node.op)
        if op_type not in _SAFE_UNARY_OPS:
            raise ValueError(f"Unsupported unary operator: {ast.dump(node.op)}")
        return _SAFE_UNARY_OPS[op_type](self.visit(node.operand))

    def visit_Call(self, node):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Only simple function calls are allowed (no attribute access)")
        func_name = node.func.id
        if func_name not in _SAFE_FUNCTIONS:
            raise ValueError(f"Function not allowed: '{func_name}'")
        args = [self.visit(arg) for arg in node.args]
        return _SAFE_FUNCTIONS[func_name](*args)

    def visit_Name(self, node):
        if node.id in _SAFE_NAMES:
            return _SAFE_NAMES[node.id]
        raise ValueError(f"Unknown name: '{node.id}'")

    def generic_visit(self, node):
        raise ValueError(f"Unsupported AST node: {type(node).__name__}")


def _safe_eval(expression: str) -> float:
    """Parse and evaluate a math expression without using eval()."""
    tree = ast.parse(expression, mode="eval")
    return _SafeEvaluator().visit(tree)


# ── Detection patterns ─────────────────────────────────────────────────────────

# Percentage pattern: "15% of 200"  →  group(1)=15, group(2)=200
_PERCENT_RE = re.compile(
    r'(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)',
    re.IGNORECASE,
)

# General math expression pattern — looks for numbers connected by operators,
# or function calls, or bracketed groups containing numbers.
_MATH_EXPR_RE = re.compile(
    r'(?:'
    r'(?:sqrt|abs|log10?|floor|ceil|round|sin|cos|tan)\s*\('   # function call
    r'|\(\s*-?\d'                                               # opening bracket with number
    r'|-?\d+(?:\.\d+)?\s*[\+\-\*\/\%\^]\s*-?\d'               # binary op
    r'|-?\d+(?:\.\d+)?\s*\*\*\s*-?\d'                          # explicit power
    r')',
    re.IGNORECASE,
)

# Extracts the core expression from a question like "what is 2 + 3?"
# Captures everything between an optional verb and the end / question mark.
_EXTRACT_EXPR_RE = re.compile(
    r'(?:calculate|compute|solve|evaluate|what\s+is|find|simplify|value\s+of)?\s*'
    r'([\d\s\+\-\*\/\%\^\(\)\.\,a-z]+?)\s*[=\?]?\s*$',
    re.IGNORECASE,
)


def _extract_expression(question: str) -> str:
    """
    Pull the mathematical expression out of a natural language question.
    Returns the expression string, or the whole question on failure.
    """
    q = question.strip()

    # Rewrite "X% of Y" → "(X/100) * Y" before anything else
    percent_match = _PERCENT_RE.search(q)
    if percent_match:
        x, y = percent_match.group(1), percent_match.group(2)
        return f"({x}/100) * {y}"

    # Try to extract a clean expression via the extractor regex
    m = _EXTRACT_EXPR_RE.search(q)
    if m:
        candidate = m.group(1).strip()
        # Replace ^ with ** for Python compatibility
        candidate = re.sub(r'\^', '**', candidate)
        return candidate

    # Fallback: strip leading question words and return the rest
    cleaned = re.sub(
        r'^(?:what\s+is|calculate|compute|solve|evaluate|find|value\s+of)\s+',
        '', q, flags=re.IGNORECASE,
    ).rstrip('?=').strip()
    return re.sub(r'\^', '**', cleaned)


# ── Calculator tool ────────────────────────────────────────────────────────────

class CalculatorTool(BaseTool):

    @property
    def name(self) -> str:
        return "calculator"

    @property
    def description(self) -> str:
        return (
            "Evaluates arithmetic expressions including +, -, *, /, **, %, "
            "and math functions (sqrt, sin, cos, log, etc.).  "
            "Also handles percentage calculations."
        )

    def can_handle(self, question: str) -> tuple[bool, str]:
        """
        Return (True, extracted_expression) if the question contains
        a computable math expression; otherwise (False, "").
        """
        q = question.strip()

        # Fast path: percentage
        if _PERCENT_RE.search(q):
            return True, _extract_expression(q)

        # General math expression
        if _MATH_EXPR_RE.search(q):
            return True, _extract_expression(q)

        return False, ""

    def execute(self, tool_input: str) -> str:
        """
        Safely evaluate the expression and return a formatted result string.
        Never raises — all errors are caught and returned as user-friendly text.
        """
        expression = re.sub(r'\^', '**', tool_input.strip())
        logger.info("Calculator: evaluating expression=%r", expression)

        try:
            result = _safe_eval(expression)

            # Format integer results without decimal point
            if isinstance(result, float) and result.is_integer():
                formatted = str(int(result))
            else:
                formatted = f"{result:.6g}"   # up to 6 significant figures

            logger.info("Calculator: %s = %s", expression, formatted)
            return f"**{tool_input.strip()}** = **{formatted}**"

        except ZeroDivisionError:
            logger.warning("Calculator: division by zero in expression=%r", expression)
            return f"Cannot evaluate **{tool_input.strip()}** — division by zero."

        except (ValueError, TypeError) as e:
            logger.warning("Calculator: evaluation error expression=%r error=%s", expression, e)
            return (
                f"Could not evaluate **{tool_input.strip()}**.  "
                f"Please check the expression is valid arithmetic."
            )

        except Exception as e:
            logger.error("Calculator: unexpected error expression=%r error=%s", expression, e)
            return f"An unexpected error occurred while calculating **{tool_input.strip()}**."
