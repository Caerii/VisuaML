"""A checked three-record decision language with a finite Boolean interface."""

import ast
from dataclasses import dataclass
from typing import Mapping


FIELDS = ("notebook", "archive", "dispatch")
ALL_STATES = 0xFF
VARIABLE_MASKS = {"n": 0xAA, "a": 0xCC, "d": 0xF0}
ARITIES = {"not": 1, "and": 2, "or": 2, "xor": 2, "one": 3}


def _apply(operator, inputs):
    if operator == "not":
        return ALL_STATES ^ inputs[0]
    a, b = inputs[:2]
    if operator == "and":
        return a & b
    if operator == "or":
        return a | b
    if operator == "xor":
        return a ^ b
    c = inputs[2]
    return (a ^ b ^ c) & (ALL_STATES ^ (a & b & c))


def compile_mask(expression: str) -> int:
    """Typecheck a bounded postfix expression and compile all eight outcomes."""
    if not isinstance(expression, str) or len(expression) > 256:
        raise ValueError("Rule expression must be a bounded string.")
    stack = []
    for token in expression.split():
        if token in VARIABLE_MASKS:
            stack.append(VARIABLE_MASKS[token])
        elif token in ARITIES and len(stack) >= ARITIES[token]:
            arity = ARITIES[token]
            result = _apply(token, stack[-arity:])
            stack[-arity:] = [result]
        else:
            raise ValueError(f"Unexpected rule token or missing operands: {token!r}.")
    if len(stack) != 1:
        raise ValueError("A rule must leave exactly one Boolean result.")
    return stack[0]


def _compile_node(node):
    if isinstance(node, ast.Name) and node.id in VARIABLE_MASKS:
        return VARIABLE_MASKS[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return _apply("not", [_compile_node(node.operand)])
    if isinstance(node, ast.BoolOp):
        operator = "and" if isinstance(node.op, ast.And) else "or"
        mask = _compile_node(node.values[0])
        for operand in node.values[1:]:
            mask = _apply(operator, [mask, _compile_node(operand)])
        return mask
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitXor):
        return _apply("xor", [_compile_node(node.left), _compile_node(node.right)])
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "exactly_one" and len(node.args) == 3 and not node.keywords):
        return _apply("one", [_compile_node(value) for value in node.args])
    raise ValueError(f"Unsupported rule expression: {type(node).__name__}.")


def compile_infix_mask(expression: str) -> int:
    """Typecheck restricted infix syntax without executing the syntax tree."""
    if not isinstance(expression, str) or len(expression) > 256:
        raise ValueError("Rule expression must be a bounded string.")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError("Malformed infix rule expression.") from exc
    return _compile_node(tree.body)


@dataclass(frozen=True)
class BooleanRule:
    """Executable rule over trusted current record values."""

    codes: tuple[str, str, str]
    mask: int
    positive_label: str

    @classmethod
    def compile(cls, specification: Mapping, *, notation="postfix"):
        allowed = {*FIELDS, "expression", "positive_label"}
        if not isinstance(specification, Mapping) or specification.keys() != allowed:
            raise ValueError("Expected three comparison literals, one expression and an A/B label.")
        codes = tuple(specification[field] for field in FIELDS)
        if any(not isinstance(code, str) or not code or len(code) > 64 for code in codes):
            raise ValueError("Each literal code must be a nonempty bounded string.")
        label = specification["positive_label"]
        if label not in ("A", "B"):
            raise ValueError("Decision label must be A or B.")
        compilers = {"postfix": compile_mask, "infix": compile_infix_mask}
        if notation not in compilers:
            raise ValueError("Unknown rule notation.")
        return cls(codes, compilers[notation](specification["expression"]), label)

    def decide(self, records: Mapping[str, str]) -> str:
        valuation = sum(1 << i for i, field in enumerate(FIELDS)
                        if records[field] == self.codes[i])
        positive = bool(self.mask & (1 << valuation))
        other = "B" if self.positive_label == "A" else "A"
        return self.positive_label if positive else other
