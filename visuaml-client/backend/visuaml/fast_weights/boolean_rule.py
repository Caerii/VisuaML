"""A checked three-record decision language with a finite Boolean interface."""

import ast
from dataclasses import dataclass
from keyword import iskeyword
import re
from typing import Mapping


FIELDS = ("notebook", "archive", "dispatch")
ALL_STATES = 0xFF
VARIABLE_MASKS = {"n": 0xAA, "a": 0xCC, "d": 0xF0}
ARITIES = {"not": 1, "and": 2, "or": 2, "xor": 2, "one": 3}


def _apply(operator, inputs, all_states=ALL_STATES):
    if operator == "not":
        return all_states ^ inputs[0]
    a, b = inputs[:2]
    if operator == "and":
        return a & b
    if operator == "or":
        return a | b
    if operator == "xor":
        return a ^ b
    c = inputs[2]
    return (a ^ b ^ c) & (all_states ^ (a & b & c))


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


def _compile_node(node, variables, all_states):
    if isinstance(node, ast.Name) and node.id in variables:
        return variables[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return _apply("not", [_compile_node(node.operand, variables, all_states)], all_states)
    if isinstance(node, ast.BoolOp):
        operator = "and" if isinstance(node.op, ast.And) else "or"
        mask = _compile_node(node.values[0], variables, all_states)
        for operand in node.values[1:]:
            mask = _apply(operator, [mask, _compile_node(operand, variables, all_states)])
        return mask
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitXor):
        return _apply("xor", [_compile_node(node.left, variables, all_states),
                              _compile_node(node.right, variables, all_states)])
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "exactly_one" and len(node.args) == 3 and not node.keywords):
        return _apply("one", [_compile_node(value, variables, all_states) for value in node.args], all_states)
    raise ValueError(f"Unsupported rule expression: {type(node).__name__}.")


def compile_infix_mask(expression: str) -> int:
    """Typecheck restricted infix syntax without executing the syntax tree."""
    return _parse_infix(expression, VARIABLE_MASKS, ALL_STATES)


def _parse_infix(expression, variables, all_states):
    if not isinstance(expression, str) or len(expression) > 256:
        raise ValueError("Rule expression must be a bounded string.")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError("Malformed infix rule expression.") from exc
    return _compile_node(tree.body, variables, all_states)


def compile_boolean_mask(expression: str, variables: tuple[str, ...]) -> int:
    """Compile a Boolean expression over the explicitly ordered input variables."""
    if (not 1 <= len(variables) <= 12
            or any(not isinstance(name, str) or not name.isidentifier() or iskeyword(name) for name in variables)
            or len(set(variables)) != len(variables)):
        raise ValueError("Provide one through twelve distinct input identifiers.")
    rows = 1 << len(variables)
    atoms = {name: sum(1 << row for row in range(rows) if row & (1 << i))
             for i, name in enumerate(variables)}
    return _parse_infix(expression, atoms, (1 << rows) - 1)


def compile_logic_aliases(expression: str, variables: tuple[str, ...]) -> int:
    """Accept AND/OR/NOT and &&/||/! in the restricted and/or/not grammar."""
    if not isinstance(expression, str) or len(expression) > 256:
        raise ValueError("Rule expression must be a bounded string.")
    # The two notations have the same precedence on this subset. Operators
    # outside it (including comparison and bitwise XOR) cannot be mixed here.
    aliases = {"AND": "and", "OR": "or", "NOT": "not", "&&": "and", "||": "or", "!": "not"}
    tokens = re.findall(r"[A-Za-z]+|&&|\|\||[!()]|\s+|.", expression, flags=re.DOTALL)
    if any(not (token.isalpha() or token.isspace() or token in ("(", ")") or token in aliases)
           for token in tokens):
        raise ValueError("Alias syntax allows only Boolean variables, parentheses, and logical operators.")
    canonical = " ".join(aliases.get(token, token) for token in tokens if not token.isspace())
    return compile_boolean_mask(canonical, variables)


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
