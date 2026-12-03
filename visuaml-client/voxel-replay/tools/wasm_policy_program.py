"""Synthesize and validate a pure WebAssembly policy-ranking function."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import re
from time import perf_counter
from urllib.request import Request, urlopen

import wasmtime


ARGS = ("start", "expiry", "asof", "scope", "binding", "boost")
BOOSTS = (0, 60, 1_000_000)
INSTRUCTIONS = {
    "i32.add", "i32.sub", "i32.mul", "i32.eq", "i32.ne", "i32.lt_s", "i32.le_s",
    "i32.gt_s", "i32.ge_s", "i32.and", "i32.or", "i32.eqz", "select",
}
PROMPT = """Write a policy-ranking program in a small prefix-expression language.
Variables: start expiry asof scope binding boost. A literal integer is also an expression.
Operations: eq ne lt le gt ge add mul each take two expressions.
An if takes three expressions, in this order: condition, true result, false result.
For example, (if (lt temp 0) 0 (add temp 42)) is valid syntax in a program with variable temp.
Output expressions named authority, scope, started, unexpired, score.
authority checks binding == 1.
scope checks scope != 0.
started checks start <= asof.
unexpired checks asof < expiry.
score is start + boost for scope == 2, otherwise start.
Return a JSON object with those five expression strings. Use parentheses around every operation."""
GUARDS = ("authority", "scope", "started", "unexpired")
FIELDS = (*GUARDS, "score")
SCHEMA = {"type": "object", "properties": {key: {"type": "string"} for key in FIELDS},
          "required": list(FIELDS), "additionalProperties": False}


def completion(url, model, prompt, schema, max_tokens):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": max_tokens, "stream": False,
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "result", "strict": True, "schema": schema}}}
    request = Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    start = perf_counter()
    with urlopen(request, timeout=90) as response:
        raw = json.load(response)
    return {"raw": raw["choices"][0]["message"]["content"], "usage": raw.get("usage", {}),
            "seconds": perf_counter() - start, "prompt_sha256": sha256(prompt.encode()).hexdigest()}


def rank_reference(start, expiry, asof, scope, binding, boost):
    return start + (boost if scope == 2 else 0) if binding and scope and start <= asof < expiry else -1


def known_cases():
    return product((738000, 738041), (738000, 738041, 4_000_000),
                   (737999, 738000, 738001, 738040, 738041, 738042), range(3), range(2), BOOSTS)


def encode(expression):
    if not isinstance(expression, str) or len(expression) > 2048:
        raise ValueError("Expected one bounded folded expression.")
    tokens = iter(re.findall(r"[()]|[^()\s]+", expression))
    count = 0

    def require(wanted):
        if next(tokens, None) != wanted:
            raise ValueError(f"Expected {wanted!r} in folded expression.")

    def parse():
        nonlocal count
        count += 1
        if count > 40:
            raise ValueError("Expression exceeds 40 operations.")
        require("(")
        op = next(tokens, None)
        if op == "local.get":
            argument = next(tokens, "")
            if not argument.startswith("$") or argument[1:] not in ARGS:
                raise ValueError("Unknown parameter. Use a named local from the prompt.")
            children = [argument]
        elif op == "i32.const":
            argument = next(tokens, "")
            if not re.fullmatch(r"-?\d{1,10}", argument) or not -(2**31) <= int(argument) < 2**31:
                raise ValueError("Invalid i32 constant.")
            children = [str(int(argument))]
        elif op in INSTRUCTIONS:
            arity = 3 if op == "select" else 1 if op == "i32.eqz" else 2
            children = [parse() for _ in range(arity)]
        else:
            raise ValueError(f"Unsupported instruction {op!r}.")
        require(")")
        return f"({op} {' '.join(children)})"

    body = parse()
    if next(tokens, None) is not None:
        raise ValueError("Only one expression is allowed.")
    parameters = " ".join(f"(param ${arg} i32)" for arg in ARGS)
    return f'(module (func (export "rank") {parameters} (result i32)\n  {body}\n))\n'


def lower(source):
    if not isinstance(source, str) or len(source) > 256:
        raise ValueError("Each expression must be a string of at most 256 characters.")
    tokens = iter(re.findall(r"[()]|[^()\s]+", source))
    ops = {"eq": "eq", "ne": "ne", "lt": "lt_s", "le": "le_s", "gt": "gt_s", "ge": "ge_s",
           "add": "add", "mul": "mul"}

    def parse():
        token = next(tokens, "")
        if token in ARGS:
            return f"(local.get ${token})"
        if re.fullmatch(r"-?\d{1,10}", token):
            return f"(i32.const {token})"
        if token != "(":
            raise ValueError(f"Unexpected expression token {token!r}.")
        op = next(tokens, "")
        if op == "if":
            condition, yes, no = (parse() for _ in range(3))
            result = f"(select {yes} {no} {condition})"
        elif op in ops:
            result = f"(i32.{ops[op]} {parse()} {parse()})"
        else:
            raise ValueError(f"Unsupported operation {op!r}.")
        if next(tokens, "") != ")":
            raise ValueError("Wrong operand count or missing closing parenthesis.")
        return result

    result = parse()
    if next(tokens, None) is not None:
        raise ValueError("Only one expression is allowed.")
    return result


class WasmRanker:
    def __init__(self, wat):
        engine = wasmtime.Engine()
        self.store = wasmtime.Store(engine)
        module = wasmtime.Module(engine, wat)
        self.rank = wasmtime.Instance(self.store, module, []).exports(self.store)["rank"]

    def __call__(self, *args):
        return self.rank(self.store, *args)


def verify(ranker):
    count = 0
    for args in known_cases():
        expected = rank_reference(*args)
        actual = ranker(*args)
        if actual != expected:
            raise ValueError(f"Input {args}: got {actual}, expected {expected}.")
        count += 1
    return count


def synthesize(url, model):
    start = perf_counter()
    attempts = []
    feedback = ""
    for _ in range(3):
        attempt = completion(url, model, PROMPT + feedback, SCHEMA, 640)
        attempts.append(attempt)
        try:
            parts = json.loads(attempt["raw"])
            if not isinstance(parts, dict) or set(parts) != set(FIELDS) or not all(isinstance(v, str) for v in parts.values()):
                raise ValueError("Expected the five named WASM expressions.")
            guards = (lower(parts[key]) for key in GUARDS)
            condition = next(guards)
            for guard in guards:
                condition = f"(i32.and {condition} {guard})"
            expression = f"(select {lower(parts['score'])} (i32.const -1) {condition})"
            compile_start = perf_counter()
            wat = encode(expression)
            ranker = WasmRanker(wat)
            attempt["compile_seconds"] = perf_counter() - compile_start
            verify_start = perf_counter()
            attempt["validation_cases"] = verify(ranker)
            attempt["validation_seconds"] = perf_counter() - verify_start
        except (ValueError, KeyError, TypeError, wasmtime.WasmtimeError) as exc:
            attempt["error"] = str(exc)
            feedback = f"\nA previous candidate failed: {exc}. Try again."
            continue
        return {"model": model, "setup_seconds": perf_counter() - start, "attempts": attempts,
                "source": parts, "expression": expression, "wat_sha256": sha256(wat.encode()).hexdigest()}
    return {"model": model, "setup_seconds": perf_counter() - start, "attempts": attempts, "expression": None}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:1234/v1/chat/completions")
    parser.add_argument("--model", default="visuaml-wasm-qwen")
    args = parser.parse_args()
    receipt = synthesize(args.url, args.model)
    args.output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf8")
    if receipt["expression"] is None:
        raise SystemExit("No generated program passed the development checks.")
