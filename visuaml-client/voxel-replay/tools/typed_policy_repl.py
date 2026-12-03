"""Model-authored expressions with semantic typechecking and versioned weights inside WASM."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re
import struct
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
import wasmtime

from bench_wasm_hypernetwork import support, train_hypernetwork
from wasm_policy_program import BOOSTS, completion, known_cases, rank_reference


DAY, DAYS, SCOPE, AUTHORITY, BOOL = range(1, 6)
LIMIT = 64
NAMES = {word: i for i, word in enumerate(
    ("start", "expiry", "asof", "scope", "binding", "boost", "__literal__", "team", "other", "binding_yes"), 1)}
OPS = {name: (i, 3 if name == "if" else 2)
       for i, name in enumerate(("eq", "ne", "lt", "le", "add", "and", "if"), 20)}
ERRORS = {1: "program length", 2: "missing operand", 3: "type mismatch", 4: "unknown opcode",
          5: "unexpected result type", 6: "integer overflow", 7: "invalid input enum"}
PATCH_ERRORS = {1: "stale revision", 2: "expected Days", 3: "weight outside approved set"}
FALLBACK = ("(eq binding binding_yes)", "(ne scope other)", "(le start asof)", "(lt asof expiry)",
            "(if (eq scope team) (add start boost) start)")
CELL_TYPES = (BOOL, BOOL, BOOL, BOOL, DAY)
CELL_NAMES = ("authority", "scope", "started", "unexpired", "score")
CELL_RULES = (
    "Check equality. The literal identifier tokens are binding and binding_yes.",
    "Check inequality. The literal identifier tokens are scope and other.",
    "Check that start is less than or equal to asof. Put start first and asof second.",
    "Check that asof is strictly less than expiry. Put asof first and expiry second.",
    "If scope equals team, add start and boost. Otherwise return start.",
)
REPAIR_OPERANDS = (("binding", "binding_yes"), ("scope", "other"),
                   ("start", "asof"), ("asof", "expiry"))
SCHEMA = {"type": "object", "properties": {key: {"type": "string"} for key in CELL_NAMES},
          "required": list(CELL_NAMES), "additionalProperties": False}
PROMPT = """Write five cells for a typed policy REPL, as JSON strings authority, scope, started, unexpired, score.
Use small prefix expressions. Inputs start, asof and expiry are Day (calendar dates).
boost is Days (a duration); an integer literal is also Days.
scope, team and other are Scope. binding and binding_yes are Authority.
(eq a b) and (ne a b) require matching types. They produce Bool.
(le a b) and (lt a b) compare two dates or two durations. (and a b) combines two Bool.
(add date duration) produces Day. (if condition yes no) needs Bool and matching branch types.
authority is true for binding policies. scope is true unless scope is other.
started means effective by asof inclusive. unexpired means asof is strictly before expiry.
score returns start plus boost for team scope, start otherwise. First four cells return Bool, score returns Day.
Return source expressions, no explanation."""


def instructions(source):
    if not isinstance(source, str) or len(source) > 512:
        raise ValueError("Expected one source expression of at most 512 characters.")
    tokens = iter(re.findall(r"[()]|[^()\s]+", source))
    output = []

    def parse(depth):
        if depth > LIMIT:
            raise ValueError("Expression is too deeply nested.")
        token = next(tokens, "")
        if token in NAMES and token != "__literal__":
            output.append((NAMES[token], 0))
        elif re.fullmatch(r"-?\d{1,10}", token) and -(2**31) <= int(token) < 2**31:
            output.append((NAMES["__literal__"], int(token)))
        elif token == "(":
            name = next(tokens, "")
            if name not in OPS:
                raise ValueError(f"Unknown operation {name!r}.")
            code, arity = OPS[name]
            for _ in range(arity):
                parse(depth + 1)
            if next(tokens, "") != ")":
                raise ValueError(f"Expected {arity} operands for {name}.")
            output.append((code, 0))
        else:
            raise ValueError(f"Unexpected token {token!r}.")

    parse(1)
    if next(tokens, None) is not None or len(output) > LIMIT:
        raise ValueError("Expected a single bounded expression.")
    return output


def unpack_status(status):
    high, low = status >> 32, status & (2**32 - 1)
    if high:
        return {"error": ERRORS[high], "instruction": low}
    return {"value": low - 2**32 if low >= 2**31 else low}


class Repl:
    def __init__(self, module_bytes):
        engine = wasmtime.Engine()
        self.store = wasmtime.Store(engine)
        module = wasmtime.Module(engine, module_bytes)
        if module.imports:
            raise ValueError("The typed REPL requires an import-free guest.")
        self.exports = wasmtime.Instance(self.store, module, []).exports(self.store)

    def call(self, key, *args):
        return self.exports[key](self.store, *args)

    def state(self):
        return {"revision": self.call("revision"), "boost": self.call("boost")}

    def load(self, code):
        if not 1 <= len(code) <= LIMIT:
            raise ValueError("Invalid instruction count.")
        binary = struct.pack(f"<{2 * len(code)}i", *(word for pair in code for word in pair))
        self.exports["memory"].write(self.store, binary, self.call("scratch"))

    def check(self, code, expected):
        self.load(code)
        return unpack_status(self.call("check", len(code), expected))

    def evaluate(self, code, expected, inputs):
        self.load(code)
        return unpack_status(self.call("evaluate", len(code), expected, *inputs))

    def install(self, kind, weight, revision):
        result = self.call("install_weight", kind, weight, revision)
        return {"error": PATCH_ERRORS[result]} if result else self.state()


def build(path):
    src = Path(__file__).resolve().parent.parent / "guest" / "typed_policy_repl.rs"
    subprocess.run(["rustc", str(src), "--crate-type=cdylib", "--target=wasm32-unknown-unknown",
                    "--edition=2021", "-C", "opt-level=z", "-C", "panic=abort",
                    "-C", "link-arg=-zstack-size=16384", "-C", "link-arg=--initial-memory=65536",
                    "-C", "link-arg=--max-memory=65536", "-C", "link-arg=--strip-all", "-o", str(path)],
                   check=True, timeout=60)
    return path.read_bytes(), sha256(src.read_bytes()).hexdigest()


def admit(repl, source):
    codes = tuple(instructions(expr) for expr in source)
    diagnostics = [repl.check(code, kind) for code, kind in zip(codes, CELL_TYPES, strict=True)]
    if any("error" in diagnosis for diagnosis in diagnostics):
        raise ValueError(dict(zip(CELL_NAMES, diagnostics, strict=True)))
    return codes


def rank(repl, codes, inputs):
    results = [repl.evaluate(code, kind, inputs) for code, kind in zip(codes, CELL_TYPES, strict=True)]
    values = [result["value"] for result in results]
    return values[-1] if all(values[:-1]) else -1


def validate(repl, codes):
    count = 0
    for boost in BOOSTS:
        repl.install(DAYS, boost, repl.state()["revision"])
        for case in known_cases():
            if case[-1] == boost:
                actual, expected = rank(repl, codes, case[:-1]), rank_reference(*case)
                if actual != expected:
                    raise ValueError(f"Rank {case}: expected {expected}, got {actual}.")
                count += 1
    return count


def repair_cell(url, model, i, rule, rejected, diagnostic):
    prompt = f"Repair the typed REPL cell. {rule}\nRejected source: {rejected!r}. Diagnostic: {diagnostic}."
    if i < len(REPAIR_OPERANDS):
        left, right = REPAIR_OPERANDS[i]
        operations = ("eq", "ne") if i < 2 else ("lt", "le")
        schema = {"type": "object", "properties": {
            "operator": {"type": "string", "enum": list(operations)},
        }, "required": ["operator"], "additionalProperties": False}
        receipt = completion(url, model, prompt + f" Operands are fixed in order: {left}, {right}. "
                             "Select eq for equality, ne for inequality, lt for strictly less, or le for less or equal.",
                             schema, 70)
        operation = json.loads(receipt["raw"])["operator"]
        if operation not in operations:
            raise ValueError("Operator lies outside the repair grammar.")
        expression = f"({operation} {left} {right})"
    else:
        schema = {"type": "object", "properties": {
            "boost_when": {"type": "string", "enum": ["team", "other"]},
        }, "required": ["boost_when"], "additionalProperties": False}
        receipt = completion(url, model, prompt + " Select the scope that should receive the boost.", schema, 70)
        value = json.loads(receipt["raw"])["boost_when"]
        if value not in ("team", "other"):
            raise ValueError("Scope lies outside the repair grammar.")
        expression = f"(if (eq scope {value}) (add start boost) start)"
    receipt["lowered_repair"] = expression
    return receipt, expression


def author(module, model):
    repl = Repl(module)
    url = "http://127.0.0.1:1234/v1/chat/completions"
    receipt = completion(url, model, PROMPT, SCHEMA, 420)
    attempts = [receipt]
    response = json.loads(receipt["raw"])
    repl.install(DAYS, 60, 0)
    source = []
    def check_cell(expr, i, kind):
        code = instructions(expr)
        diagnostic = repl.check(code, kind)
        if "error" in diagnostic:
            raise ValueError(str(diagnostic))
        for start, expiry, asof, scope, binding, _ in known_cases():
            actual = repl.evaluate(code, kind, (start, expiry, asof, scope, binding))
            wanted = (int(binding == 1), int(scope != 0), int(start <= asof), int(asof < expiry),
                      start + (60 if scope == 2 else 0))[i]
            if actual.get("value") != wanted:
                raise ValueError(f"Inputs {(start, expiry, asof, scope, binding)}: expected {wanted}, got {actual}.")

    for i, (name, kind, rule) in enumerate(zip(CELL_NAMES, CELL_TYPES, CELL_RULES, strict=True)):
        expression = response.get(name)
        proposal = receipt
        for attempt in range(3):
            try:
                check_cell(expression, i, kind)
            except ValueError as exc:
                proposal.setdefault("diagnostics", {})[name] = str(exc)
                if attempt == 2:
                    return None, attempts
                fix, expression = repair_cell(url, model, i, rule, expression, str(exc))
                attempts.append(fix)
                proposal = fix
            else:
                source.append(expression)
                break
    attempts[-1]["validation_cases"] = validate(repl, admit(repl, source))
    return source, attempts


def run(module, source, model):
    repl = Repl(module)
    dialogue = []
    start = perf_counter()
    codes = admit(repl, source)
    # Typechecking is separate from semantic validation against the known task.
    validated = validate(repl, codes)
    validation_seconds = perf_counter() - start

    bad = "(add start asof)"
    code = instructions(bad)
    original = repl.state()
    error = repl.evaluate(code, DAY, (738041, 4_000_000, 738050, 2, 1))
    assert error == {"error": "type mismatch", "instruction": 2} and repl.state() == original
    if model:
        url = "http://127.0.0.1:1234/v1/chat/completions"
        repair, expression = repair_cell(url, model, len(CELL_NAMES) - 1, CELL_RULES[-1], bad, str(error))
        patched = instructions(expression)
        outcomes = [repl.evaluate(patched, DAY, (738041, 4_000_000, 738050, scope, 1)) for scope in (1, 2)]
        dialogue.append({"rejected_source": bad, "guest_diagnostic": error, "response": repair,
                         "outcomes": outcomes,
                         "exact": outcomes == [{"value": 738041}, {"value": 1738041}]})
    assert repl.state() == original

    torch.set_num_threads(1)
    hypernetwork, training = train_hypernetwork()
    rng = Random(1231512)
    episodes = []
    for i in range(30):
        expected = BOOSTS[i % 3]
        examples = support(rng, i % 3, held=True)
        weight = hypernetwork.adapt(examples)
        before = repl.state()
        controls = (repl.install(DAY, weight, before["revision"]),
                    repl.install(DAYS, 13, before["revision"]),
                    repl.install(DAYS, weight, before["revision"] - 1))
        assert all("error" in control for control in controls) and repl.state() == before
        after = repl.install(DAYS, weight, before["revision"])
        assert after["revision"] == before["revision"] + 1
        rows = [(738030, 4_000_000, 738060, 2, 1), (738053, 4_000_000, 738060, 1, 1),
                (738030, 738059, 738060, 2, 1)]
        actual = [rank(repl, codes, row) for row in rows]
        wanted = [rank_reference(*row, expected) for row in rows]
        episodes.append({"support": examples, "expected": expected, "installed": after,
                         "rejected": controls, "ranks": actual, "expected_ranks": wanted})
    return {"source": source, "validation_cases": validated,
            "validation_seconds": validation_seconds, "guest_type_error": error, "dialogue": dialogue,
            "training": training, "episodes": episodes}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--model")
    args = cli.parse_args()
    with TemporaryDirectory(prefix="visuaml-typed-repl-") as tmp:
        module, source_hash = build(Path(tmp) / "typed_policy_repl.wasm")
        source = FALLBACK
        origin = None
        if args.model:
            source, origin = author(module, args.model)
        if source is None:
            args.output.write_text(json.dumps({"model": args.model, "authoring": origin}, indent=2) + "\n", encoding="utf8")
            raise SystemExit("No model-written program passed the REPL checks.")
        result = run(module, source, args.model)
        result.update(guest_sha256=sha256(module).hexdigest(), guest_source_sha256=source_hash,
                      model=args.model, authoring=origin)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
