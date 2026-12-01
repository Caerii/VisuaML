"""Discover an exact state recurrence, then certify and transfer it."""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import torch
from torch import nn

from replay_extended_word_decoder import LOAD, STOP, STORE, encoded, generate, signed
from word_decoder import ADD_MEMORY, CODE, COMMIT, EXEC, FRAME, HALT, MULTIPLY, NONE, PAD, WordDecoder

MODULUS = 65521
OUT = Path(__file__).resolve().parents[1] / "evidence" / "discovered-dynamics"
HORIZONS = (0, 1, 2, 3, 17, 1_000_003, 10**12 + 39, 2**61 + 19)


def rook(side):
    rows, columns = np.divmod(np.arange(side*side), side)
    adjacency = (rows[:, None] == rows) | (columns[:, None] == columns)
    np.fill_diagonal(adjacency, False)
    return adjacency.astype(np.int64)


def shrikhande():
    cells = [(x, y) for x in range(4) for y in range(4)]
    steps = {(1, 0), (3, 0), (0, 1), (0, 3), (1, 1), (3, 3)}
    return np.array([
        [((x-u) % 4, (y-v) % 4) in steps for u, v in cells] for x, y in cells
    ], dtype=np.int64)


def mixed_modes(size, seed):
    # A rank-one change of basis S = I + uv^T, with inverse I - uv^T.
    # These fixture eigenvalues are never supplied to the discovery function.
    rng = np.random.default_rng(seed)
    u = rng.integers(1, MODULUS, size=size)
    v = rng.integers(1, MODULUS, size=size)
    v[-1] = -int(u[:-1] @ v[:-1]) * pow(int(u[-1]), -1, MODULUS) % MODULUS
    assert int(u @ v) % MODULUS == 0
    change = np.outer(u, v) % MODULUS
    diag = np.resize(np.array([6, 2, -2], dtype=np.int64), size)
    identity = np.eye(size, dtype=np.int64)
    return (((identity + change) * diag) @ (identity - change)) % MODULUS


def solve_unique(basis, target):
    """Solve an overdetermined field system, requiring a unique solution."""
    width = len(basis)
    rows = np.column_stack((*basis, target)) % MODULUS
    for column in range(width):
        pivots = np.flatnonzero(rows[column:, column])
        if not len(pivots):
            return None
        pivot = column + int(pivots[0])
        rows[[column, pivot]] = rows[[pivot, column]]
        rows[column] = rows[column] * pow(int(rows[column, column]), -1, MODULUS) % MODULUS
        weights = rows[:, column].copy()
        weights[column] = 0
        rows = (rows - weights[:, None] * rows[column]) % MODULUS
    if np.count_nonzero(rows[width:, -1]):
        return None
    return tuple(int(value) for value in rows[:width, -1])


def discover(advance, initial, max_order=4):
    """Probe an opaque transition oracle. Operator entries are unavailable."""
    observed = [initial]
    tried = []

    def next_state():
        observed.append(advance(observed[-1]))

    for order in range(1, max_order+1):
        while len(observed) <= order:
            next_state()
        rule = solve_unique(observed[:order], observed[order])
        event = {"order": order, "unique_fit": rule is not None}
        tried.append(event)
        if rule is None:
            continue
        while len(observed) <= order+3:
            next_state()
        event["predicted_tail"] = all(
            np.array_equal(
                np.asarray(rule, dtype=np.int64) @ np.stack(observed[end-order:end]) % MODULUS,
                observed[end],
            )
            for end in range(order+1, order+4)
        )
        if event["predicted_tail"]:
            return rule, {"oracle_steps": len(observed)-1, "tried": tried}
    return None, {"oracle_steps": len(observed)-1, "tried": tried}


def certify(matrix, rule):
    """A zero polynomial on every basis vector implies a law on every state."""
    identity = np.eye(len(matrix), dtype=np.int64)
    residual = (matrix - rule[-1]*identity) % MODULUS
    for coefficient in reversed(rule[:-1]):
        residual = (matrix @ residual - coefficient*identity) % MODULUS
    errors = np.argwhere(residual)
    if len(errors):
        row, column = map(int, errors[0])
        return {"accepted": False, "basis_input": column, "different_coordinate": row,
                "residue": int(residual[row, column])}
    return {"accepted": True, "basis_vectors": len(matrix), "matrix_products": len(rule)-1}


class Jump(nn.Module):
    """Frozen exact tensor schedule with synthesized polynomial coefficients."""
    def __init__(self, rule):
        super().__init__()
        order = len(rule)
        self.modulus = MODULUS
        powers = np.zeros((max(2, 2*order-1), order), dtype=np.int64)
        powers[0, 0] = 1
        for exponent in range(1, len(powers)):
            prev = powers[exponent-1]
            powers[exponent, 1:] = prev[:-1]
            powers[exponent] = (powers[exponent] + prev[-1]*np.asarray(rule)) % MODULUS
        indexes = np.add.outer(np.arange(order), np.arange(order))
        reduction = powers[indexes].reshape(order*order, order)
        jump_bits = [powers[1]]
        for _ in range(62):
            current = jump_bits[-1]
            jump_bits.append((np.outer(current, current).ravel() @ reduction) % MODULUS)
        self.register_buffer("reduction", torch.from_numpy(reduction))
        self.register_buffer("identity", torch.from_numpy(powers[0].copy()))
        self.register_buffer("jump_bits", torch.from_numpy(np.stack(jump_bits)))

    def product(self, left: torch.Tensor, right: torch.Tensor):
        pairs = (left[:, None] * right).reshape(-1)
        return torch.remainder(pairs @ self.reduction, self.modulus)

    def forward(self, basis: torch.Tensor, horizon: int):
        torch._assert(horizon >= 0, "Expected a nonnegative horizon")
        torch._assert(basis.dtype == torch.int64 and basis.dim() == 2 and basis.shape[0] == self.identity.numel(),
                      "Expected an integer state basis with one row per mode")
        result = self.identity
        remaining = horizon
        bit = 0
        while remaining > 0:
            if remaining % 2:
                result = self.product(result, self.jump_bits[bit])
            remaining = remaining // 2
            bit += 1
        return torch.remainder(result @ basis, self.modulus)


def freeze(rule):
    plan = Jump(rule).eval()
    module = torch.jit.freeze(torch.jit.script(plan))
    assert "prim::PythonOp" not in str(module.inlined_graph)
    buffer = BytesIO()
    torch.jit.save(module, buffer)
    payload = buffer.getvalue()
    return torch.jit.load(BytesIO(payload)), payload, (plan.identity.numpy(), plan.reduction.numpy(), plan.jump_bits.numpy())


def state_basis(matrix, state, order):
    states = [state]
    for _ in range(order-1):
        states.append(matrix @ states[-1] % MODULUS)
    return np.stack(states)


def dense_index(matrix, max_horizon):
    powers = [matrix]
    for _ in range(1, max_horizon.bit_length()):
        powers.append(powers[-1] @ powers[-1] % MODULUS)
    return powers


def dense_jump(powers, start, horizon):
    state = start
    for bit in range(horizon.bit_length()):
        if (horizon >> bit) & 1:
            state = powers[bit] @ state % MODULUS
    return state


def tensor_jump(module, matrix, start, horizon, order):
    basis = torch.from_numpy(state_basis(matrix, start, order))
    return module(basis, horizon).numpy()


def word_program(rule):
    """Compile the discovered rule into the real autoregressive decoder ABI."""
    centered = tuple(c if c <= MODULUS//2 else c-MODULUS for c in rule)
    assert len(rule)*4+1 <= 16 and sum(abs(c) for c in centered)*(MODULUS-1) < 2**31
    accumulator = len(rule)
    program = []
    for index, coefficient in enumerate(centered):
        program.extend([(LOAD, index), (MULTIPLY, coefficient), (ADD_MEMORY, accumulator), (STORE, accumulator)])
    program.append((STOP, 0))
    image = []
    for pc, (op, parameter) in enumerate(program):
        immediate = parameter if op == MULTIPLY else 0
        address = 0 if op == MULTIPLY else parameter
        image.extend([PAD, pc, op, PAD, PAD, PAD, address, *encoded(immediate), CODE])
    return program, image


def replay_word_rule(decoder, program, image, values):
    memory = [*map(int, values), 0]
    source = image.copy()
    for address, word in enumerate(memory):
        source.extend([PAD, 0, 0, 0, 0, 0, address, *encoded(word), COMMIT])
    source.extend([PAD, 0, 0, 0, 0, 0, NONE, 0, 0, 0, 0, COMMIT])
    register = 0
    expected = []
    for pc, (op, argument) in enumerate(program):
        address, store = NONE, 0
        if op == LOAD:
            register = memory[argument]
        elif op == MULTIPLY:
            register = (register * argument) & 0xffffffff
        elif op == ADD_MEMORY:
            register = (register + memory[argument]) & 0xffffffff
        elif op == STORE:
            address, store = argument, register
            memory[argument] = store
        next_pc = pc if op == STOP else pc + 1
        expected.extend([EXEC, next_pc, *encoded(register), address, *encoded(store), HALT if op == STOP else COMMIT])
    prefix = torch.tensor(source)
    assert prefix.numel() + len(expected) <= 512
    for cached in (True, False):
        assert generate(decoder, prefix, len(program)*FRAME, cached) == expected
    return signed(register) % MODULUS, expected


def confirmed_fixture(name, matrix, rule, module, decoder, program, image, seed):
    proof = certify(matrix, rule)
    assert proof["accepted"]
    rng = np.random.default_rng(seed)
    powers = dense_index(matrix, max(HORIZONS))
    states = [rng.integers(0, MODULUS, size=len(matrix)) for _ in range(3)]
    checks = []
    for state in states:
        for horizon in HORIZONS:
            actual = tensor_jump(module, matrix, state, horizon, len(rule))
            expected = dense_jump(powers, state, horizon)
            assert np.array_equal(actual, expected), (name, horizon)
        stepwise = state
        for _ in range(17):
            stepwise = (matrix @ stepwise) % MODULUS
        assert np.array_equal(stepwise, tensor_jump(module, matrix, state, 17, len(rule)))
        checks.append(sha256(stepwise.astype("<i8").tobytes()).hexdigest())
    basis = state_basis(matrix, states[0], len(rule))
    coordinate = int(rng.integers(len(matrix)))
    word, trace = replay_word_rule(decoder, program, image, basis[:, coordinate])
    actual_next = dense_jump(powers, states[0], len(rule))
    assert word == int(actual_next[coordinate])
    return {"states": len(matrix), "certificate": proof, "matched_full_vectors": len(states)*len(HORIZONS),
            "stepwise_output_sha256": checks, "word_readout": {"coordinate": coordinate, "value": word,
            "tokens": len(trace), "cached_and_full_attention_matched": True}}


def timed(fn):
    start = perf_counter_ns()
    result = fn()
    return result, perf_counter_ns()-start


def benchmark(matrix, rule, module, coefficients, repeat):
    size = len(matrix)
    rng = np.random.default_rng(1206)
    queries = [(rng.integers(0, MODULUS, size=size), int(h)) for h in
               rng.integers(1 << 52, 1 << 61, size=24)]
    max_horizon = max(h for _, h in queries)
    (dense, dense_setup) = timed(lambda: dense_index(matrix, max_horizon))
    (certificate, verify_time) = timed(lambda: certify(matrix, rule))
    assert certificate["accepted"]

    def normal():
        return [dense_jump(dense, state, horizon) for state, horizon in queries]

    def compact():
        return [tensor_jump(module, matrix, state, horizon, len(rule)) for state, horizon in queries]

    def compact_numpy():
        identity, reduction, powers = coefficients
        result = []
        for state, horizon in queries:
            weight = identity
            for bit in range(horizon.bit_length()):
                if (horizon >> bit) & 1:
                    weight = (np.outer(weight, powers[bit]).ravel() @ reduction) % MODULUS
            result.append(weight @ state_basis(matrix, state, len(rule)) % MODULUS)
        return result

    for a, b, c in zip(normal(), compact(), compact_numpy(), strict=True):
        assert np.array_equal(a, b) and np.array_equal(a, c)
    samples = []
    arms = [("dense", normal), ("compact", compact), ("compact_numpy", compact_numpy)]
    for trial in range(repeat):
        times = {}
        offset = trial % len(arms)
        for name, fn in arms[offset:] + arms[:offset]:
            _, times[name] = timed(fn)
        samples.append(times)
    order = len(rule)
    return {"states": size, "queries": len(queries), "max_horizon": max_horizon,
            "dense_setup_ns": dense_setup, "certification_ns": verify_time,
            "dense_index_bytes": sum(block.nbytes for block in dense),
            "compact_index_bytes": sum(row.nbytes for row in coefficients),
            "state_multiply_counts": {"dense": sum(h.bit_count() for _, h in queries),
                                      "compact": len(queries)*(order-1)},
            "compact_coefficient_products": sum(h.bit_count() for _, h in queries),
            "samples_ns": samples,
            "median_paired_warm_speedup": {name: median(row["dense"]/row[name] for row in samples)
                                           for name in ("compact", "compact_numpy")}}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Save the receipt and frozen tensor macro")
    parser.add_argument("--rounds", type=int, default=7)
    args = parser.parse_args()
    if args.rounds <= 0:
        parser.error("rounds must be positive")
    torch.set_num_threads(1)
    rng = np.random.default_rng(1319)
    training = rook(4)

    specialized = lambda initial: discover(lambda v: training @ v % MODULUS, initial)
    misleading, misleading_search = specialized(np.ones(len(training), dtype=np.int64))
    assert misleading and len(misleading) == 1
    misleading_proof = certify(training, misleading)
    assert not misleading_proof["accepted"]
    witness = np.eye(len(training), dtype=np.int64)[misleading_proof["basis_input"]]
    rule, search = specialized(witness)
    assert rule and len(rule) == 3 and certify(training, rule)["accepted"]
    (module, weights, coefficients), compile_ns = timed(lambda: freeze(rule))
    program, image = word_program(rule)
    decoder = torch.jit.freeze(torch.jit.script(WordDecoder(sparse=True, extended=True).eval()))
    assert "prim::PythonOp" not in str(decoder.inlined_graph)

    # From here on the rule and both neural execution images are frozen.
    other = shrikhande()
    def cliques(matrix):
        return sum(all(matrix[i, j] for i, j in combinations(group, 2))
                   for group in combinations(range(len(matrix)), 4))
    clique_counts = [cliques(training), cliques(other)]
    assert clique_counts[0] != clique_counts[1]
    edited = other.copy()
    first, second = map(int, np.argwhere(np.triu(other, k=1))[0])
    edited[first, second] = edited[second, first] = 0
    damaged = certify(edited, rule)
    assert not damaged["accepted"]
    revised, revision = discover(lambda v: edited @ v % MODULUS, rng.integers(0, MODULUS, size=len(edited)), max_order=8)
    assert revised and revised != rule and certify(edited, revised)["accepted"]
    revised_module, _, _ = freeze(revised)
    edited_state = rng.integers(0, MODULUS, size=len(edited))
    revised_horizon = 10**12 + 39
    revised_expected = dense_jump(dense_index(edited, revised_horizon), edited_state, revised_horizon)
    assert np.array_equal(tensor_jump(revised_module, edited, edited_state, revised_horizon, len(revised)), revised_expected)

    changed = rook(5)
    changed_proof = certify(changed, rule)
    assert not changed_proof["accepted"]
    altered, altered_search = discover(lambda v: changed @ v % MODULUS, rng.integers(0, MODULUS, size=len(changed)))
    assert altered and altered != rule and certify(changed, altered)["accepted"]

    # A 17-cycle with a basis input needs a larger recurrence than this grammar budget.
    eye = np.eye(17, dtype=np.int64)
    cycle = np.roll(eye, 1, axis=0) + np.roll(eye, -1, axis=0)
    unsupported, exhausted = discover(lambda v: cycle @ v % MODULUS, eye[0])
    assert unsupported is None

    with torch.inference_mode():
        fixtures = {"shrikhande": other, "mixed_64": mixed_modes(64, 1007), "mixed_256": mixed_modes(256, 3221)}
        transfer = {
            name: confirmed_fixture(name, matrix, rule, module, decoder, program, image, 4100+i)
            for i, (name, matrix) in enumerate(fixtures.items())
        }
        costs = benchmark(fixtures["mixed_256"], rule, module, coefficients, args.rounds)
    receipt = {
        "modulus": MODULUS, "training_states": len(training), "rule": rule,
        "rule_format": "ascending coefficients; A^r = sum(c[i] * A^i)",
        "macro_sha256": sha256(weights).hexdigest(), "macro_compile_and_reload_ns": compile_ns,
        "word_gate_instructions": len(program),
        "versions": {"torch": str(torch.__version__), "numpy": str(np.__version__)},
        "discovery": {**search, "started_from_basis_counterexample": misleading_proof["basis_input"]},
        "wiring_four_cliques": {"training": clique_counts[0], "shrikhande": clique_counts[1]},
        "transfer": transfer,
        "controls": {"single_mode_fit": {"rule": misleading, "search": misleading_search, "certificate": misleading_proof},
                     "removed_edge": {"edge": [first, second], "certificate": damaged, "rediscovered_rule": revised,
                                      "rediscovery": revision, "matched_horizon": revised_horizon},
                     "changed_size": {"certificate": changed_proof, "rediscovered_rule": altered,
                                      "rediscovery": altered_search},
                     "larger_order": exhausted},
        "benchmark": costs, "horizons": HORIZONS,
    }
    if args.write:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "recurrence.pt").write_bytes(weights)
        (OUT / "results.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
