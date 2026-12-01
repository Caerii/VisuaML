"""Freeze and audit the expanded 32-bit autoregressive word decoder."""
from random import Random

import torch

from word_decoder import CODE, COMMIT, EXEC, FRAME, HALT, LESS_SIGNED, MULTIPLY, NONE, PAD, SUB, WordDecoder

MASK = (1 << 32) - 1
STOP, LOAD, STORE, ADD, BRANCH = range(256, 261)
ARITHMETIC = {ADD, SUB, LESS_SIGNED, MULTIPLY}
PROGRAM = [
    (LOAD, 0), (MULTIPLY, 11), (STORE, 1), (LESS_SIGNED, -70),
    (BRANCH, 7), (ADD, 999), (STOP, 0),
    (SUB, 2), (STORE, 2), (LOAD, 1), (ADD, 81), (STOP, 0),
]


def encoded(value):
    return list((value & MASK).to_bytes(4, "little"))


def signed(word):
    return (word ^ 0x80000000) - 0x80000000


def prefix(input_word):
    image = []
    for pc, (op, argument) in enumerate(PROGRAM):
        address = 0 if op in ARITHMETIC else argument
        immediate = argument if op in ARITHMETIC else 0
        image.extend([PAD, pc, op, PAD, PAD, PAD, address, *encoded(immediate), CODE])
    image.extend([PAD, 0, 0, 0, 0, 0, 0, *encoded(input_word), COMMIT])
    image.extend([PAD, 0, 0, 0, 0, 0, NONE, 0, 0, 0, 0, COMMIT])
    return torch.tensor(image)


def expected_trace(input_word):
    memory = [input_word, 0, 0]
    pc = value = 0
    result = []
    for _ in range(len(PROGRAM)):
        op, arg = PROGRAM[pc]
        after, address, stored = pc + 1, NONE, 0
        if op == LOAD:
            value = memory[arg]
        elif op == STORE:
            address, stored = arg, value
            memory[arg] = stored
        elif op == MULTIPLY:
            value = (value * arg) & MASK
        elif op == SUB:
            value = (value - arg) & MASK
        elif op == LESS_SIGNED:
            value = int(signed(value) < arg)
        elif op == ADD:
            value = (value + arg) & MASK
        elif op == BRANCH and value != 0:
            after = arg
        elif op == STOP:
            after = pc
        result.extend([EXEC, after, *encoded(value), address, *encoded(stored), HALT if op == STOP else COMMIT])
        pc = after
        if op == STOP:
            return result
    raise AssertionError("Scalar oracle failed to halt.")


def generate(model, image, budget, cached):
    keys = []
    logits, keys = model(image, keys)
    trace = []
    for _ in range(budget):
        token = int(logits[-1].argmax())
        trace.append(token)
        if token == HALT:
            return trace
        step = torch.tensor([token])
        if cached:
            logits, keys = model(step, keys)
        else:
            image = torch.cat((image, step))
            logits, _ = model(image, [])
    raise AssertionError("Decoder failed to halt.")


def check_lanes(alu):
    rng = Random(7704)
    edges = [0, 1, 0x7fffffff, 0x80000000, 0xfffffffe, MASK]
    pairs = [(a, b) for a in edges for b in edges]
    pairs += [(rng.getrandbits(32), rng.getrandbits(32)) for _ in range(256)]
    words = torch.tensor(pairs)
    weights = 2**torch.arange(32)
    bits = ((words[:, :, None] // weights) % 2).double()
    a, b = bits[:, 0], bits[:, 1]
    diff, less = alu.subtract_and_compare(a, b)
    product = alu.multiply(a, b)
    assert torch.equal((diff.long()*weights).sum(1), (words[:, 0]-words[:, 1]) & MASK)
    assert less[:, 0].tolist() == [int(signed(a) < signed(b)) for a, b in pairs]
    assert (product.long()*weights).sum(1).tolist() == [(a*b) & MASK for a, b in pairs]
    return len(pairs)


if __name__ == "__main__":
    torch.set_num_threads(1)
    decoder = WordDecoder(sparse=True, extended=True).eval()
    frozen = torch.jit.freeze(torch.jit.script(decoder))
    assert "prim::PythonOp" not in str(frozen.inlined_graph)
    with torch.inference_mode():
        cases = check_lanes(decoder.alu)
        for argument in (0xfffffff9, 6, 0x40000000):
            image = prefix(argument)
            reference = expected_trace(argument)
            for cached in (True, False):
                tokens = generate(frozen, image, len(reference), cached)
                assert tokens == reference, (argument, cached, tokens, reference)
            print(f"{argument:#010x}: {len(reference)//FRAME} instructions, {len(reference)} exact tokens")
        print(f"{cases} signed comparison, subtraction and multiplication pairs matched")
