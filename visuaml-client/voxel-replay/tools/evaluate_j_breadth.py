"""External breadth diagnostics on CLRS BFS and original ListOps inputs."""

from argparse import ArgumentParser
import ast
from pathlib import Path
from statistics import median
import subprocess
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from evaluate_j_search import digest, write

REVISIONS = (
    "876167ac9db53b8c353965d75015269b2d837e3e",
    "0e24a35c7be00e9f67814b0c846c3095cfe7632b",
)
OPS = {
    "[MIN": min,
    "[MAX": max,
    "[MED": lambda xs: int(median(xs)),
    "[FIRST": lambda xs: xs[0],
    "[LAST": lambda xs: xs[-1],
    "[SM": lambda xs: sum(xs) % 10,
}
TOKENS = {name: i + 1 for i, name in enumerate((*map(str, range(10)), *OPS, "]"))}


def extract(path, name, namespace, owner=None):
    tree = ast.parse(path.read_bytes())
    body = (
        tree.body
        if owner is None
        else next(
            node.body
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == owner
        )
    )
    node = next(
        node for node in body if isinstance(node, ast.FunctionDef) and node.name == name
    )
    header = ast.parse("from __future__ import annotations")
    exec(
        compile(
            ast.Module(body=[*header.body, node], type_ignores=[]), str(path), "exec"
        ),
        namespace,
    )
    return namespace[name]


def listops(path):
    rows, targets = [], []
    for line in path.read_text(encoding="utf8").splitlines():
        label, expression = line.split("\t")
        tokens = [s for s in expression.split() if s not in ("(", ")")]
        stack = []
        for token in tokens:
            if token == "]":
                values = []
                while isinstance(stack[-1], int):
                    values.append(stack.pop())
                stack.append(OPS[stack.pop()](values[::-1]))
            else:
                stack.append(int(token) if token.isdigit() else token)
        if stack != [int(label)]:
            raise ValueError("independent ListOps interpretation differs from label")
        rows.append(torch.tensor([TOKENS[t] for t in tokens]))
        targets.append(int(label))
    return nn.utils.rnn.pad_sequence(rows, batch_first=True), torch.tensor(targets)


def load_bfs(root):
    base = root / "clrs/_src"

    class FakeSampler:
        pass

    FakeSampler._random_er_graph = extract(
        base / "samplers.py", "_random_er_graph", {"np": np}, "Sampler"
    )
    sample = extract(base / "samplers.py", "_sample_data", {"np": np}, "BfsSampler")

    def noop(*args, **kwargs):
        return None

    hooks = SimpleNamespace(
        initialize=noop, push=noop, mask_one=noop, graph=noop, finalize=noop
    )
    bfs = extract(
        base / "algorithms/graphs.py",
        "bfs",
        {
            "np": np,
            "chex": SimpleNamespace(assert_rank=noop),
            "probing": hooks,
            "specs": SimpleNamespace(
                SPECS={"bfs": None}, Stage=SimpleNamespace(INPUT=0, HINT=1, OUTPUT=2)
            ),
        },
    )

    def generate(seed, count, nodes):
        sampler = FakeSampler()
        sampler._rng = np.random.RandomState(seed)
        adj, roots, y = [], [], []
        for _ in range(count):
            a, source = sample(sampler, nodes)
            parents, _ = bfs(a, source)
            adj.append(a)
            roots.append(source)
            y.append(parents)
        return (torch.tensor(np.array(adj)).float(), torch.tensor(roots)), torch.tensor(
            np.array(y)
        )

    return generate


class Pointer(nn.Module):
    def __init__(self, local):
        super().__init__()
        self.local = local
        self.first = nn.Linear(4, 24)
        self.final = nn.Linear(24, 1)

    def forward(self, inputs):
        a, roots = inputs
        n = a.size(1)
        ids = torch.arange(n)
        src = F.one_hot(roots, n).to(a.dtype)
        reachable = a[torch.arange(len(a)), roots]
        candidate = torch.stack(
            (
                a,
                reachable[:, None, :].expand_as(a),
                src[:, None, :].expand_as(a),
                ids[None, None, :].expand_as(a) / n,
            ),
            -1,
        )
        logits = self.final(self.first(candidate).tanh()).squeeze(-1)
        if self.local:
            logits = logits.masked_fill(
                (a == 0) & ~torch.eye(n, dtype=torch.bool), -100
            )
        return logits


class ListReader(nn.Module):
    def __init__(self, routed):
        super().__init__()
        self.routed = routed
        self.embedding = nn.Embedding(len(TOKENS) + 1, 24, padding_idx=0)
        self.sequence = nn.GRU(24, 24, batch_first=True)
        self.gate = nn.Linear(24, 1)
        self.output = nn.Linear(24, 10)

    def forward(self, inputs):
        seq = inputs[0]
        seq = seq[:, : int((seq != 0).sum(1).max())]
        mask = seq != 0
        states = self.sequence(self.embedding(seq))[0]
        if self.routed:
            weights = self.gate(states).squeeze(-1).masked_fill(~mask, -100).softmax(1)
        else:
            weights = mask.float() / mask.sum(1, keepdim=True)
        return self.output((states * weights[:, :, None]).sum(1))


def train_model(name, model, bundle, seed, steps=100):
    train, labels = bundle
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    generator = np.random.default_rng(seed)
    start = perf_counter()
    for index in generator.integers(len(labels), size=(steps, 32)):
        y = labels[index]
        logits = model(tuple(x[index] for x in train))
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return {
        "task": name,
        "training_seconds": perf_counter() - start,
        "parameters": sum(p.numel() for p in model.parameters()),
        "updates": steps,
    }


@torch.no_grad()
def score_model(model, bundle):
    test, expected = bundle
    matches = []
    for idx in torch.arange(len(expected)).split(32):
        logits = model(tuple(x[idx] for x in test))
        matches.append(logits.argmax(-1) == expected[idx])
    correct = torch.cat(matches)
    return {
        "accuracy": float(correct.float().mean()),
        "fully_correct": float(
            correct.reshape(len(expected), -1).all(-1).float().mean()
        ),
        "test_count": len(expected),
    }


def main():
    p = ArgumentParser(description=__doc__)
    for name in ("clrs", "spinn", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    for path, expected in zip((a.clrs, a.spinn), REVISIONS, strict=True):
        head = subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
        ).strip()
        if head != expected:
            raise ValueError("unexpected external input revision")
    gen = load_bfs(a.clrs)
    ops = a.spinn / "python/spinn/data/listops"
    x, y = listops(ops / "train.tsv")
    cases = []
    for seed in (29101, 29123, 29131):
        for name, model_class, data in (
            ("clrs_bfs", Pointer, gen(seed, 768, 16)),
            ("listops", ListReader, ((x,), y)),
        ):
            for routed in (False, True):
                torch.manual_seed(seed)
                model = model_class(routed)
                info = train_model(name, model, data, seed)
                cases.append((seed, routed, model, info))
    # The original held-out ListOps data and fresh size-64 BFS are scored after all fits.
    x, y = listops(ops / "test.tsv")
    results = []
    for seed, routed, model, info in cases:
        held = gen(seed + 200000, 128, 64) if info["task"] == "clrs_bfs" else ((x,), y)
        results.append(
            {**info, "seed": seed, "routed": routed, **score_model(model, held)}
        )
    write(
        a.output,
        {
            "upstream_revisions": REVISIONS,
            "listops_digests": [
                digest(ops / file) for file in ("train.tsv", "test.tsv")
            ],
            "results": results,
        },
    )


if __name__ == "__main__":
    main()
