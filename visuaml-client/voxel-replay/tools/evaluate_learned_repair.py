"""Measure durable caching on the actual learned scope and reference computation."""

from argparse import ArgumentParser
from contextlib import closing
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from evaluate_adaptive_repair import Network, open_db, write
from evaluate_scope_development import Control, DEPTH, examples


def scope_input(x, value):
    ids = x[:, :DEPTH].clone()
    ids[:, -1] = 2 if value % 2 else 4
    return ids


def reference_input(x, value):
    ids = x[:, DEPTH:].clone()
    ids[:, -1] = ids[:, value % 8]
    return ids


def project(model, layer, ids):
    return layer(model.embedding(ids).flatten(1)).tanh()


def readout(model, left, right):
    return model.output(model.merge(torch.cat((left, right), 1)).tanh())


class LearnedNetwork(Network):
    def __init__(self, model, rows, digest, mode):
        self.digest = digest
        self.model = model
        self.rows = rows
        self.ops = []
        graph = []
        for x in rows.split(1):
            offset = len(graph)
            graph.extend(([], [], [offset], [offset + 1], [offset + 2, offset + 3]))
            self.ops.extend(
                (
                    partial(scope_input, x),
                    partial(reference_input, x),
                    partial(project, model, model.scope),
                    partial(project, model, model.reference),
                    partial(readout, model),
                )
            )
        # Pad with identity leaves so Merkle paths use a complete binary tree.
        while len(graph) & (len(graph) - 1):
            graph.append([])
            self.ops.append(torch.tensor)
        weights = (
            np.frombuffer(bytes.fromhex(digest), dtype=np.uint8)
            .repeat(len(graph))
            .reshape(32, -1)
            .T
        )
        super().__init__(graph, [0] * len(graph), weights, mode)
        self.topology = sha256(self.topology.encode() + rows.numpy().tobytes()).hexdigest()

    def compute(self, indices):
        start = perf_counter_ns()
        for i in indices:
            args = [torch.from_numpy(self.values[p]) for p in self.graph[i]] or [
                self.bias[i]
            ]
            self.values[i] = self.ops[i](*args).numpy()
            self.evaluations += 1
        self.recompute_ns += perf_counter_ns() - start

    def check_declared_change(self, ix):
        offset = (ix // 5) * 5
        row = self.rows[ix // 5 : ix // 5 + 1]
        a = scope_input(row, self.bias[offset])
        b = reference_input(row, self.bias[offset + 1])
        original = self.model(torch.cat((a, b), 1))[0].numpy()
        np.testing.assert_allclose(original, self.values[offset + 4], rtol=0, atol=1e-7)


@torch.no_grad()
def run(checkpoint, directory):
    torch.set_num_threads(1)
    directory.mkdir(parents=True, exist_ok=True)
    digest = sha256(checkpoint.read_bytes()).hexdigest()
    model = Control("scope_supervised").eval()
    with np.load(checkpoint, allow_pickle=False) as data:
        model.load_state_dict({key: torch.from_numpy(data[key]) for key in data.files})
    records = {}
    for cohort in (8191, 10267):
        rng = np.random.default_rng(cohort)
        inputs = examples(rng, 48, "composition")[0]
        edits = [
            (int(i) * 5 + int(j), int(v))
            for i, j, v in zip(
                rng.integers(48, size=42),
                rng.integers(2, size=42),
                rng.integers(1, 99, size=42),
                strict=True,
            )
        ]
        reference = []
        for mode in ("rebuild", "scan", "multi"):
            file = directory / f"{cohort}-{mode}.sqlite"
            start = perf_counter_ns()
            net = LearnedNetwork(model, inputs, digest, mode)
            with closing(open_db(file)) as db:
                write(
                    db,
                    net,
                    range(len(net.graph)),
                    range(1, len(net.tree)) if net.tree else (),
                )
                setup = perf_counter_ns() - start
                timings = []
                for i, (idx, value) in enumerate(edits):
                    start = perf_counter_ns()
                    dirty, paths = net.transition(idx, value)
                    write(db, net, dirty, paths)
                    timings.append(perf_counter_ns() - start)
                    net.check_declared_change(idx)
                    current = [v.copy() for v in net.values[4 : 48 * 5 : 5]]
                    if mode == "rebuild":
                        reference.append(current)
                    else:
                        np.testing.assert_array_equal(current, reference[i])
                start = perf_counter_ns()
            records[f"{cohort}/{mode}"] = {
                "setup_ns": setup,
                "update_ns": sum(timings),
                "close_ns": perf_counter_ns() - start,
                "node_evaluations": net.evaluations,
                "hashes": net.hashes,
            }
    return {
        "checkpoint_sha256": digest,
        "trials_per_mode": 84,
        "scope_inference": records,
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("checkpoint", "directory", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(run(args.checkpoint, args.directory), indent=2) + "\n",
        encoding="utf8",
    )
