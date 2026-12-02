"""Measure durable repair when a trained model shares an encoded table."""

from argparse import ArgumentParser
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
import json
import subprocess
import sys

import numpy as np
import torch
from torch.nn import functional as F

from evaluate_adaptive_repair import Network, open_db, write
from evaluate_learned_repair import project, readout
from evaluate_scope_development import ADDRESSES, Control, DEPTH, examples


class SharedTable(Network):
    def __init__(self, model, inputs, identity, mode, initial=None):
        self.model, self.inputs = model, inputs
        graph = [[], [0]]
        self.ops = [self.table_tokens, self.encode_table]
        values = [0, 0]
        for row in inputs:
            base = len(graph)
            graph.extend(([], [], [1, base + 1], [base, base + 2]))
            self.ops.extend(
                (
                    lambda _, row=row: project(model, model.scope, row[None, :DEPTH]),
                    lambda query: model.embedding(torch.tensor([[query]])),
                    self.reference,
                    lambda a, b: readout(model, a, b),
                )
            )
            values.extend((0, int(row[-1]), 0, 0))
        self.outputs = list(range(5, len(graph), 4))
        while len(graph) & (len(graph) - 1):
            graph.append([])
            self.ops.append(torch.tensor)
            values.append(0)
        weights = np.tile(
            np.frombuffer(bytes.fromhex(identity), dtype=np.uint8), (len(graph), 1)
        )
        super().__init__(graph, initial or values, weights, mode)
        self.topology = sha256(
            self.topology.encode() + inputs.numpy().tobytes()
        ).hexdigest()

    def table_tokens(self, shift):
        ids = self.inputs[:1, DEPTH:-1].clone()
        if shift:
            ids[0, 0] = ids[0, shift]
        return ids

    def encode_table(self, ids):
        return self.model.embedding(ids)

    def reference(self, table, query):
        return F.linear(
            torch.cat((table, query), dim=1).flatten(1),
            self.model.reference.weight,
            self.model.reference.bias,
        ).tanh()

    def compute(self, indices):
        start = perf_counter_ns()
        for i in indices:
            args = [torch.from_numpy(self.values[p]) for p in self.graph[i]]
            self.values[i] = self.ops[i](*(args or [self.bias[i]])).numpy()
            self.evaluations += 1
        self.recompute_ns += perf_counter_ns() - start

    def native(self):
        x = self.inputs.clone()
        x[:, DEPTH:-1] = self.table_tokens(self.bias[0])
        x[:, -1] = torch.tensor([self.bias[3 + 4 * i] for i in range(len(x))])
        return self.model(x)[0].numpy()


def authorized_header(path, authority):
    with closing(open_db(path)) as db:
        header = db.execute("SELECT topology,root FROM header WHERE i=0").fetchone()
    expected = (authority["topology"], authority["root"])
    if header != expected:
        raise ValueError("cache is stale relative to the authorized epoch")


@torch.no_grad()
def run(checkpoint, directory):
    torch.set_num_threads(1)
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise ValueError("runtime work directory must be empty")
    identity = sha256(checkpoint.read_bytes()).hexdigest()
    model = Control("scope_supervised").eval()
    with np.load(checkpoint, allow_pickle=False) as data:
        model.load_state_dict({key: torch.from_numpy(data[key]) for key in data.files})
    rng = np.random.default_rng(34201)
    inputs = examples(rng, 48, "composition")[0]
    stream = [
        (
            0 if i % 5 == 4 else 3 + 4 * int(rng.integers(len(inputs))),
            int(rng.integers(1, ADDRESSES))
            if i % 5 == 4
            else int(rng.choice(inputs[0, DEPTH:-1])),
        )
        for i in range(60)
    ]
    root_history = {}
    largest_native_error = 0.0
    native_ns = []
    authority_checks = {}
    records = {}
    for mode in ("rebuild", "scan", "verified", "multi", "adaptive"):
        start = perf_counter_ns()
        net = SharedTable(
            model, inputs, identity, "multi" if mode == "adaptive" else mode
        )
        file = directory / f"{mode}.sqlite"
        initial_file = directory / f"{mode}-initial.sqlite"
        timing = {"slot": [], "query": []}
        manifest = None
        with closing(open_db(file)) as db:
            write(
                db,
                net,
                range(len(net.graph)),
                range(1, len(net.tree)) if net.tree else (),
            )
            if mode == "multi":
                with closing(open_db(initial_file)) as backup:
                    db.backup(backup)
            setup = perf_counter_ns() - start
            for epoch, (index, value) in enumerate(stream, 1):
                start = perf_counter_ns()
                kind = "slot" if index == 0 else "query"
                if mode == "adaptive":
                    net.strategy = "rebuild" if index == 0 else "multi"
                dirty, paths = net.transition(index, value)
                write(db, net, dirty, paths)
                root = net.tree[1].hex() if net.tree else None
                if root is not None:
                    parent = None if manifest is None else manifest["root"]
                    manifest = {
                        "epoch": epoch,
                        "model": identity,
                        "topology": net.topology,
                        "parent": parent,
                        "root": root,
                        "input_sha256": sha256(
                            np.asarray(net.bias).tobytes()
                        ).hexdigest(),
                    }
                    receipt = directory / f"{mode}.json"
                    temp = receipt.with_suffix(".tmp")
                    temp.write_text(json.dumps(manifest), encoding="utf8")
                    temp.replace(receipt)
                    if mode == "rebuild":
                        root_history[epoch] = root
                    elif root != root_history[epoch]:
                        raise ValueError("authenticated root differs from rebuild")
                timing[kind].append(perf_counter_ns() - start)
                cached = np.concatenate([net.values[i] for i in net.outputs], axis=0)
                native_start = perf_counter_ns()
                native = net.native()
                if mode == "rebuild":
                    native_ns.append(perf_counter_ns() - native_start)
                largest_native_error = max(
                    largest_native_error, float(np.max(np.abs(cached - native)))
                )
                np.testing.assert_allclose(cached, native, rtol=0, atol=8e-6)
                np.testing.assert_array_equal(cached.argmax(1), native.argmax(1))
            closing_start = perf_counter_ns()
        close = perf_counter_ns() - closing_start
        if mode == "multi":
            authorized_header(file, manifest)
            shared = net.values[1].copy()
            net.values[1].flat[0] += 1
            try:
                net.transition(3, net.bias[3])
            except ValueError:
                authority_checks["tampered_shared_dependency_rejected"] = True
            else:
                raise ValueError("changed shared dependency passed authentication")
            finally:
                net.values[1] = shared
            code = 'import os, sqlite3, sys; db = sqlite3.connect(sys.argv[1]); db.execute("BEGIN IMMEDIATE"); db.execute("DELETE FROM header"); os._exit(18)'
            child = subprocess.run([sys.executable, "-c", code, str(file)], check=False)
            authorized_header(file, manifest)
            authority_checks["interrupted_transaction"] = child.returncode == 18
            if not authority_checks["interrupted_transaction"]:
                raise ValueError("abrupt writer test did not execute")
            keep_nodes = 2 + 4 * (len(inputs) - 1)
            retained = net.bias[:keep_nodes] + [0] * (len(net.graph) - keep_nodes)
            replacement = SharedTable(model, inputs[:-1], identity, "rebuild", retained)
            cached = np.concatenate(
                [replacement.values[i] for i in replacement.outputs], axis=0
            )
            np.testing.assert_allclose(cached, replacement.native(), rtol=0, atol=8e-6)
            previous = manifest
            migrated = directory / "new-topology.sqlite"
            with closing(open_db(migrated)) as migrated_db:
                write(
                    migrated_db,
                    replacement,
                    range(len(replacement.graph)),
                    range(1, len(replacement.tree)),
                )
            manifest = {
                **previous,
                "epoch": previous["epoch"] + 1,
                "parent": previous["root"],
                "input_sha256": sha256(
                    np.asarray(replacement.bias).tobytes()
                ).hexdigest(),
                "topology": replacement.topology,
                "root": replacement.tree[1].hex(),
            }
            authorized_header(migrated, manifest)
            try:
                authorized_header(file, manifest)
            except ValueError:
                authority_checks["stale_topology_rejected"] = True
            else:
                raise ValueError("old topology accepted after migration")
            manifest = previous
            try:
                authorized_header(initial_file, manifest)
            except ValueError:
                rollback_rejected = True
            else:
                raise ValueError("old cache accepted against latest authority")
        records[mode] = {
            "setup_ns": setup,
            "close_ns": close,
            "update_ns": {key: sum(v) for key, v in timing.items()},
            "p95_update_ns": {
                key: float(np.percentile(v, 95)) for key, v in timing.items()
            },
            "evaluations": net.evaluations,
            "hashes": net.hashes,
        }
    return {
        "edits": len(stream),
        "queries": len(inputs),
        "checkpoint_sha256": identity,
        "rollback_rejected": rollback_rejected,
        "authority_checks": authority_checks,
        "native_batch_recompute_ns": sum(native_ns),
        "largest_native_logit_error": largest_native_error,
        "modes": records,
        "authority": "local single writer holds trusted latest manifest outside DB",
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "directory", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(run(args.checkpoint, args.directory), indent=2) + "\n",
        encoding="utf8",
    )
