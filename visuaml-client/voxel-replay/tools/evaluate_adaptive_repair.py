"""Predict repair economics for a persistent neural DAG and audit recovery."""

from argparse import ArgumentParser
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from time import perf_counter_ns

import numpy as np

from evaluate_dynamic_repairs import Cache, checksum, fixture, workload


class Network(Cache):
    def __init__(self, graph, bias, weights, mode):
        self.weights = weights
        self.node_ids = list(range(len(graph)))
        self.multi_hashes = 0
        super().__init__(
            graph,
            bias,
            self.node_ids,
            "verified" if mode in ("multi", "rebuild") else mode,
        )
        self.strategy = mode
        self.topology = checksum(json.dumps(graph).encode(), weights.tobytes()).hex()

    def compute(self, indices):
        start = perf_counter_ns()
        for i in indices:
            v = np.full(self.weights.shape[1], self.bias[i] * 0.001)
            for p in self.graph[i]:
                v += self.values[p]
            self.values[i] = np.tanh(self.weights[i] @ v)
            self.evaluations += 1
        self.recompute_ns += perf_counter_ns() - start

    def leaf(self, i):
        return self.hash(
            json.dumps([i, self.graph[i], self.bias[i]]).encode(),
            self.weights[i].tobytes(),
            self.values[i].tobytes(),
        )

    def authenticate_batch(self, indices):
        n = len(self.graph)
        layer = {n + i: self.leaf(i) for i in indices}
        while 1 not in layer:
            parents = {}
            for j in sorted({i // 2 for i in layer}):
                parents[j] = self.hash(
                    layer.get(j * 2, self.tree[j * 2]),
                    layer.get(j * 2 + 1, self.tree[j * 2 + 1]),
                )
            layer = parents
        return layer[1] == self.tree[1]

    def transition(self, i, value):
        dirty = (
            list(range(len(self.graph)))
            if self.strategy == "rebuild"
            else self.affected(i)
        )
        if self.tree is not None and self.strategy != "rebuild":
            boundary = sorted(set(dirty).union(p for k in dirty for p in self.graph[k]))
            if self.strategy == "multi":
                before = self.hashes
                valid = self.authenticate_batch(boundary)
                self.multi_hashes += self.hashes - before
            else:
                valid = all(self.authenticated(k) for k in boundary)
            if not valid:
                raise ValueError("Cached neural dependency differs from committed root")
        self.bias[i] = value
        self.compute(dirty)
        changed = set()
        if self.tree is not None:
            n = len(self.graph)
            for k in dirty:
                j = n + k
                self.tree[j] = self.leaf(k)
                changed.add(j)
                j //= 2
                while j:
                    changed.add(j)
                    j //= 2
            for j in sorted((j for j in changed if j < n), reverse=True):
                self.tree[j] = self.hash(self.tree[2 * j], self.tree[2 * j + 1])
        return dirty, changed


def write(db, net, nodes, hashes):
    with db:
        db.executemany(
            "INSERT OR REPLACE INTO nodes VALUES(?,?,?)",
            ((i, net.bias[i], net.values[i].tobytes()) for i in nodes),
        )
        db.executemany(
            "INSERT OR REPLACE INTO tree VALUES(?,?)",
            ((i, net.tree[i]) for i in hashes),
        )
        root = net.tree[1].hex() if net.tree is not None else None
        db.execute("INSERT OR REPLACE INTO header VALUES(0,?,?)", (net.topology, root))


def open_db(path):
    db = sqlite3.connect(path)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=FULL")
    db.executescript(
        "CREATE TABLE IF NOT EXISTS nodes(i INTEGER PRIMARY KEY,bias INT,value BLOB);"
        "CREATE TABLE IF NOT EXISTS tree(i INTEGER PRIMARY KEY,digest BLOB);"
        "CREATE TABLE IF NOT EXISTS header(i INTEGER PRIMARY KEY,topology TEXT,root TEXT);"
    )
    return db


def run_arm(path, g, b, w, stream, mode, oracle=None):
    start = perf_counter_ns()
    net = Network(g, b, w, mode)
    db = open_db(path)
    write(db, net, range(len(g)), range(1, len(net.tree)) if net.tree else ())
    init = perf_counter_ns() - start
    outcomes = []
    timings = []
    for i, (ix, v) in enumerate(stream):
        start = perf_counter_ns()
        dirty, hashes = net.transition(ix, v)
        write(db, net, dirty, hashes)
        timings.append(perf_counter_ns() - start)
        if oracle is None:
            outcomes.append(np.stack(net.values))
        else:
            np.testing.assert_array_equal(net.values, oracle[i])
    recorded = db.execute("SELECT topology,root FROM header WHERE i=0").fetchone()
    start = perf_counter_ns()
    db.close()
    close = perf_counter_ns() - start
    return (
        {
            "setup_ns": init,
            "update_ns": sum(timings),
            "close_ns": close,
            "total_ns": init + sum(timings) + close,
            "evaluations": net.evaluations,
            "hashes": net.hashes,
            "multiproof_hashes": net.multi_hashes,
            "topology": recorded[0],
            "root": recorded[1],
            "sqlite_bytes": path.stat().st_size,
        },
        outcomes,
        net,
    )


def workload_fixture(seed, n, layout, kind):
    g, b, _ = fixture(n, layout, seed)
    w = np.random.default_rng(seed + 9).normal(0, 0.12, (n, 16, 16))
    stream = workload(n, seed + 31, kind, 22)
    sizes = []
    for ix, _ in stream:
        dirty = {ix}
        for j in range(ix + 1, n):
            if dirty.intersection(g[j]):
                dirty.add(j)
        boundary = set(dirty).union(p for j in dirty for p in g[j])
        sizes.append((len(dirty) / n, len(boundary) / n))
    a, boundary = np.mean(sizes, axis=0)
    return g, b, w, stream, np.array([1, np.log2(n), a, boundary, a * np.log2(n)])


def crash_probe(path, net):
    before = (net.topology, net.tree[1].hex())
    p = subprocess.run([sys.executable, __file__, "--crash", str(path)], check=False)
    assert p.returncode == 18
    with closing(sqlite3.connect(path)) as db:
        meta = db.execute("SELECT topology,root FROM header").fetchone()
        saved = db.execute("SELECT bias,value FROM nodes ORDER BY i").fetchall()
        tree = dict(db.execute("SELECT i,digest FROM tree"))
    assert meta == before
    assert [a for a, _ in saved] == net.bias
    assert all(
        v == old.tobytes() for (_, v), old in zip(saved, net.values, strict=True)
    )
    assert all(tree[i] == v for i, v in enumerate(net.tree) if i)
    # Reload the committed values and tree without executing the neural nodes.
    net.values = [np.frombuffer(raw, dtype=np.float64).copy() for _, raw in saved]
    net.tree = [None] + [tree[i] for i in range(1, len(net.tree))]
    assert net.authenticate_batch(range(len(net.graph)))
    net.values[0][0] += 1.0
    assert not net.authenticate_batch([0])
    net.values[0] = np.frombuffer(saved[0][1], dtype=np.float64).copy()
    # Graph edits rebuild the trusted topology and affected cache atomically.
    edited = [p.copy() for p in net.graph]
    last = len(edited) - 1
    edited[last] = sorted(set(edited[last]) ^ {0})
    altered = Network(edited, net.bias, net.weights, "multi")
    assert altered.topology != net.topology and altered.tree[1] != net.tree[1]
    with closing(open_db(path)) as db:
        write(db, altered, range(len(edited)), range(1, len(altered.tree)))
        assert db.execute("SELECT topology,root FROM header WHERE i=0").fetchone() == (
            altered.topology,
            altered.tree[1].hex(),
        )
    return {
        "uncommitted_process_exit": p.returncode,
        "full_tree_reloaded": True,
        "multiproof_rejected_altered_value": True,
        "changed_topology_root": altered.tree[1].hex(),
    }


def run(directory):
    directory.mkdir(parents=True, exist_ok=True)
    modes = ("rebuild", "scan", "reverse", "verified", "multi")
    cases = [
        (n, layout, k)
        for n in (128, 512)
        for layout in ("sparse", "partitioned", "shared")
        for k in ("early", "late", "uniform")
    ]
    records = {}
    vectors, targets = [], []
    for seed in (4228, 9829):
        if seed == 9829:
            x = np.stack(vectors)
            beta = np.linalg.solve(
                x.T @ x + np.eye(x.shape[1]) * 0.02, x.T @ np.log(targets)
            )
            forecasts = {}
            for n, layout, k in cases:
                start = perf_counter_ns()
                *_, f = workload_fixture(seed, n, layout, k)
                values = np.exp(f @ beta)
                forecasts[f"{n}/{layout}/{k}"] = {
                    "modes": {m: float(v) for m, v in zip(modes, values, strict=True)},
                    "feature_and_predict_ns": perf_counter_ns() - start,
                }
            (directory / "frozen-selection.json").write_text(
                json.dumps(forecasts, sort_keys=True)
            )
        for n, layout, k in cases:
            g, b, w, stream, f = workload_fixture(seed, n, layout, k)
            key = f"{seed}/{n}/{layout}/{k}"
            result = {}
            oracle = None
            for mode in modes:
                path = directory / f"{key.replace('/', '-')}-{mode}.sqlite"
                report, generated, net = run_arm(path, g, b, w, stream, mode, oracle)
                if oracle is None:
                    oracle = generated
                result[mode] = report
            if seed == 4228:
                vectors.append(f)
                targets.append([result[m]["total_ns"] for m in modes])
            records[key] = result
    recovery = crash_probe(path, net)
    return {
        "plan_sha256": sha256(
            (directory / "frozen-selection.json").read_bytes()
        ).hexdigest(),
        "frozen_forecasts": forecasts,
        "workloads": records,
        "recovery": recovery,
        "updates_per_stream": 22,
        "trusted_modes": ["rebuild", "verified", "multi"],
    }


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--crash":
        import os

        db = sqlite3.connect(sys.argv[2])
        db.execute("BEGIN IMMEDIATE")
        db.execute("UPDATE nodes SET bias=bias+1 WHERE i=0")
        db.execute("UPDATE header SET root='partial'")
        os._exit(18)
    p = ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(
        json.dumps(run(args.directory), indent=2) + "\n", encoding="utf8"
    )
