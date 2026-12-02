"""Compare complete repeated-update costs on identical deterministic DAGs."""

from argparse import ArgumentParser
from collections import deque
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
import json
import sys

import numpy as np


def checksum(*parts):
    return sha256(b"".join(parts)).digest()


def node(parents, value, work):
    for _ in range(work):
        value = (1664525 * value + 1013904223) & 0xFFFFFFFF
    return (value + sum(parents)) & 0xFFFFFFFF


def fixture(n, layout, seed):
    rng = np.random.default_rng(seed)
    width = n // 16
    graph = []
    for i in range(n):
        first = (i // width) * width if layout == "partitioned" else 0
        parents = sorted(
            map(
                int,
                rng.choice(
                    np.arange(first, i),
                    min(i - first, int(rng.integers(0, 4))),
                    replace=False,
                ),
            )
        )
        if layout == "shared" and i and i % 4 == 0:
            parents = sorted(set(parents) | {0})
        graph.append(parents)
    # All layouts expose every partition through an explicit readout.
    graph[-1] = sorted(set(graph[-1]) | set(range(width - 1, n - 1, width)))
    return (
        graph,
        rng.integers(2, 120, size=n).tolist(),
        rng.integers(1, 20, size=n).tolist(),
    )


class Cache:
    def __init__(self, graph, bias, work, mode):
        self.graph, self.bias, self.work, self.mode = graph, bias.copy(), work, mode
        self.values = [0] * len(graph)
        self.evaluations = 0
        self.invalidated_edges = 0
        self.hashes = 0
        self.validation_ns = 0
        self.invalidation_ns = 0
        self.recompute_ns = 0
        self.reverse = None
        if mode in ("reverse", "verified"):
            self.reverse = [[] for _ in graph]
            for i, parents in enumerate(graph):
                for p in parents:
                    self.reverse[p].append(i)
        self.compute(range(len(graph)))
        self.tree = None
        if mode == "verified":
            n = len(graph)
            self.tree = [None] * n + [self.leaf(i) for i in range(n)]
            for i in reversed(range(1, n)):
                self.tree[i] = self.hash(self.tree[2 * i], self.tree[2 * i + 1])

    def compute(self, indices):
        start = perf_counter_ns()
        for i in indices:
            self.values[i] = node(
                (self.values[p] for p in self.graph[i]), self.bias[i], self.work[i]
            )
            self.evaluations += 1
        self.recompute_ns += perf_counter_ns() - start

    def hash(self, *parts):
        self.hashes += 1
        return checksum(*parts)

    def leaf(self, i):
        return self.hash(
            json.dumps(
                [i, self.graph[i], self.bias[i], self.work[i], self.values[i]]
            ).encode()
        )

    def authenticated(self, i):
        at = i + len(self.graph)
        leaf = self.leaf(i)
        while at > 1:
            sibling = self.tree[at ^ 1]
            leaf = self.hash(sibling, leaf) if at & 1 else self.hash(leaf, sibling)
            at //= 2
        return leaf == self.tree[1]

    def affected(self, index):
        if self.mode == "full":
            return range(len(self.graph))
        if self.mode == "scan":
            # Conventional topological dirty propagation with cached node values.
            dirty = {index}
            for i in range(index + 1, len(self.graph)):
                for p in self.graph[i]:
                    self.invalidated_edges += 1
                    if p in dirty:
                        dirty.add(i)
                        break
            return sorted(dirty)
        dirty = {index}
        q = deque(dirty)
        while q:
            for j in self.reverse[q.popleft()]:
                self.invalidated_edges += 1
                if j not in dirty:
                    dirty.add(j)
                    q.append(j)
        return sorted(dirty)

    def update(self, index, value):
        start = perf_counter_ns()
        affected = self.affected(index)
        self.invalidation_ns += perf_counter_ns() - start
        if self.tree is not None:
            start = perf_counter_ns()
            inputs = set(affected).union(p for i in affected for p in self.graph[i])
            if not all(self.authenticated(i) for i in sorted(inputs)):
                raise ValueError("Cached input or dependency failed authentication")
            self.validation_ns += perf_counter_ns() - start
        self.bias[index] = value
        self.compute(affected)
        if self.tree is not None:
            start = perf_counter_ns()
            n = len(self.graph)
            changed = set()
            for i in affected:
                self.tree[n + i] = self.leaf(i)
                j = (n + i) // 2
                while j > 0:
                    changed.add(j)
                    j //= 2
            for j in sorted(changed, reverse=True):
                self.tree[j] = self.hash(self.tree[2 * j], self.tree[2 * j + 1])
            self.validation_ns += perf_counter_ns() - start


def storage(value):
    size = sys.getsizeof(value)
    return size + sum(map(storage, value)) if isinstance(value, list) else size


def workload(n, seed, kind, count):
    rng = np.random.default_rng(seed)
    if kind == "early":
        population = np.arange(n // 16)
    elif kind == "late":
        population = np.arange(n * 3 // 4, n)
    else:
        population = np.arange(n)
    return list(
        zip(
            rng.choice(population, count).tolist(),
            rng.integers(130, 2000, count).tolist(),
            strict=True,
        )
    )


def benchmark(graph, bias, cost, changes, mode, oracle=None):
    start = perf_counter_ns()
    cache = Cache(graph, bias, cost, mode)
    build = perf_counter_ns() - start
    actual = []
    updates = []
    for i, (index, value) in enumerate(changes):
        start = perf_counter_ns()
        cache.update(index, value)
        updates.append(perf_counter_ns() - start)
        if oracle is None:
            actual.append(cache.values.copy())
        elif cache.values != oracle[i]:
            raise AssertionError("Update differs from independent full recomputation")
    measured = {
        "invalidation_ns": cache.invalidation_ns,
        "edge_reads": cache.invalidated_edges,
        "measured_hashes": cache.hashes,
    }
    postcheck = False
    if mode == "verified":
        # Root and paths must describe the latest state after every sequence.
        assert all(cache.authenticated(i) for i in range(len(graph)))
        victim = changes[-1][0]
        cache.values[victim] ^= 1
        try:
            cache.update(victim, 0)
        except ValueError:
            postcheck = True
        else:
            raise AssertionError("Modified cache accepted")
    return {
        "build_ns": build,
        "update_ns": sum(updates),
        "median_update_ns": float(np.median(updates)),
        "p95_update_ns": float(np.quantile(updates, 0.95)),
        "recompute_ns_including_build": cache.recompute_ns,
        "validation_and_root_update_ns": cache.validation_ns,
        "held_python_bytes_upper_estimate": sum(
            storage(v)
            for v in (
                cache.graph,
                cache.bias,
                cache.work,
                cache.values,
                cache.reverse,
                cache.tree,
            )
        ),
        "node_evaluations": cache.evaluations,
        **measured,
        "postcheck_rejected_corruption": postcheck,
        "postcheck_hashes": cache.hashes - measured["measured_hashes"],
    }, actual


def run():
    modes = ("full", "scan", "reverse", "verified")
    profiles = {}
    choices = {}
    for n in (256, 1024, 4096):
        for kind in ("early", "uniform", "late"):
            training_cost = {}
            for layout in ("sparse", "shared", "partitioned"):
                g, b, c = fixture(n, layout, 212)
                changes = workload(n, 901, kind, 20)
                record, _ = benchmark(g, b, c, changes, "verified")
                training_cost[layout] = record["build_ns"] + record["update_ns"]
            chosen = min(training_cost, key=training_cost.get)
            choices[f"{n}/{kind}"] = {
                "selected_from_training": chosen,
                "train_cost_ns": training_cost,
            }
            for seed in (421, 547):
                for layout in training_cost:
                    g, b, c = fixture(n, layout, seed)
                    changes = workload(n, 1111 + seed, kind, 40)
                    base, oracle = benchmark(g, b, c, changes, "full")
                    measures = {"full": base}
                    for mode in modes[1:]:
                        measures[mode], _ = benchmark(g, b, c, changes, mode, oracle)
                    profiles[f"{n}/{kind}/{layout}/{seed}"] = measures
    return {
        "choices": choices,
        "workloads": profiles,
        "updates_per_workload": 40,
        "note": "Layouts change the generated program; all mode comparisons within layout are exact.",
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2) + "\n", encoding="utf8")
