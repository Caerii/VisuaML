"""Verified search and authenticated dependency-cost pilots for G4/G5/G7."""

from argparse import ArgumentParser
from collections import deque
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter
import tracemalloc

import numpy as np

DIR = Path(__file__).resolve().parents[1] / "evidence"
OUT = DIR / "local-predictive-systems.json"
ROOT = DIR.parents[2]
PIN = "99212c341b2b0e280613623bdd6a599fc7183114"
SOURCE = "local-certificate-dependency-repair.json"


def h(value):
    return sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def source():
    p = DIR / SOURCE
    raw = subprocess.check_output(
        ["git", "show", f"{PIN}:{p.relative_to(ROOT).as_posix()}"], cwd=ROOT
    )
    assert p.read_bytes().replace(b"\r\n", b"\n") == raw
    data = json.loads(raw)
    assert all(x["local"]["final"] == x["restart"]["final"] for x in data["results"])
    return sha256(raw).hexdigest()


def graph(seed, family):
    rng = np.random.default_rng(seed)
    n = 42
    colors = rng.integers(3, size=n)
    pp = 0.22 if family == "sparse" else 0.43
    adj = [set() for _ in range(n)]
    groups = [i // 14 for i in range(n)] if family == "separated" else [0] * n
    for i in range(n):
        for j in range(i):
            if groups[i] == groups[j] and colors[i] != colors[j] and rng.random() < pp:
                adj[i].add(j)
                adj[j].add(i)
    return adj


def feature(adj, i):
    neighbors = sorted(adj[i])
    return [
        1,
        len(neighbors),
        sum(j in adj[k] for k in neighbors for j in neighbors) * 0.5,
    ]


def valid(adj, witness):
    return (
        witness is not None
        and len(witness) == len(adj)
        and set(witness) <= {0, 1, 2}
        and all(witness[i] != witness[j] for i, a in enumerate(adj) for j in a)
    )


def components(adj):
    remaining = set(range(len(adj)))
    out = []
    while remaining:
        work = [min(remaining)]
        seen = set(work)
        for a in work:
            for b in sorted(adj[a] - seen):
                seen.add(b)
                work.append(b)
        remaining -= seen
        out.append(work)
    return out


def solve(adj, mode, w=None, groups=None, budget=25000):
    colors = [-1] * len(adj)
    count = 0
    order = []
    priority = (
        [float(np.dot(feature(adj, i), w)) for i in range(len(adj))]
        if w is not None
        else []
    )

    def descend(left):
        nonlocal count
        if not left:
            return True
        if count >= budget:
            return False
        count += 1
        used = {i: {colors[j] for j in adj[i] if colors[j] >= 0} for i in left}
        if mode == "lexicographic":
            node = min(left)
        elif mode == "degree":
            node = max(left, key=lambda i: (len(adj[i]), -i))
        elif mode == "irrelevant":
            node = min(left, key=lambda i: (len(used[i]), len(adj[i]), i))
        elif mode == "learned":
            node = max(left, key=lambda i: (len(used[i]), priority[i], -i))
        else:
            node = max(left, key=lambda i: (len(used[i]), len(adj[i]), -i))
        for c in range(3):
            if c not in used[node]:
                colors[node] = c
                if descend(left - {node}):
                    order.append(node)
                    return True
                colors[node] = -1
        return False

    groups = groups if groups is not None else [list(range(len(adj)))]
    for group in groups:
        if not descend(set(group)):
            return None, count, []
    return colors, count, order[::-1]


def fit():
    x, y = [], []
    for seed in range(200, 212):
        a = graph(seed, "sparse")
        _, _, order = solve(a, "dsatur")
        assert len(order) == len(a)
        for rank, i in enumerate(order):
            x.append(feature(a, i))
            y.append(len(a) - rank)
    return np.linalg.lstsq(x, y, rcond=None)[0]


def search_study():
    start = perf_counter()
    w = fit()
    train = perf_counter() - start
    result, profiles = {}, {}
    for family in ("sparse", "separated", "dense"):
        instances = [graph(seed, family) for seed in range(407, 415)]
        result[family] = {}
        for arm in (
            "lexicographic",
            "degree",
            "dsatur",
            "learned",
            "catalogue",
            "irrelevant",
        ):
            tracemalloc.start()
            start = perf_counter()
            rows = []
            for a in instances:
                pick = components(a) if arm == "catalogue" else None
                sol, visits, _ = solve(a, arm, w if arm == "learned" else None, pick)
                success = valid(a, sol)
                fallback = 0
                if not success and arm not in {"lexicographic", "dsatur"}:
                    sol, fallback, _ = solve(a, "dsatur")
                    success = valid(a, sol)
                rows.append(
                    {
                        "visits": visits,
                        "fallback_visits": fallback,
                        "verified": success,
                        "edges": [
                            [i, j]
                            for i, nb in enumerate(a)
                            for j in sorted(nb)
                            if i < j
                        ],
                        "witness": sol,
                    }
                )
            elapsed = perf_counter() - start
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            result[family][arm] = rows
            profiles[f"{family}/{arm}"] = {
                "seconds": elapsed,
                "peak_python_bytes": peak,
            }
    return result, {"learned_preparation_seconds": train, "measurements": profiles}


def levels(leaves):
    table = [list(leaves)]
    while len(table[-1]) > 1:
        row = table[-1]
        table.append([h(row[i : i + 2]) for i in range(0, len(row), 2)])
    return table


def authenticate(tree, index, entry):
    leaf = h(entry)
    for row in tree[:-1]:
        sibling = row[index ^ 1]
        leaf = h([sibling, leaf] if index % 2 else [leaf, sibling])
        index //= 2
    return leaf == tree[-1][0]


def dag(seed, n, style):
    rng = np.random.default_rng(seed)
    parents = []
    for i in range(n):
        size = min(i, int(rng.integers(0, 4)))
        chosen = (
            set(map(int, rng.choice(i, size=size, replace=False))) if size else set()
        )
        if i and style == "shared" and i % 4 == 0:
            chosen.add(0)
        parents.append(sorted(chosen))
    values = []
    costs = [int(x) for x in rng.integers(1, 20, n)]
    bias = [int(x) for x in rng.integers(0, 10, n)]
    reverse = [[] for _ in parents]
    for i, ps in enumerate(parents):
        values.append(bias[i] + sum(values[j] for j in ps))
        for j in ps:
            reverse[j].append(i)

    def entry(i):
        return [i, parents[i], bias[i], values[i]]

    tree = levels([h(entry(i)) for i in range(n)])
    out = []
    for start in (0, n // 2, n - 2):
        affected = {start}
        work = deque([start])
        reads = 0
        while work:
            i = work.popleft()
            reads += len(reverse[i])
            for j in reverse[i]:
                if j not in affected:
                    affected.add(j)
                    work.append(j)
        assert all(authenticate(tree, i, entry(i)) for i in affected)
        corrupted = entry(start)
        corrupted[-1] += 1
        assert not authenticate(tree, start, corrupted)
        realized = []
        incremental = values.copy()
        for i, ps in enumerate(parents):
            realized.append(bias[i] + int(i == start) + sum(realized[j] for j in ps))
            if i in affected:
                incremental[i] = (
                    bias[i] + int(i == start) + sum(incremental[j] for j in ps)
                )
        actual = {i for i in range(n) if values[i] != realized[i]}
        assert incremental == realized and actual == affected
        out.append(
            {
                "fault": start,
                "expected_cost": sum(costs[i] for i in affected),
                "realized_cost": sum(costs[i] for i in actual),
                "full_cost": sum(costs),
                "authenticated_nodes": len(affected),
                "proof_hashes": len(affected) * (len(tree) - 1),
                "reverse_edges_read": reads,
            }
        )
    return {
        "seed": seed,
        "nodes": n,
        "style": style,
        "trusted_root": tree[-1][0],
        "parents": parents,
        "conditions": out,
        "unannounced_mutation_requires_audit": True,
    }


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    p.add_argument("--reload", action="store_true")
    a = p.parse_args()
    started = perf_counter()
    pinned = source()
    retrieval = perf_counter() - started
    search, timing = search_study()
    dag_started = perf_counter()
    tracemalloc.start()
    dags = [
        dag(s, n, k)
        for s in (812, 913, 1148)
        for n in (128, 512)
        for k in ("sparse", "shared")
    ]
    _, dag_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    timing["DAG"] = {
        "seconds": perf_counter() - dag_started,
        "peak_python_bytes": dag_peak,
    }
    timing["pinned_source_seconds"] = retrieval
    data = {
        "format": "visuaml-predictive-systems-v1",
        "pinned": pinned,
        "search": search,
        "dags": dags,
    }
    raw = json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n"
    if a.write:
        OUT.write_text(raw, encoding="utf-8", newline="\n")
        OUT.with_name("local-predictive-systems-profile.json").write_text(
            json.dumps(timing, indent=2) + "\n", encoding="utf-8"
        )
    if a.reload:
        assert OUT.read_bytes() == raw.encode()
        print(
            "Reproduced graph searches and authenticated dependency-cost predictions."
        )
    print(
        {
            family: {
                arm: (
                    sum(x["verified"] for x in rows),
                    sum(x["visits"] + x["fallback_visits"] for x in rows),
                )
                for arm, rows in arms.items()
            }
            for family, arms in search.items()
        }
    )


if __name__ == "__main__":
    main()
