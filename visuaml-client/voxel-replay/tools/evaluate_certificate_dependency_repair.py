"""Verify cache dependencies and local repair at increasing workflow depths."""

from argparse import ArgumentParser
import json
from pathlib import Path
import random

OUT = (
    Path(__file__).resolve().parents[1]
    / "evidence"
    / "local-certificate-dependency-repair.json"
)
DEPTHS = (2, 4, 6)
SCENARIOS = ("leaf", "cancelled-leaves", "internal")


def inputs(depth, seed):
    rng = random.Random(seed)
    return [tuple(rng.randint(1, 63) for _ in range(8)) for _ in range(1 << depth)]


def nodes(depth):
    return [
        (level, position)
        for level in range(depth + 1)
        for position in range(1 << (depth - level))
    ]


def compute(node, raw, cache):
    level, pos = node
    if level == 0:
        return sum(raw[pos])
    return cache[level - 1, 2 * pos] + cache[level - 1, 2 * pos + 1]


def inspect(raw, cache, order):
    return [node for node in order if compute(node, raw, cache) != cache[node]]


def invalidated(bad, depth):
    result = set()
    for level, i in bad:
        result.update(
            (layer, i >> (layer - level)) for layer in range(level, depth + 1)
        )
    return result


def replay(raw, order, prior, affected, budget):
    cache = prior.copy()
    updated = []
    for node in order:
        if node not in affected:
            continue
        if budget is not None and len(updated) == budget:
            return {
                "returned": False,
                "work": len(updated),
                "updated": updated,
                "final": None,
            }
        cache[node] = compute(node, raw, cache)
        updated.append(node)
    assert not inspect(raw, cache, order)
    result = cache[order[-1]]
    assert result == sum(sum(row) for row in raw)
    return {"returned": True, "work": len(updated), "updated": updated, "final": result}


def evaluate(depth, scenario):
    raw = inputs(depth, 15409 + depth)
    order = nodes(depth)
    cache = {}
    for node in order:
        cache[node] = compute(node, raw, cache)
    corrupt = cache.copy()
    if scenario == "internal":
        corrupt[1, 1] += 3
    else:
        corrupt[0, 0] += 5
        if scenario == "cancelled-leaves":
            corrupt[0, 1] -= 5
    bad = inspect(raw, corrupt, order)
    assert bad
    chosen = invalidated(bad, depth)
    if scenario == "cancelled-leaves":
        assert compute((1, 0), raw, corrupt) == cache[1, 0]
    limit = 2 * (depth + 1)
    repaired = replay(raw, order, corrupt, chosen, None)
    restart = replay(raw, order, corrupt, set(order), None)
    assert repaired["final"] == restart["final"]
    budgeted = {
        "local": replay(raw, order, corrupt, chosen, limit),
        "restart": replay(raw, order, corrupt, set(order), limit),
    }
    assert budgeted["local"]["returned"]
    return {
        "depth": depth,
        "case": scenario,
        "node_count": len(order),
        "audit_reads": len(order),
        "bad": bad,
        "initial_sources": raw,
        "local": repaired,
        "restart": restart,
        "budget": limit,
        "bounded": budgeted,
        "unchanged_certificates": len(order) - len(chosen),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true")
    group.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    results = [evaluate(d, s) for d in DEPTHS for s in SCENARIOS]
    payload = (
        json.dumps(
            {"format": "visuaml-certificate-dependency-repair-v1", "results": results},
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    )
    print(
        [
            (r["depth"], r["case"], r["local"]["work"], r["restart"]["work"])
            for r in results
        ]
    )
    if args.write:
        OUT.write_text(payload, encoding="utf-8", newline="\n")
    if args.reload:
        assert OUT.read_bytes() == payload.encode()
        print("Reproduced dependency localization and bounded repair.")


if __name__ == "__main__":
    main()
