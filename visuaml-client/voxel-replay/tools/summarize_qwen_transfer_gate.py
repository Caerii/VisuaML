"""Replay selector choices on native results and account for work by stage."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path


def replay(row, policy, *, source_warm=False):
    audit, cost = row["audit"], row["costs"]
    diagnostic = {"geometry_first": "geometry", "response_first": "response"}.get(policy)
    first = "own" if policy == "own_only" else row["choices"][policy]
    order = [first] if policy == "own_only" else [first, "own" if first == "direct" else "direct"]
    # The common recipient radius comes from its donor SVD, even for
    # direct transfer. The source basis is acquired at most once.
    source_seconds = 0. if source_warm else cost["source_setup"]
    source_paid = diagnostic is not None
    seconds = cost["own_setup"] + (source_seconds + cost[diagnostic] if source_paid else 0.)
    tried = []
    for route in order:
        if route == "direct" and not source_paid:
            seconds += source_seconds
            source_paid = True
        tried.append(route)
        seconds += audit[route]["seconds"]
        if audit[route]["exact"]:
            return {"exact": True, "seconds": seconds, "tried": tried}
    return {"exact": False, "seconds": seconds, "tried": tried}


def summarize_policies(rows, *, source_warm):
    policies = {}
    for policy in ("own_only", "own_first", "direct_first", "geometry_first", "response_first"):
        outcomes = [replay(row, policy, source_warm=source_warm) for row in rows]
        exact = sum(outcome["exact"] for outcome in outcomes)
        seconds = sum(outcome["seconds"] for outcome in outcomes)
        policies[policy] = {"exact": exact, "seconds": seconds, "seconds_per_exact": seconds / exact if exact else None,
                            "direct_first": sum(outcome["tried"][0] == "direct" for outcome in outcomes),
                            "fallbacks": sum(len(outcome["tried"]) == 2 for outcome in outcomes)}
    oracle = sum(min(replay(row, order, source_warm=source_warm)["seconds"]
                     for order in ("own_first", "direct_first")) for row in rows)
    return {"policies": policies, "perfect_order_seconds": oracle,
            "best_fixed_order_headroom": min(policies["own_first"]["seconds"], policies["direct_first"]["seconds"])
            - oracle}


def rank_agreement(rows, score):
    positives = [score(row) for row in rows if row["audit"]["direct"]["exact"]]
    negatives = [score(row) for row in rows if not row["audit"]["direct"]["exact"]]
    if not positives or not negatives:
        return None
    wins = sum(1. if a > b else .5 if a == b else 0. for a in positives for b in negatives)
    return wins / (len(positives) * len(negatives))


def summarize(receipt):
    rows = [row["measurement"] for row in receipt["results"] if "measurement" in row]
    availability = Counter(tuple(route for route in ("own", "direct") if row["audit"][route]["exact"])
                           for row in rows)
    predictions = {}
    for policy in ("geometry_first", "response_first"):
        predictions[policy] = {name: sum(
            row["choices"][policy] == choice and row["audit"]["direct"]["exact"] == exact for row in rows
        ) for name, choice, exact in (("predicted_pass", "direct", True), ("false_pass", "direct", False),
                                      ("missed_pass", "own", True), ("predicted_fail", "own", False))}
    return {"checkpoint": receipt["checkpoint"], "attempted": len(receipt["results"]), "paired": len(rows),
            "eligible": [sum(row["controls"][i].get("eligible", False) for row in receipt["results"])
                         for i in (0, 1)],
            "qualification_read_seconds": sum(control.get("read_seconds", 0.)
                                              for row in receipt["results"] for control in row["controls"]),
            "availability": {"+".join(key) or "neither": value for key, value in availability.items()},
            "predictions": predictions, "rank_agreement": {
                "geometry": rank_agreement(rows, lambda row: row["retention"]),
                "response": rank_agreement(rows, lambda row: min(row["predicted_margins"])),
            },
            "diagnostic_seconds": {key: sum(row["costs"][key] for row in rows) for key in ("geometry", "response")},
            "source_cold": summarize_policies(rows, source_warm=False),
            "source_warm": summarize_policies(rows, source_warm=True)}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("receipts", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps([summarize(json.loads(path.read_text(encoding="utf8"))) for path in args.receipts], indent=2))
