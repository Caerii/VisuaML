"""Audit held-out quality and cost on paired admission streams."""

from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import mean

import numpy as np

from evaluate_j_search import digest, write

PRICES = (0.0, 0.00025, 0.001, 0.0025, 0.005, 0.010)


def percentile_interval(values):
    x = np.asarray(values)
    rng = np.random.default_rng(151072)
    samples = x[rng.integers(len(x), size=(16000, len(x)))].mean(1)
    return np.quantile(samples, (0.025, 0.975)).tolist()


def bill(row, price):
    return (
        row["online_seconds"]
        + row["common_seconds"]
        + row["verification_seconds"]
        + row["admission"]["seconds"]
        + price * row["admission"]["labels"]
    )


def crossing(series, margin):
    """First observed prefix that remains cheaper and quality-comparable."""
    eligible = [
        row["cost_difference"] < 0 and row["quality_difference"] >= -margin
        for row in series
    ]
    return next((i + 1 for i in range(len(series)) if all(eligible[i:])), None)


def compare(pairs, price, setup, margin):
    length = len(pairs[0][0])
    result = []
    for n in range(1, length + 1):
        cost, quality = [], []
        for a, b in pairs:
            cost.append(
                setup
                + sum(
                    bill(x, price) - bill(y, price)
                    for x, y in zip(a[:n], b[:n], strict=True)
                )
            )
            quality.append(
                mean(
                    x["accuracy"] - y["accuracy"]
                    for x, y in zip(a[:n], b[:n], strict=True)
                )
            )
        result.append(
            {
                "tasks": n,
                "cost_difference": mean(cost),
                "quality_difference": mean(quality),
            }
        )
    last = result[-1]
    last["cost_interval"] = percentile_interval(cost)
    last["quality_interval"] = percentile_interval(quality)
    return {
        "first_sustained_prefix": crossing(result, margin),
        "final_confirms": last["cost_interval"][1] < 0
        and last["quality_interval"][0] >= -margin,
        "prefixes": result,
    }


def audit(root):
    plan_path = root / "frozen.json"
    source_path = root / "calibration.json"
    result_path = root / "results.json"
    plan, calibration, results = [
        json.loads(p.read_text(encoding="utf8"))
        for p in (plan_path, source_path, result_path)
    ]
    if results["plan_sha"] != digest(plan_path) or plan["calibration_sha"] != digest(
        source_path
    ):
        raise ValueError("the benchmark evidence does not match its frozen inputs")
    for name, expected in plan["source"].items():
        if digest(Path(__file__).with_name(name)) != expected:
            raise ValueError(f"source drift: {name}")
    index = {}
    for row in results["rows"]:
        key = (row["stream"], row["seed"], row["policy"], row["task"])
        if key in index:
            raise ValueError(f"duplicate result: {key}")
        index[key] = row
        intake = row["admission"]
        if row["policy"] == "growing" and intake["labels"] not in (0, 24):
            raise ValueError("admission purchase outside frozen limit")
    expected = (
        len(plan["seeds"])
        * len(plan["policies"])
        * sum(map(len, plan["streams"].values()))
    )
    if len(index) != expected:
        raise ValueError("incomplete stream receipt")

    report = {}
    for name, stream in plan["streams"].items():
        grouped = {
            policy: [
                [index[name, seed, policy, i + 1] for i in range(len(stream))]
                for seed in plan["seeds"]
            ]
            for policy in plan["policies"]
        }
        summary = {}
        for policy, streams in grouped.items():
            flat = [r for s in streams for r in s]
            summary[policy] = {
                "mean_accuracy": mean(r["accuracy"] for r in flat),
                "searches": sum(r["search"] for r in flat),
                "admissions": sum(r["admission"]["admitted"] is not None for r in flat),
                "labels": sum(r["admission"]["labels"] for r in flat),
                "measured_seconds_per_stream": mean(
                    sum(bill(r, 0.0) for r in s) for s in streams
                ),
                "updates": sum(r["updates"] for r in flat),
            }
        comparators = {}
        for baseline in ("frozen", "halving", "always"):
            pairs = list(zip(grouped["growing"], grouped[baseline], strict=True))
            # Cost repricing keeps decisions fixed. It does not model a different policy.
            matrix = {
                str(price): {
                    "prepaid": compare(pairs, price, 0.0, plan["quality_margin"]),
                    "cold": compare(
                        pairs, price, calibration["seconds"], plan["quality_margin"]
                    ),
                }
                for price in PRICES
            }
            comparable = matrix[str(plan["nominal_label_seconds"])]["prepaid"]
            net = comparable["prefixes"][-1]["cost_difference"]
            labels_delta = (
                summary["growing"]["labels"] - summary[baseline]["labels"]
            ) / len(pairs)
            free = matrix[str(0.0)]["prepaid"]["prefixes"][-1]["cost_difference"]
            comparators[baseline] = {
                "by_label_price": matrix,
                "prepaid_max_label_seconds": -free / labels_delta
                if labels_delta > 0 and free < 0
                else None,
                "prepaid_streams_to_recover_setup": (
                    int(calibration["seconds"] // -net) + 1
                )
                if comparable["final_confirms"]
                else None,
            }
        report[name] = {"summary": summary, "comparisons": comparators}
    return {
        "source": {
            "plan_sha": digest(plan_path),
            "raw_sha": digest(result_path),
            "calibration_sha": digest(source_path),
        },
        "protocol": plan,
        "calibration": calibration,
        "results": report,
        "rows": results["rows"],
    }


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    write(args.output, audit(args.directory))
