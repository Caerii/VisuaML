"""Verify switch receipts and diagnose changes to the requested read semantics."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_j_search import digest, evaluate, write
from evaluate_k_switch import SwitchTask, examples, load_updates
from j_search_tasks import TEST_LENGTH, load_zoology


def outcome(row):
    checkpoint = row["checkpoint"] or {}
    return {
        "seed": row["seed"],
        "accuracy": row["score"]["primary"],
        "all_queries_correct": row["score"].get("all_queries"),
        "steps": checkpoint.get("steps", 0),
        "checkpoint_sha256": checkpoint.get("sha256"),
        "checkpoint_seconds": checkpoint.get("seconds"),
        "architecture": checkpoint.get("candidate"),
        "wall_seconds": row["wall_seconds"],
        "probe": row["probe"],
    }


def run(directory, upstream):
    manifest = directory / "frozen.json"
    protocol = json.loads(manifest.read_text(encoding="utf8"))
    results_path = directory / "results.json"
    results = json.loads(results_path.read_text(encoding="utf8"))
    if results["manifest"] != digest(manifest):
        raise ValueError("evaluations refer to a different freeze")
    generator, ordinary_hash = load_zoology(upstream)
    updates, overwrite_hash = load_updates(upstream)
    if (ordinary_hash, overwrite_hash) != (
        protocol["mqar_sha"],
        protocol["updates_sha"],
    ):
        raise ValueError("upstream data implementation changed")

    domains = {}
    for name, report in results["domains"].items():
        policies = {}
        for p in protocol["policies"]:
            group = [r for r in report["rows"] if r["policy"] == p]
            if sorted(r["seed"] for r in group) != sorted(protocol["seeds"]):
                raise ValueError("expected exactly one result for every frozen pair")
            for row in group:
                checkpoint = row["checkpoint"]
                if checkpoint is None:
                    if row["score"]["primary"] != 0:
                        raise ValueError("credit without a valid checkpoint")
                    continue
                checkpoint_path = (
                    directory / name / str(row["seed"]) / p / checkpoint["path"]
                )
                if (
                    checkpoint["seconds"] > protocol["cap"]
                    or digest(checkpoint_path) != checkpoint["sha256"]
                ):
                    raise ValueError("invalid checkpoint")
            policies[p] = [outcome(row) for row in group]
        domains[name] = {"summary": report["summary"], "policies": policies}

    drift = {}
    for trained, shifted in (
        ("first_write", "latest_write"),
        ("latest_write", "first_write"),
    ):
        measurements = []
        group = (
            r for r in results["domains"][trained]["rows"] if r["policy"] == "motif"
        )
        for row in group:
            seed = row["seed"]
            shared = seed + 900000
            (x, old_y), _ = examples(
                trained, generator, updates, shared, 512, TEST_LENGTH
            )
            (same_x, new_y), _ = examples(
                shifted, generator, updates, shared, 512, TEST_LENGTH
            )
            if not torch.equal(x, same_x) or not torch.equal(
                old_y != -100, new_y != -100
            ):
                raise ValueError(
                    "drift comparison requires identical inputs and query positions"
                )
            task = SwitchTask(trained, seed, generator, updates, protocol["static"])
            artifacts = directory / trained / str(seed) / "motif"
            result = evaluate(artifacts, row, task, (x, new_y))
            measurements.append(
                {
                    "seed": seed,
                    "as_trained": row["score"]["primary"],
                    "different_read_semantics": result["primary"],
                }
            )
        drift[f"{trained}_to_{shifted}"] = {
            "per_seed": measurements,
            "mean": float(
                np.mean([r["different_read_semantics"] for r in measurements])
            ),
        }
    return {
        "frozen_sha256": digest(manifest),
        "raw_results_sha256": digest(results_path),
        "protocol": protocol,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "domains": domains,
        "posthoc_label_drift": drift,
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("directory", "upstream", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    write(args.output, run(args.directory, args.upstream))
