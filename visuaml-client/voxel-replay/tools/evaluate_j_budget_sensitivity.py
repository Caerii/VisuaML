"""Paired sensitivity of the three central policies to the time allowance."""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from evaluate_j_search import digest, evaluate, search, summarize, write
from j_search_tasks import Task, held_out, load_zoology


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "search", "score"))
    for name in ("directory", "primary", "upstream"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    root = args.directory
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    generator, checksum = load_zoology(args.upstream)
    manifest = root / "frozen.json"
    primary = json.loads(args.primary.read_text(encoding="utf8"))
    source_digest = digest(args.primary)
    code = {
        f.name: digest(f)
        for f in (
            Path(__file__),
            Path(__file__).with_name("j_search_tasks.py"),
            Path(__file__).with_name("evaluate_j_search.py"),
        )
    }
    if checksum != primary["upstream_sha256"]:
        raise ValueError("upstream generator changed")
    if args.action == "freeze":
        if manifest.exists():
            raise FileExistsError(manifest)
        write(
            manifest,
            {
                "primary": source_digest,
                "code": code,
                "seeds": [89011 + 127 * i for i in range(6)],
                "multipliers_of_primary_cap": [2 / 3, 2],
            },
        )
        return
    frozen = json.loads(manifest.read_text(encoding="utf8"))
    if frozen["primary"] != source_digest or frozen["code"] != code:
        raise ValueError("frozen sensitivity inputs drifted")
    combined = {}
    policies = ("static", "halving", "motif")
    for name, config in primary["configs"].items():
        for multiple in frozen["multipliers_of_primary_cap"]:
            label = f"{name}-{multiple:.4f}"
            cap = config["cap"] * multiple
            rows = []
            for seed in frozen["seeds"]:
                order = np.random.default_rng([seed, 77]).permutation(policies)
                for policy in order:
                    directory = root / label / str(seed) / policy
                    receipt = directory / "search.json"
                    if args.action == "search" and receipt.exists():
                        continue
                    started = perf_counter()
                    task = Task(name, seed, generator)
                    if args.action == "search":
                        directory.mkdir(parents=True, exist_ok=True)
                        row = search(directory, task, policy, config, cap, started)
                        write(receipt, {**row, "manifest": digest(manifest)})
                    else:
                        row = json.loads(receipt.read_text(encoding="utf8"))
                        if row["manifest"] != digest(manifest):
                            raise ValueError("search used another protocol")
                        row["score"] = evaluate(
                            directory, row, task, held_out(name, seed, generator)
                        )
                        rows.append(row)
            if args.action == "score":
                combined[label] = {
                    "cap": cap,
                    "summary": summarize(rows, policies),
                    "rows": rows,
                }
            print(label, args.action, flush=True)
    if args.action == "score":
        write(root / "results.json", {"manifest": digest(manifest), "cells": combined})


if __name__ == "__main__":
    main()
