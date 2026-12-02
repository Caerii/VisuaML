"""Cross task-generator and architecture transfer using source-only fits."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import json
import subprocess

import numpy as np
import torch

from evaluate_j_search import digest, evaluate, fitted, search, summarize, write
from j_search_tasks import (
    SEQUENCE_CONFIGS,
    ZOOLOGY_REVISION,
    Task,
    held_out,
    load_zoology,
)


def freeze(path, source, generator_hash):
    rows = json.loads(source.read_text(encoding="utf8"))["portable"]
    primary = json.loads(source.with_name("frozen.json").read_text(encoding="utf8"))
    cells = []
    for source_family in ("attention", "gru"):
        subset = [
            r for r in rows if SEQUENCE_CONFIGS[r["candidate"]][0] == source_family
        ]
        candidates = sorted({row["candidate"] for row in subset})
        default = max(
            candidates,
            key=lambda i: np.mean([r["target"] for r in subset if r["candidate"] == i]),
        )
        for target_family in ("attention", "gru"):
            for name in ("source", "mqar"):
                family = [
                    i for i, c in enumerate(SEQUENCE_CONFIGS) if c[0] == target_family
                ]
                transferred_default = next(
                    i
                    for i in family
                    if SEQUENCE_CONFIGS[i][1:] == SEQUENCE_CONFIGS[default][1:]
                )
                cells.append(
                    {
                        "fit_family": source_family,
                        "target_family": target_family,
                        "name": name,
                        "static": transferred_default,
                        "prior": [i for i in family if SEQUENCE_CONFIGS[i][2]],
                        "fits": [fitted(subset, level) for level in range(4)],
                    }
                )
    manifest = {
        "cells": cells,
        "seed_stream": [680009 + i * 127 for i in range(8)],
        "source_sha256": digest(source),
        "zoology_sha256": generator_hash,
        "comes_after_primary": digest(source.with_name("frozen.json")),
        "cap": primary["configs"]["mqar"]["cap"],
        "code": {
            file.name: digest(file)
            for file in [
                Path(__file__),
                Path(__file__).with_name("evaluate_j_search.py"),
                Path(__file__).with_name("j_search_tasks.py"),
            ]
        },
    }
    if path.exists():
        raise FileExistsError(path)
    write(path, manifest)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "search", "score"))
    for name in ("directory", "source", "zoology"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    path = args.directory / "frozen.json"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    revision = subprocess.check_output(
        ["git", "-C", str(args.zoology), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != ZOOLOGY_REVISION:
        raise ValueError("wrong generator revision")
    generator, generator_hash = load_zoology(args.zoology)
    if args.action == "freeze":
        freeze(path, args.source, generator_hash)
        return
    frozen = json.loads(path.read_text(encoding="utf8"))
    if (
        frozen["zoology_sha256"] != generator_hash
        or frozen["source_sha256"] != digest(args.source)
        or any(
            digest(Path(__file__).with_name(name)) != checksum
            for name, checksum in frozen["code"].items()
        )
    ):
        raise ValueError("frozen transfer protocol drift")
    manifest_hash = digest(path)
    policies = ("static", "halving", "motif")
    for cell in frozen["cells"]:
        fit_family, target_family, name = (
            cell[k] for k in ("fit_family", "target_family", "name")
        )
        key = f"{fit_family}-{target_family}-{name}"
        rows = []
        for seed in frozen["seed_stream"]:
            selection = np.random.default_rng([seed, 57]).permutation(policies)
            for policy in selection:
                directory = args.directory / key / str(seed) / policy
                receipt = directory / "search.json"
                if args.action == "search":
                    if receipt.exists():
                        continue
                    directory.mkdir(parents=True, exist_ok=True)
                    started = perf_counter()
                    task = Task(name, seed, generator, family=target_family)
                    row = search(directory, task, policy, cell, frozen["cap"], started)
                    write(receipt, {**row, "manifest": manifest_hash})
                else:
                    row = json.loads(receipt.read_text(encoding="utf8"))
                    if row["manifest"] != manifest_hash:
                        raise ValueError("invalid transfer receipt")
                    task = Task(name, seed, generator, family=target_family)
                    target = held_out(name, seed, generator)
                    row["score"] = evaluate(directory, row, task, target)
                    rows.append(row)
        if args.action == "score":
            write(
                args.directory / f"{key}.json",
                {
                    "manifest": manifest_hash,
                    "cell": key,
                    "rows": rows,
                    "summary": summarize(rows, policies),
                },
            )
        print(key, args.action, flush=True)


if __name__ == "__main__":
    main()
