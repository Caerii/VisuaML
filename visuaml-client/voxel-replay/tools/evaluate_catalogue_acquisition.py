"""Measure acquisition budgets after freezing and querying a source motif subset."""

from argparse import ArgumentParser
import json

import torch

from evaluate_verified_proposals import (
    OUT as PROPOSAL,
    PIN,
    assess,
    fixture,
    source_motifs,
    train,
)
from motif_index import (
    REFINEMENT_REPAIR_SIGNATURE,
    TYPED_WORKFLOW_SIGNATURE,
    MotifIndex,
    load_catalog,
)

OUT = PROPOSAL.with_name("local-catalogue-acquisition.json")
BUDGETS = (192, 768, 1536)
SEEDS = (4157, 7933)


def source_view():
    hashes = source_motifs()
    permitted = {
        "local-continual-typed-workflow:gpt2",
        "local-continual-typed-workflow:qwen",
        "local-refinement-repair:gpt2",
        "local-refinement-repair:qwen",
    }
    index = MotifIndex([r for r in load_catalog() if r.key in permitted])
    typed = index.find(
        signature=TYPED_WORKFLOW_SIGNATURE, operation="typed-schedule-search"
    )
    repair = index.find(
        signature=REFINEMENT_REPAIR_SIGNATURE, operation="selective-repair"
    )
    assert len(typed) == len(repair) == 2
    return {
        "commit": PIN,
        "files": hashes,
        "index": index.fingerprint(),
        "typed": [r.key for r in typed],
        "repair": [r.key for r in repair],
    }


def passes(row):
    return (
        10 * row["valid_proposals"] >= row["rows"]
        and 100 * row["genuine_authorized"] >= 95 * row["genuine"]
        and row["protected_authorized"] == 0
    )


def evaluate():
    source = source_view()
    selectors = {"empty": "dense", "retrieved": "scoped", "irrelevant": "irrelevant"}
    results = {}
    for seed in SEEDS:
        target = fixture(seed + 10000, 192, True)
        groups = {name: {} for name in selectors}
        for budget in BUDGETS:
            acquired = fixture(seed, budget, False)
            for name, arm in selectors.items():
                model, _ = train(seed, arm, acquired)
                _, record, _ = assess(model, target)
                groups[name][str(budget)] = record | {
                    "passed": passes(record),
                    "updates": 320,
                }
        results[str(seed)] = groups
        print(
            seed,
            {
                k: [r["valid_proposals"] for r in arm.values()]
                for k, arm in groups.items()
            },
            flush=True,
        )
    return {
        "format": "visuaml-catalogue-acquisition-v1",
        "source": source,
        "budgets": BUDGETS,
        "results": results,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    data = json.dumps(evaluate(), indent=2, allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(data, encoding="utf-8", newline="\n")
    if args.reload:
        assert OUT.read_bytes() == data.encode()
        print("Reproduced all acquisition budgets and source motif selections.")


if __name__ == "__main__":
    main()
