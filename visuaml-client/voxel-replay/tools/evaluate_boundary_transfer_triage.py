"""Choose transfer, destination discovery, or scratch on new systems at equal budget."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

import numpy as np

import evaluate_adaptive_boundary_transfer as adaptive
import evaluate_recurrent_boundary_transfer as fixed


SEEDS = (701, 739, 773, 821, 853, 887)
DESTINATION_SHARE = .72
INCOMPATIBLE = .55


def choose(evidence):
    if evidence["reuse"]:
        return "transferred"
    if evidence["concentration"] >= DESTINATION_SHARE and evidence["alignment"] <= INCOMPATIBLE:
        return "spectral_only"
    return "scratch"


def run(prior):
    learned = json.loads(prior)["source"]
    source = fixed.unit(fixed.CHART.T @ np.asarray(learned["axis"]))
    rows = []
    for distribution in ("iid", "correlated"):
        for family in fixed.REGIMES:
            for order in (1, 2):
                for seed in SEEDS:
                    for budget in fixed.BUDGETS:
                        with np.errstate(over="ignore", invalid="ignore"):
                            row = adaptive.trial(family, order, seed, budget, source, distribution)
                        for result in row["arms"].values():
                            errors = result["rollout_rmse"]
                            result["diverged_schedules"] = sum(not isfinite(error) for error in errors)
                            result["rollout_rmse"] = [error if isfinite(error) else None for error in errors]
                        arm = choose(row["router"])
                        measured = row["arms"][arm]
                        # Spectral search already includes the moment's cost.
                        overhead = 0. if arm == "spectral_only" else row["decision_seconds"]
                        row["arms"]["triage"] = {**measured, "chosen": arm, "seconds": measured["seconds"]+overhead}
                        rows.append(row)
            print(distribution, family, len(rows), flush=True)
    return {"format": "visuaml-boundary-transfer-triage-v1", "incompatible_alignment": INCOMPATIBLE,
            "destination_concentration": DESTINATION_SHARE, "source_sha256": sha256(prior).hexdigest(),
            "adaptive_runner_sha256": sha256(Path(adaptive.__file__).read_bytes()).hexdigest(),
            "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "rows": rows}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.source.read_bytes()), indent=2, allow_nan=False) + "\n",
                           encoding="utf-8", newline="\n")
