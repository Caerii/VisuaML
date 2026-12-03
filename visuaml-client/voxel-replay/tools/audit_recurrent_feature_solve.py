"""Refit only recurrent readouts to separate feature discovery from coefficient fitting."""

from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

import torch

from evaluate_recurrent_line_regions import teacher
from evaluate_recurrent_gate_learning import samples


def audit_model(row):
    family, seed = row["family"], row["seed"]
    weights = torch.tensor([[float(Fraction(x)) for x in line] for line in row["weights"]["gates"]],
                           dtype=torch.float64)
    known = weights.new_tensor([[1., .16, -.22, -.53]])
    draws = torch.Generator().manual_seed(seed+17001)
    train = samples(draws, 48).double()
    heldout = samples(draws, 2048).double()
    expected = teacher(heldout, family)

    def features(inputs, gate):
        affine = torch.cat((inputs, inputs.new_ones((len(inputs), 1))), 1)
        return torch.cat((affine, torch.relu(affine @ gate.T)), 1)

    results = {}
    for name, gate in (("affine", weights[:0]), ("frozen_default", weights), ("known_gate", known)):
        result = torch.linalg.lstsq(features(train, gate), teacher(train, family), driver="gelsd")
        inferred = features(heldout, gate) @ result.solution
        results[name] = {"rank": int(result.rank), "heldout_rmse": float((expected-inferred).square().mean().sqrt())}
    return {"family": family, "seed": seed, "width": row["width"], "fits": results}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    source = args.source.read_bytes()
    rows = [audit_model(row) for row in json.loads(source)["learned"]]
    receipt = {"format": "visuaml-recurrent-feature-solve-v1", "rows": rows,
               "training_samples": 48, "source_sha256": sha256(source).hexdigest(),
               "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}
    args.output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
