"""Measure interference and constrained reachability in a controlled memory."""
import argparse
import json
from pathlib import Path

import numpy as np

from fast_weight_math import multi_query_edit, protected_edit, update


def unit(rows):
    return rows / np.linalg.norm(rows, axis=-1, keepdims=True)


def run(seed):
    rng = np.random.default_rng(seed)
    dimension = 32
    trials = []
    for count in (4, 16, 32, 64):
        for collision in (0.0, 0.5, 0.9):
            for trial in range(16):
                direction = unit(rng.normal(size=(1, dimension)))
                keys = unit(rng.normal(size=(count, dimension)))
                keys = unit(np.sqrt(1 - collision) * keys + np.sqrt(collision) * direction)
                values = np.eye(count)
                for decay in (1.0, 0.98):
                    state = np.zeros((dimension, count))
                    for k, v in zip(keys, values):
                        state = update(state, k, v, decay, 1.0)
                    guesses = np.argmax(keys @ state, axis=1)
                    trials.append({
                        "associations": count, "collision": collision, "decay": decay, "trial": trial,
                        "retrieved": int(sum(guesses == np.arange(count))),
                        "early_retrieved": int(sum(guesses[:count // 2] == np.arange(count // 2))),
                        "mean_off_diagonal_cosine": float((np.sum(keys @ keys.T) - count) / (count * (count - 1))),
                    })
    reachability = []
    for guarded in (0, 4, 8, 16, 24, 31, 32):
        for trial in range(32):
            target = unit(rng.normal(size=(1, dimension)))[0]
            protect = unit(rng.normal(size=(guarded, dimension)))
            edit = protected_edit(target, np.ones(1), protect)
            reachability.append({
                "protected": guarded, "trial": trial, "feasible": edit.matrix is not None,
                "relative_free_address": edit.address_fraction,
                "norm": None if edit.matrix is None else float(np.linalg.norm(edit.matrix)),
            })
    # Same address, explicitly contradictory read constraints. Distinct truth
    # intervals need an additional address component to coexist.
    key = np.eye(2)[0]
    impossible, rank, residual = multi_query_edit(np.stack([key, key]), np.array([[0.0], [1.0]]))
    assert impossible is None and rank == 1
    distinct, _, _ = multi_query_edit(np.eye(2), np.array([[0.0], [1.0]]))
    state = update(update(np.zeros((2, 1)), key, np.ones(1), 1.0, 1.0), key, np.zeros(1), 1.0, 1.0)
    return {
        "seed": seed, "key_dimension": dimension, "trials": trials, "reachability": reachability,
        "repeated_key_read_after_overwrite": float((key @ state)[0]),
        "contradictory_constraints_residual": residual, "separate_key_readouts": distinct.tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=11941)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.seed), indent=2, allow_nan=False) + "\n", encoding="utf-8")
