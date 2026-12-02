"""Stress multi-association edits with declared guard, rank and norm constraints."""
import argparse
import json
from pathlib import Path

import numpy as np

from fast_weight_math import multi_query_edit
from fast_weight_output_solver import address_basis


def normalize(rows):
    return rows / np.maximum(np.linalg.norm(rows, axis=-1, keepdims=True), 1e-30)


def design(rng, count, protected, collision, width):
    guards = normalize(rng.normal(size=(protected, width)))
    independent = normalize(rng.normal(size=(count, width)))
    if protected:
        dependent = guards[np.arange(count) % protected]
        targets = normalize(np.sqrt(1 - collision) * independent + np.sqrt(collision) * dependent)
    else:
        targets = independent
    desired = normalize(rng.normal(size=(count, 8)))
    return targets, guards, desired



def stacked_heads(rng):
    """Sweep addressability when the output sums independent protected heads."""
    head_counts, ranks = (1, 2, 4), (1, 2)
    rows = []
    for trial in range(24):
        for tasks, guards, collision in ((2, 4, 0.), (4, 6, 0.), (4, 6, .9), (4, 8, .9)):
            draws = [design(rng, tasks, guards, collision, 8) for _ in range(max(head_counts))]
            desired = draws[0][2]
            for rank in ranks:
                bases = [address_basis(keys, protected, rank)[0] for keys, protected, _ in draws]
                for count in head_counts:
                    design_matrix = np.concatenate([keys @ basis for (keys, _, _), basis in zip(draws[:count], bases)], axis=1)
                    # Unit aggregate scale keeps adding heads from winning
                    # merely by increasing the downstream output gain.
                    design_matrix /= np.sqrt(count)
                    spectrum = np.linalg.svd(design_matrix, compute_uv=False)
                    coefficient, projected_rank, residual = multi_query_edit(design_matrix, desired)
                    norm = np.linalg.norm(coefficient) if coefficient is not None else None
                    if coefficient is None:
                        coefficient = np.linalg.lstsq(design_matrix, desired, rcond=1e-9)[0]
                    norm_for_cap = float(np.linalg.norm(coefficient))
                    for budget in (1., 4., 16.):
                        capped = coefficient * min(1., budget / max(norm_for_cap, 1e-30))
                        actual, drift = np.zeros_like(desired), []
                        for i, ((keys, protection, _), basis) in enumerate(zip(draws[:count], bases)):
                            matrix = basis @ capped[i * rank:(i + 1) * rank]
                            actual += keys @ matrix / np.sqrt(count)
                            drift.append(np.linalg.norm(protection @ matrix))
                        rows.append({
                            "trial": trial, "associations": tasks, "guards_per_head": guards,
                            "collision": collision, "heads": count, "rank_per_head": rank, "budget": budget,
                            "projected_rank": projected_rank, "singular_values": spectrum.tolist(),
                            "minimum_norm": float(norm) if norm is not None else None,
                            "unbudgeted_residual": residual, "target_error": float(np.linalg.norm(actual - desired)),
                            "largest_guard_error": float(max(drift)),
                            "independent_check_error": float(np.linalg.norm(actual - design_matrix @ capped)),
                        })
    return rows


def run(seed):
    rng = np.random.default_rng(seed)
    rows = []
    for count in (1, 2, 4):
        for guard_count in (2, 8, 14, 16):
            for collision in (0.0, 0.9):
                for sample in range(16):
                    keys, guards, desired = design(rng, count, guard_count, collision, 16)
                    for rank in sorted({1, count}):
                        basis, geometry = address_basis(keys, guards, rank)
                        projected = keys @ basis
                        coeff, solved_rank, residual = multi_query_edit(projected, desired)
                        if coeff is None:
                            delta = basis @ np.linalg.lstsq(projected, desired, rcond=1e-7)[0] if geometry["edit_rank"] else np.zeros((16, 8))
                        else:
                            delta = basis @ coeff
                        raw_norm = float(np.linalg.norm(delta))
                        for budget in (1.0, 4.0, 16.0):
                            applied = delta * min(1.0, budget / max(raw_norm, 1e-30))
                            rows.append({
                                "associations": count, "guards": guard_count, "collision": collision,
                                "trial": sample, "rank_cap": rank, "budget": budget, "rank": solved_rank,
                                "feasible_without_cap": coeff is not None, "minimum_norm": raw_norm if coeff is not None else None,
                                "irreducible_residual": residual, "target_error": float(np.linalg.norm(keys @ applied - desired)),
                                "protected_error": float(np.linalg.norm(guards @ applied)),
                                "min_free_address": min(geometry["free_address_fractions"]),
                                "smallest_retained_singular": geometry["singular_values"][geometry["edit_rank"]-1]
                                if geometry["edit_rank"] else None,
                            })
    key = np.array([[1.0, 0.0]])
    _, _, conflict = multi_query_edit(np.concatenate([key, key]), np.array([[1.0], [-1.0]]))
    return {"seed": seed, "conflicting_repeated_key_residual": conflict,
            "rows": rows, "stacked_heads": stacked_heads(np.random.default_rng(seed + 1))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=70213)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.seed), indent=2, allow_nan=False) + "\n", encoding="utf8")
