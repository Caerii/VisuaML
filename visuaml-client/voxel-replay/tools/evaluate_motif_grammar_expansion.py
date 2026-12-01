"""Discover additive attention compositions from the residual of a failed fit."""

from argparse import ArgumentParser
from dataclasses import dataclass
from itertools import combinations, islice
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import torch

from evaluate_motif_architecture_search import (
    GRAMMAR,
    NOVEL,
    SOURCE,
    EvidenceFeatures,
    operations,
    oracle,
)

OUT = Path(__file__).resolve().parents[1] / "evidence" / "motif-grammar-expansion.json"
LOCAL = ("cube", "sine-offset-2", "tanh-offset-1", "channel-sine")
ATOMS = GRAMMAR + LOCAL
POSITIONS = {atom: i for i, atom in enumerate(ATOMS)}
PAIRS = np.asarray(tuple(combinations(range(len(ATOMS)), 2)))
FULL_FIT_BUDGET = 12
BEAM = 8
NOISES = (0.0, 0.015)
ATOL = 1e-9
POLICIES = ("shuffle", "marginal", "residual_one", "residual_beam", "joint_projection")


def name(index):
    atom = ATOMS[index]
    return atom if isinstance(atom, str) else atom.key


def local_feature(atom, state):
    if atom == "cube":
        return state.pow(3)
    if atom == "sine-offset-2":
        return (2.1 * state.roll(2, dims=1)).sin()
    if atom == "tanh-offset-1":
        return (1.4 * state.roll(1, dims=1)).tanh()
    if atom == "channel-sine":
        return (1.7 * state.roll(1, dims=2)).sin()
    raise ValueError(atom)


def features(state, indices):
    shared = EvidenceFeatures(state)
    out = []
    for index in indices:
        atom = ATOMS[index]
        if isinstance(atom, str):
            value = local_feature(atom, state)
            out.append(torch.stack((value, state * value), dim=-1).numpy())
        else:
            out.append(shared.at(atom).numpy()[..., 1:])
    return out


def candidate_columns(state, indices):
    return np.concatenate(
        (state.numpy()[..., None], *features(state, indices)), axis=-1
    )


def scalar_reference(atom, weights, state):
    if not isinstance(atom, str):
        return oracle(atom, np.r_[0.0, weights], state)
    result = np.empty_like(state)
    for b, s in enumerate(state):
        length, width = s.shape
        for t, c in np.ndindex(s.shape):
            x = s[t, c]
            if atom == "cube":
                h = x**3
            elif atom == "sine-offset-2":
                h = np.sin(2.1 * s[(t - 2) % length, c])
            elif atom == "tanh-offset-1":
                h = np.tanh(1.4 * s[(t - 1) % length, c])
            elif atom == "channel-sine":
                h = np.sin(1.7 * s[t, (c - 1) % width])
            else:
                raise ValueError(atom)
            result[b, t, c] = (weights[0] + weights[1] * x) * h
    return result


@dataclass(frozen=True)
class Target:
    cohort: str
    indices: tuple[int, ...]
    weights: np.ndarray
    multiply: bool = False

    def run(self, state):
        proposed = [
            scalar_reference(ATOMS[i], w, state)
            for i, w in zip(self.indices, self.weights[1:].reshape(-1, 2), strict=True)
        ]
        contribution = (
            np.prod(proposed, axis=0) if self.multiply else np.sum(proposed, axis=0)
        )
        return self.weights[0] * state + contribution


def projected(value, basis):
    transposed = basis.swapaxes(-1, -2)
    return basis @ (transposed @ value)


def orthogonal_basis(columns):
    directions, singular, _ = np.linalg.svd(columns, full_matrices=False)
    return (
        directions
        * (singular > np.maximum(singular[..., :1], 1.0) * 1e-11)[..., None, :]
    )


@dataclass(frozen=True)
class Panel:
    baseline: np.ndarray
    unshared: np.ndarray
    atom_bases: np.ndarray

    @classmethod
    def build(cls, state):
        baseline = orthogonal_basis(state.numpy().reshape(-1, 1))
        design = np.stack(features(state, range(len(ATOMS)))).reshape(len(ATOMS), -1, 2)
        unshared = design - projected(design, baseline)
        return cls(baseline, unshared, orthogonal_basis(unshared))

    def screen(self, y):
        output = y.reshape(-1, 1)
        residual = output - projected(output, self.baseline)
        gains = np.square(self.atom_bases.swapaxes(-1, -2) @ residual).sum(
            axis=(-2, -1)
        )
        return residual, gains

    def pair_scores(self, residual, gains, parent):
        basis = self.atom_bases[parent]
        after_parent = residual - projected(residual, basis)
        partner_directions = orthogonal_basis(
            self.unshared - projected(self.unshared, basis)
        )
        gain = np.square(partner_directions.swapaxes(-1, -2) @ after_parent).sum(
            axis=(-2, -1)
        )
        return gains[parent] + gain

    def joint_scores(self, residual, pairs):
        """Project through four-column Gram matrices of the two branch bases."""
        count, rows, width = self.atom_bases.shape
        matrix = self.atom_bases.transpose(1, 0, 2).reshape(rows, count * width)
        gram = (matrix.T @ matrix).reshape(count, width, count, width)
        coordinates = (matrix.T @ residual).reshape(count, width)
        i, j = pairs.T
        upper = np.concatenate((gram[i, :, i, :], gram[i, :, j, :]), axis=-1)
        lower = np.concatenate((gram[j, :, i, :], gram[j, :, j, :]), axis=-1)
        eigenvalues, directions = np.linalg.eigh(
            np.concatenate((upper, lower), axis=-2)
        )
        cross = np.concatenate((coordinates[i], coordinates[j]), axis=-1)
        rotated = directions.swapaxes(-1, -2) @ cross[..., None]
        energy = np.zeros_like(eigenvalues)
        np.divide(
            rotated[..., 0] ** 2, eigenvalues, out=energy, where=eigenvalues > 1e-10
        )
        return energy.sum(axis=-1)


def least_squares_fit(design, values):
    columns = design.reshape(-1, design.shape[-1])
    return np.linalg.lstsq(columns, values.ravel(), rcond=1e-11)[0]


def prediction_error(design, coefficient, expected):
    return float(np.abs(design @ coefficient - expected).max())


def search(order, readouts, values):
    fit_state, validation = readouts
    fit_values, validation_values = values
    best = float("inf")
    fitted = 0
    for indices in order:
        fitted += 1
        coeff = least_squares_fit(fit_state[indices], fit_values)
        error = prediction_error(validation[indices], coeff, validation_values)
        best = min(best, error)
        if error < ATOL:
            return (indices, coeff), fitted, best
    return None, fitted, best


class Readouts:
    def __init__(self, state):
        self.baseline = state.numpy()[..., None]
        self.atoms = features(state, range(len(ATOMS)))

    def __getitem__(self, indices):
        return np.concatenate(
            (self.baseline, *(self.atoms[i] for i in indices)), axis=-1
        )


def verify(found, target, holdout, rollout):
    indices, coefficients = found
    size_error = prediction_error(
        candidate_columns(holdout, indices), coefficients, target.run(holdout.numpy())
    )
    expected = rollout.numpy()
    actual = rollout
    max_rollout = 0.0
    for _ in range(6):
        expected = target.run(expected)
        actual = torch.from_numpy(candidate_columns(actual, indices) @ coefficients)
        max_rollout = max(max_rollout, float(np.abs(actual.numpy() - expected).max()))
    assert max(max_rollout, size_error) < ATOL
    return {
        "atoms": [name(i) for i in indices],
        "canonical_match": indices == target.indices,
        "coefficient": coefficients.tolist(),
        "size_error": size_error,
        "rollout_error": max_rollout,
    }


def pairs_from_parents(panel, residual, gains, parents):
    scores = {}
    for parent in parents:
        ranking = panel.pair_scores(residual, gains, parent)
        for other, score in enumerate(ranking):
            if parent != other:
                key = tuple(sorted((int(parent), other)))
                scores[key] = max(scores.get(key, -np.inf), float(score))
    return tuple(sorted(scores, key=lambda key: (-scores[key], key)))


def evaluate_case(target, seed):
    rng = np.random.default_rng(seed)
    dims = ((3, 7, 5), (4, 9, 6), (3, 11, 7), (3, 13, 9), (2, 10, 8))
    observation, fit, validation, holdout, rollout = [
        torch.from_numpy(rng.uniform(-1.1, 1.1, size=shape)) for shape in dims
    ]
    noise = rng.uniform(-1.0, 1.0, size=dims[0])
    observed = target.run(observation.numpy())
    values = target.run(fit.numpy()), target.run(validation.numpy())
    panel = Panel.build(observation)
    readouts = (Readouts(fit), Readouts(validation))
    shuffled = rng.permutation(len(PAIRS))
    certificates = {}
    rows = []
    for noise_scale in NOISES:
        residual, gains = panel.screen(observed + noise_scale * noise)
        rank = np.argsort(-gains, kind="stable")
        singles = [(int(i),) for i in rank if i < len(GRAMMAR)]
        single, single_fits, former_error = search(singles, readouts, values)
        if single is not None:
            assert len(target.indices) == 1
            if single[0] not in certificates:
                certificates[single[0]] = verify(single, target, holdout, rollout)
            certificate = certificates[single[0]]
            rows.append(
                {
                    "noise": noise_scale,
                    "single_fits": single_fits,
                    "single": certificate,
                    "single_validation_error": former_error,
                    "arms": {},
                }
            )
            continue
        guesses = np.argsort(-gains[PAIRS].sum(axis=1), kind="stable")
        best = pairs_from_parents(panel, residual, gains, rank[:1])
        beam = pairs_from_parents(panel, residual, gains, rank[:BEAM])
        joint = np.argsort(-panel.joint_scores(residual, PAIRS), kind="stable")
        arms = {}
        for policy, order, screened in (
            ("shuffle", map(tuple, PAIRS[shuffled]), 0),
            ("marginal", map(tuple, PAIRS[guesses]), len(PAIRS)),
            ("residual_one", best, len(best)),
            ("residual_beam", beam, len(beam)),
            ("joint_projection", map(tuple, PAIRS[joint]), len(PAIRS)),
        ):
            selected, full_fits, error = search(
                islice(order, FULL_FIT_BUDGET), readouts, values
            )
            cert = None
            if selected is not None:
                if selected[0] not in certificates:
                    certificates[selected[0]] = verify(
                        selected, target, holdout, rollout
                    )
                cert = certificates[selected[0]]
            arms[policy] = {
                "full_fits": full_fits,
                "pairs_screened": screened,
                "minimum_validation_error": error,
                "verified": cert,
            }
        rows.append(
            {
                "noise": noise_scale,
                "single_fits": single_fits,
                "single": None,
                "single_validation_error": former_error,
                "top_single_atoms": [name(i) for i in rank[:BEAM]],
                "arms": arms,
            }
        )
    return {
        "seed": seed,
        "cohort": target.cohort,
        "target": [name(i) for i in target.indices],
        "target_weights": target.weights.tolist(),
        "results": rows,
    }


def make_target(cohort, ids, values, multiply=False):
    order = np.argsort(ids)
    indexed = tuple(int(ids[j]) for j in order)
    weights = np.r_[values[0], values[1:].reshape(-1, 2)[order].ravel()]
    return Target(cohort, indexed, weights, multiply)


def target_suite():
    rng = np.random.default_rng(720123)
    unseen = tuple(
        model for model in GRAMMAR if model not in SOURCE and model not in NOVEL
    )
    for index in rng.choice(len(unseen), 8, replace=False):
        yield make_target(
            "single", (POSITIONS[unseen[index]],), np.array([0.24, 0.25, -0.075])
        )
    for _ in range(14):
        i, j = rng.choice(len(unseen), 2, replace=False)
        yield make_target(
            "unseen_pair",
            (POSITIONS[unseen[i]], POSITIONS[unseen[j]]),
            np.array([0.18, 0.29, -0.07, 0.22, 0.055]) + rng.uniform(-0.025, 0.025, 5),
        )
    for atom in LOCAL:
        for index in rng.choice(len(unseen), 3, replace=False):
            yield make_target(
                "attention_local",
                (POSITIONS[unseen[index]], POSITIONS[atom]),
                np.array([0.20, 0.20, -0.04, 0.16, 0.025])
                + rng.uniform(-0.022, 0.022, 5),
            )
    similar = [
        (a, b) for a, b in combinations(unseen, 2) if a.signature[1:] == b.signature[1:]
    ]
    for k in rng.choice(len(similar), 12, replace=False):
        i, j = (POSITIONS[x] for x in similar[k])
        yield make_target(
            "cancellation",
            (i, j),
            np.array([0.2, 0.41, 0.12, -0.39, -0.115]) + rng.uniform(-0.011, 0.011, 5),
        )
    yield make_target(
        "prior_controls",
        (POSITIONS[SOURCE[0]], POSITIONS[SOURCE[5]]),
        np.array([0.23, 0.58 * 0.31, 0.58 * (-0.08), 0.42 * 0.31, 0.42 * (-0.08)]),
    )
    yield make_target(
        "prior_controls",
        (POSITIONS["sine-offset-2"], POSITIONS["cube"]),
        np.array([0.27, 0.22, 0.0, 0.08, 0.0]),
    )
    for i in range(3):
        a, b, c = rng.choice(len(unseen), 3, replace=False)
        indices = tuple(POSITIONS[unseen[k]] for k in (a, b, c))
        yield make_target(
            "outside", indices, np.array([0.24, 0.34, 0.08, 0.27, -0.16, 0.30, -0.10])
        )
        yield make_target(
            "outside",
            indices[:2],
            np.array([0.2, 0.45, -0.12, 0.38, 0.095]),
            multiply=True,
        )


def graph(indices):
    paths = []
    for i in indices:
        atom = ATOMS[i]
        operator = (atom,) if isinstance(atom, str) else operations(atom)
        paths.append({"branch": name(i), "operators": operator})
    return {
        "operation": "shared-state-plus-weighted-branches",
        "paths": paths,
        "shared_feature": "state",
        "branch_features": ("message", "state-times-message"),
    }


def test_frozen_library(library, attempted):
    """Search new systems after freezing the harvested topology list."""
    rng = np.random.default_rng(776103)
    available = np.asarray(sorted(set(map(tuple, PAIRS)) - attempted))
    trials = []
    for cohort, candidates in (("known_graph", library), ("new_graph", available)):
        for candidate in candidates[
            rng.choice(len(candidates), size=10, replace=False)
        ]:
            weights = np.array([0.19, 0.17, -0.07, -0.22, 0.12]) + rng.uniform(
                -0.03, 0.03, 5
            )
            target = make_target(cohort, candidate, weights)
            seed = int(rng.integers(200000, 1000000))
            draws = np.random.default_rng(seed)
            observation, fit, validation, holdout, rollout = (
                torch.from_numpy(draws.uniform(-0.9, 0.9, shape))
                for shape in (
                    (3, 10, 7),
                    (4, 12, 8),
                    (3, 14, 9),
                    (3, 17, 10),
                    (2, 15, 6),
                )
            )
            observed = target.run(observation.numpy())
            observed += 0.015 * draws.uniform(-1, 1, observed.shape)
            panel = Panel.build(observation)
            residual, _ = panel.screen(observed)
            readouts = Readouts(fit), Readouts(validation)
            values = target.run(fit.numpy()), target.run(validation.numpy())
            checks = {}
            for method, pairs in (("frozen_library", library), ("full_grammar", PAIRS)):
                rank = np.argsort(-panel.joint_scores(residual, pairs), kind="stable")
                order = map(tuple, pairs[rank[:4]])
                selected, attempts, error = search(order, readouts, values)
                evidence = (
                    None
                    if selected is None
                    else verify(selected, target, holdout, rollout)
                )
                checks[method] = {
                    "screened": len(pairs),
                    "full_fits": attempts,
                    "minimum_validation_error": error,
                    "verified": evidence,
                }
            trials.append(
                {
                    "cohort": cohort,
                    "target": [name(i) for i in target.indices],
                    "target_weights": weights.tolist(),
                    "seed": seed,
                    "arms": checks,
                }
            )
    return trials


def evaluate():
    cases = []
    targets = tuple(target_suite())
    for i, target in enumerate(targets):
        current = evaluate_case(target, 61021 + i * 97)
        if target.cohort == "outside":
            assert all(
                row["single"] is None
                and all(arm["verified"] is None for arm in row["arms"].values())
                for row in current["results"]
            )
        cases.append(current)
    admitted = {
        target.indices
        for target, row in zip(targets, cases, strict=True)
        if len(target.indices) == 2
        and row["results"][0]["arms"]
        and any(
            arm["verified"] and arm["verified"]["canonical_match"]
            for arm in row["results"][0]["arms"].values()
        )
    }
    return {
        "format": "visuaml-motif-grammar-expansion-v1",
        "base_atoms": len(ATOMS),
        "eligible_pairs": len(PAIRS),
        "pair_fit_budget": FULL_FIT_BUDGET,
        "beam_parents": BEAM,
        "cases": cases,
        "harvested_pairs": [graph(indices) for indices in sorted(admitted)],
        "reuse_pair_fit_budget": 4,
        "reuse_trials": test_frozen_library(
            np.asarray(sorted(admitted)), {t.indices for t in targets}
        ),
    }


def summarize(receipt):
    rows = {}
    for cohort in dict.fromkeys(case["cohort"] for case in receipt["cases"]):
        anchors = [c for c in receipt["cases"] if c["cohort"] == cohort]
        rows[cohort] = []
        for i, noise in enumerate(NOISES):
            cases = [c["results"][i] for c in anchors]
            report = {
                "noise": noise,
                "cases": len(cases),
                "single_accepted": sum(row["single"] is not None for row in cases),
                "arms": {},
            }
            for policy in POLICIES:
                trials = [row["arms"][policy] for row in cases if row["arms"]]
                if trials:
                    report["arms"][policy] = {
                        "verified": sum(r["verified"] is not None for r in trials),
                        "canonical": sum(
                            bool(r["verified"] and r["verified"]["canonical_match"])
                            for r in trials
                        ),
                        "median_pairs_fit": median(r["full_fits"] for r in trials),
                        "median_pairs_screened": median(
                            r["pairs_screened"] for r in trials
                        ),
                    }
            rows[cohort].append(report)
    return rows


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reload", action="store_true")
    mode.add_argument("--write", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    start = perf_counter_ns()
    receipt = evaluate()
    receipt["summary"] = summarize(receipt)
    encoded = json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(encoded, encoding="utf-8", newline="\n")
    if args.reload:
        assert json.loads(encoded) == json.loads(OUT.read_bytes())
        print("Reproduced all grammar expansion decisions and held-out trajectories.")
    print(json.dumps(receipt["summary"], indent=2))
    print(f"Elapsed seconds: {(perf_counter_ns() - start) / 1e9:.2f}")


if __name__ == "__main__":
    main()
