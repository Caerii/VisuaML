"""Discover three-branch and factorable multiplicative transformer motifs."""

from argparse import ArgumentParser
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_motif_grammar_expansion import (
    ATOMS,
    PAIRS,
    ATOL,
    Panel,
    candidate_columns,
    features,
    least_squares_fit,
    make_target,
    name,
    orthogonal_basis,
    projected,
    scalar_reference,
    target_suite,
)
from evaluate_motif_architecture_search import NOVEL, SOURCE

OUT = Path(__file__).resolve().parents[1] / "evidence" / "motif-coupled-grammar.json"
NOISE = 0.015
LIMIT = 8
NEW_PANEL_BUDGET = 4
PARENTS = 24
TRIPLE_BATCH = 8192
ALL_TRIPLES = np.asarray(tuple(combinations(range(len(ATOMS)), 3)), dtype=np.int16)


@dataclass(frozen=True)
class ProductTarget:
    indices: tuple[int, int]
    state_weight: float
    coefficients: np.ndarray
    gates: tuple[tuple[float, float], tuple[float, float]] | None = None

    def run(self, x):
        a, b = (scalar_reference(ATOMS[i], (1.0, 0.0), x) for i in self.indices)
        p = np.polynomial.polynomial.polyval(x, self.coefficients)
        return self.state_weight * x + a * b * p


def to_product(target):
    g, h = target.weights[1:].reshape(2, 2)
    return ProductTarget(
        target.indices, target.weights[0], np.convolve(g, h), tuple(map(tuple, (g, h)))
    )


def product_design(state, indices):
    a, b = candidate_columns(state, indices)[..., (1, 3)].transpose(3, 0, 1, 2)
    x = state.numpy()
    pair = a * b
    return np.stack((x, pair, x * pair, x * x * pair), axis=-1)


def factor(weights):
    """Extract two real affine factors, up to swap and reciprocal scaling."""
    constant, slope, quadratic = map(float, weights)
    size = max(abs(constant), abs(slope), abs(quadratic))
    tolerance = max(size, 1e-14) * 1e-10
    if abs(quadratic) <= tolerance:
        return ((constant, slope), (1.0, 0.0))
    discriminant = slope * slope - 4 * constant * quadratic
    rounding = 1e-10 * size**2
    if discriminant < -rounding:
        return None
    if abs(discriminant) <= rounding:
        discriminant = 0.0
    sign = 1.0 if slope >= 0 else -1.0
    linear = -0.5 * (slope + sign * np.sqrt(max(discriminant, 0.0)))
    first = linear / quadratic
    second = constant / linear if linear != 0 else first
    return ((-quadratic * first, quadratic), (-second, 1.0))


@dataclass(frozen=True)
class Screen:
    panel: Panel
    product_bases: np.ndarray
    gram: np.ndarray

    @classmethod
    def build(cls, x):
        panel = Panel.build(x)
        # Remove the shared residual term after building the product features
        # from the unprojected messages.
        state = x.numpy().ravel()
        messages = np.stack([f[..., 0].ravel() for f in features(x, range(len(ATOMS)))])
        a, b = PAIRS.T
        paired = messages[a] * messages[b]
        columns = paired[..., None] * np.stack(
            (np.ones_like(state), state, state * state), axis=1
        )
        product_bases = orthogonal_basis(columns - projected(columns, panel.baseline))
        matrix = panel.atom_bases.transpose(1, 0, 2).reshape(len(state), -1)
        gram = matrix.T @ matrix
        return cls(panel, product_bases, gram)

    def additive_scores(self, coordinates, groups):
        columns = (2 * groups[..., None] + np.arange(2)).reshape(len(groups), -1)
        block = self.gram[columns[:, :, None], columns[:, None, :]]
        eigenvalues, modes = np.linalg.eigh(block)
        overlaps = modes.swapaxes(-1, -2) @ coordinates.ravel()[columns, None]
        contribution = np.zeros_like(eigenvalues)
        np.divide(
            overlaps[..., 0] ** 2,
            eigenvalues,
            where=eigenvalues > 1e-10,
            out=contribution,
        )
        return contribution.sum(axis=1)

    def rank(self, values, exhaustive=False):
        residual, _ = self.panel.screen(values)
        coordinates = self.panel.atom_bases.swapaxes(-1, -2) @ residual
        leading = self.additive_scores(coordinates, PAIRS)
        pairs = PAIRS[np.argsort(-leading, kind="stable")[:PARENTS]]
        triples = np.asarray(
            sorted(
                {
                    tuple(sorted((int(a), int(b), c)))
                    for a, b in pairs
                    for c in range(len(ATOMS))
                    if c != a and c != b
                }
            )
        )
        if exhaustive:
            triples = ALL_TRIPLES
        triple_scores = np.concatenate(
            [
                self.additive_scores(coordinates, triples[i : i + TRIPLE_BATCH])
                for i in range(0, len(triples), TRIPLE_BATCH)
            ]
        )
        product_scores = np.sum(
            (self.product_bases.swapaxes(-1, -2) @ residual) ** 2, axis=(1, 2)
        )
        return {
            "additive": (triples, triple_scores),
            "product": (PAIRS, product_scores),
        }


def evaluate_candidate(mode, indices, state, values, validation, expected):
    builder = product_design if mode == "product" else candidate_columns
    coefficient = least_squares_fit(builder(state, indices), values)
    error = float(np.max(np.abs(builder(validation, indices) @ coefficient - expected)))
    return coefficient, error


def accept(mode, indices, coefficient, target, holdout, rollout):
    builder = product_design if mode == "product" else candidate_columns
    if mode == "product":
        assert isinstance(target, ProductTarget)
        gates = factor(coefficient[1:])
        if gates is not None:
            np.testing.assert_allclose(
                np.convolve(*gates), coefficient[1:], atol=2e-9, rtol=0.0
            )
        gate_kind = (
            "real-affine-product" if gates is not None else "irreducible-real-quadratic"
        )
    else:
        gates, gate_kind = None, None
    error = float(
        np.max(
            np.abs(
                builder(holdout, indices) @ coefficient - target.run(holdout.numpy())
            )
        )
    )
    actual, reference = rollout, rollout.numpy()
    worst = 0.0
    for _ in range(6):
        actual = torch.from_numpy(builder(actual, indices) @ coefficient)
        reference = target.run(reference)
        worst = max(worst, float(np.max(np.abs(actual.numpy() - reference))))
    assert max(worst, error) < ATOL
    return {
        "mode": mode,
        "atoms": [name(i) for i in indices],
        "canonical_match": tuple(indices) == target.indices,
        "fit": coefficient.tolist(),
        "gate_kind": gate_kind,
        "factors": gates,
        "shape_error": error,
        "rollout_error": worst,
    }


def gate_orientation(target, picked, holdout, noise):
    """Keep the messages fixed and vary the gate inputs independently."""
    x = holdout.numpy()
    first, second = picked["factors"]
    m, n = (scalar_reference(ATOMS[i], (1.0, 0.0), x) for i in target.indices)
    coord = np.unravel_index(np.argmax(np.abs(m * n)), x.shape)
    message_product = (m * n)[coord]

    def prediction(pair, u, v, state_weight):
        left, right = pair
        return state_weight * x[coord] + message_product * (left[0] + left[1] * u) * (
            right[0] + right[1] * v
        )

    u, v = 0.9, -0.9
    reference = prediction(target.gates, u, v, target.state_weight)
    alternatives = [
        prediction(pair, u, v, picked["fit"][0])
        for pair in ((first, second), (second, first))
    ]
    separation = abs(alternatives[0] - alternatives[1])
    exact = int(np.argmin(np.abs(np.asarray(alternatives) - reference)))
    assert abs(alternatives[exact] - reference) < ATOL
    noisy = int(np.argmin(np.abs(np.asarray(alternatives) - reference - noise)))
    chosen = (first, second) if noisy == 0 else (second, first)
    check = abs(
        prediction(chosen, -0.45, 0.30, picked["fit"][0])
        - prediction(target.gates, -0.45, 0.30, target.state_weight)
    )
    guaranteed = separation > 2 * NOISE + 2 * ATOL
    tie = separation <= 2 * ATOL
    if guaranteed or tie:
        assert check < ATOL
    return {
        "gate_inputs": [u, v],
        "selected_factor_order": [noisy, 1 - noisy],
        "separation": float(separation),
        "guaranteed_at_declared_noise": bool(guaranteed),
        "held_out_assignment_error": float(check),
        "intrinsic_tie": bool(tie),
    }


def fit_ranked(rank, target, arrays, budget=LIMIT):
    state, validation, holdout, rollout = arrays
    y, expected = (target.run(a.numpy()) for a in arrays[:2])
    max_fits = 0
    for max_fits, (mode, indices) in enumerate(rank[:budget], 1):
        fit, error = evaluate_candidate(mode, indices, state, y, validation, expected)
        if error < ATOL:
            return accept(mode, indices, fit, target, holdout, rollout), max_fits
    return None, max_fits


def ranked_pairs(ranked):
    candidates = []
    for mode, (groups, scores) in ranked.items():
        order = np.argsort(-scores, kind="stable")[:LIMIT]
        candidates.extend((float(scores[k]), mode, tuple(groups[k])) for k in order)
    candidates.sort(key=lambda row: -row[0])
    return [(mode, indices) for _, mode, indices in candidates]


def suite():
    for target in target_suite():
        if target.cohort == "outside":
            yield (
                "old_product" if target.multiply else "old_triple",
                to_product(target) if target.multiply else target,
            )
    source = set(SOURCE + NOVEL)
    unseen = [i for i, a in enumerate(ATOMS) if a not in source]
    rng = np.random.default_rng(201605)
    for _ in range(12):
        ids = rng.choice(unseen, 2, replace=False)
        weights = np.r_[
            0.19, np.array([0.24, -0.29, -0.35, -0.17]) + rng.uniform(-0.07, 0.07, 4)
        ]
        yield (
            "new_product",
            to_product(make_target("product", ids, weights, multiply=True)),
        )
    for _ in range(10):
        ids = rng.choice(unseen, 3, replace=False)
        weights = np.r_[
            0.22,
            np.array([0.15, 0.05, 0.22, -0.09, -0.29, 0.08])
            + rng.uniform(-0.04, 0.04, 6),
        ]
        yield "new_triple", make_target("triple", ids, weights)
    for cohort, tilt in (
        ("proportional_gates", 0.0),
        ("near_proportional_gates", 0.004),
    ):
        for _ in range(3):
            ids = rng.choice(unseen, 2, replace=False)
            weights = np.array([0.19, 0.40, 0.62, -0.48, -0.744 + tilt])
            yield (
                cohort,
                to_product(make_target("product", ids, weights, multiply=True)),
            )
    for _ in range(4):
        ids = tuple(sorted(int(k) for k in rng.choice(unseen, 2, replace=False)))
        yield "irreducible", ProductTarget(ids, 0.18, np.array([0.16, 0.025, 0.24]))
    for _ in range(4):
        ids = tuple(sorted(int(k) for k in rng.choice(unseen, 2, replace=False)))
        yield (
            "outside",
            ProductTarget(ids, 0.18, np.array([0.16, 0.025, 0.24, 0.33])),
        )


def evaluate():
    sizes = ((3, 7, 5), (3, 11, 7))
    state_panels = [
        torch.from_numpy(np.random.default_rng(7581 + i).uniform(-1.2, 1.2, shape))
        for i, shape in enumerate(sizes)
    ]
    screens = [Screen.build(state) for state in state_panels]
    cases = []
    for i, (cohort, target) in enumerate(suite()):
        seed = 45791 + i * 97
        rng = np.random.default_rng(seed)
        data = tuple(
            torch.from_numpy(rng.uniform(-1.2, 1.2, size))
            for size in ((3, 9, 6), (4, 12, 8), (3, 16, 10), (2, 13, 9))
        )
        panel_id = i % len(screens)
        probe, panel = state_panels[panel_id], screens[panel_id]
        alternate_id = 1 - panel_id
        alternate = state_panels[alternate_id]
        clean = target.run(probe.numpy())
        eps = NOISE * rng.uniform(-1.0, 1.0, clean.shape)
        orientation_noise = rng.uniform(-NOISE, NOISE)
        runs = []
        for scale in (0.0, 1.0):
            ranked = panel.rank(clean + scale * eps)
            guesses = ranked_pairs(ranked)
            picked, fits = fit_ranked(guesses, target, data)
            primary = picked
            alternate_used = global_search = False
            if picked is None:
                alternate_used = True
                extra_clean = target.run(alternate.numpy())
                extra_rng = np.random.default_rng(seed + 273)
                extra_noisy = extra_clean + scale * NOISE * extra_rng.uniform(
                    -1, 1, extra_clean.shape
                )
                seen = set(guesses[:fits])
                new_order = [
                    candidate
                    for candidate in ranked_pairs(
                        screens[alternate_id].rank(extra_noisy)
                    )
                    if candidate not in seen
                ]
                picked, extra = fit_ranked(new_order, target, data, NEW_PANEL_BUDGET)
                seen.update(new_order[:extra])
                fits += extra
                if picked is None:
                    global_search = True
                    wider = ranked_pairs(
                        panel.rank(clean + scale * eps, exhaustive=True)
                    )
                    picked, extra = fit_ranked(
                        [candidate for candidate in wider if candidate not in seen],
                        target,
                        data,
                        LIMIT - NEW_PANEL_BUDGET,
                    )
                    fits += extra
            if cohort == "outside":
                assert picked is None
            orientation = None
            if (
                picked is not None
                and picked["canonical_match"]
                and isinstance(target, ProductTarget)
            ):
                if target.gates is not None:
                    assert picked["gate_kind"] == "real-affine-product"
                    orientation = gate_orientation(
                        target, picked, data[2], orientation_noise
                    )
                else:
                    assert picked["gate_kind"] == "irreducible-real-quadratic"
            runs.append(
                {
                    "noise": scale * NOISE,
                    "screened_triples": len(ranked["additive"][0]),
                    "primary": primary is not None,
                    "alternate_probe_used": alternate_used,
                    "global_rescue": global_search,
                    "fits": fits,
                    "accepted": picked,
                    "gate_orientation": orientation,
                }
            )
        truth = {"branches": [name(i) for i in target.indices]}
        if isinstance(target, ProductTarget):
            truth.update(
                state_weight=target.state_weight,
                polynomial=target.coefficients.tolist(),
                gates=target.gates,
            )
        else:
            truth["readout"] = target.weights.tolist()
        cases.append({"cohort": cohort, "seed": seed, "truth": truth, "runs": runs})
    return {
        "format": "visuaml-motif-coupled-grammar-v1",
        "pair_space": len(PAIRS),
        "triple_space": len(ALL_TRIPLES),
        "ranked_pair_parents": PARENTS,
        "primary_full_fit_budget": LIMIT,
        "rescue_additional_full_fit_budget": LIMIT,
        "alternate_panel_fits": NEW_PANEL_BUDGET,
        "cases": cases,
    }


def summary(receipt):
    out = {}
    for case in receipt["cases"]:
        counts = out.setdefault(
            case["cohort"],
            [
                dict(
                    total=0,
                    found=0,
                    primary=0,
                    factored=0,
                    clear_assignment=0,
                    assigned=0,
                    intrinsic_tie=0,
                )
                for _ in range(2)
            ],
        )
        for row, count in zip(case["runs"], counts, strict=True):
            accepted = row["accepted"]
            count["total"] += 1
            count["found"] += bool(accepted and accepted["canonical_match"])
            count["primary"] += row["primary"]
            count["factored"] += bool(
                accepted and accepted["gate_kind"] == "real-affine-product"
            )
            if row["gate_orientation"] is not None:
                count["clear_assignment"] += row["gate_orientation"][
                    "guaranteed_at_declared_noise"
                ]
                count["intrinsic_tie"] += row["gate_orientation"]["intrinsic_tie"]
                count["assigned"] += (
                    not row["gate_orientation"]["intrinsic_tie"]
                    and row["gate_orientation"]["held_out_assignment_error"] < ATOL
                )
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    receipt = evaluate()
    receipt["summary"] = summary(receipt)
    encoded = json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(encoded, encoding="utf-8", newline="\n")
    if args.reload:
        assert json.loads(encoded) == json.loads(OUT.read_bytes())
        print("Reproduced composition, rejection, and independent gate probes.")
    print(json.dumps(receipt["summary"], indent=2))


if __name__ == "__main__":
    main()
