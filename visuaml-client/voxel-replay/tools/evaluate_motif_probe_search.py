"""Test whether small intervention responses improve held-out attention search."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from itertools import islice
import json
from statistics import median
from time import perf_counter_ns

import numpy as np
import torch

from evaluate_motif_architecture_search import (
    FIT_BUDGET,
    GRAMMAR,
    NOVEL,
    OUT as SEARCH_RECEIPT,
    TOLERANCE,
    Architecture,
    EvidenceFeatures,
    observe,
    oracle,
    ranked_order,
    search,
    verify,
)

OUT = SEARCH_RECEIPT.with_name("motif-probe-search.json")
NOISES = (0.0, 0.001, 0.01, 0.03)
PROBE_SHAPES = ((7, 5), (11, 7))
ARMS = (
    "uniform",
    "library",
    "passive",
    "intervention",
    "observer_relation",
    "intervention_then_library",
)


@dataclass(frozen=True)
class Panel:
    """Three inputs and the output rows read from each pairwise difference."""

    inputs: np.ndarray
    observed: np.ndarray
    basis: np.ndarray
    ranks: np.ndarray
    message_changes: np.ndarray

    def contrasts(self, outputs):
        rows = np.arange(2)[:, None]
        return outputs[1:][rows, self.observed] - outputs[0][self.observed]

    def scores(self, responses):
        target = responses.ravel()
        coordinates = self.basis.transpose(0, 2, 1) @ target
        remainder = target - (self.basis @ coordinates[..., None]).squeeze(-1)
        return np.linalg.norm(remainder, axis=1) / np.sqrt(target.size)


@dataclass(frozen=True)
class ObserverRelations:
    """One independently scaled aggregate response per shared observer coordinate."""

    left_rows: np.ndarray
    right_rows: np.ndarray
    normals: np.ndarray
    no_response: np.ndarray

    @classmethod
    def from_panel(cls, panel):
        left, right = panel.observed
        common = np.intersect1d(left, right, assume_unique=True)
        i, j = np.searchsorted(left, common), np.searchsorted(right, common)
        first, second = panel.message_changes[:, 0, i], panel.message_changes[:, 1, j]
        lengths = np.hypot(first, second)
        has_response = lengths != 0
        normals = np.stack((second, -first), axis=-1)
        np.divide(
            normals, lengths[..., None], out=normals, where=has_response[..., None]
        )
        return cls(i, j, normals, ~has_response)

    def scores(self, response):
        first, second = response[0, self.left_rows], response[1, self.right_rows]
        mismatch = self.normals[..., 0] * first + self.normals[..., 1] * second
        zero_penalty = self.no_response * (first**2 + second**2)
        # Same denominator as the shared-fit score. Constraints on discarded
        # rows have been relaxed, so this remains a lower bound on that score.
        return np.sqrt((mismatch**2 + zero_penalty).sum(axis=(1, 2)) / response.size)


def build_panel(shape, *, intervene):
    length, width = shape
    rng = np.random.default_rng(86013 + length * 97 + width)
    inputs = rng.uniform(-1.0, 1.0, size=(3, length, width))
    changed = np.array([length // 3, 2 * length // 3])
    rows = np.array([np.delete(np.arange(length), i) for i in changed])
    if intervene:
        independent = inputs[1:].copy()
        inputs[1:] = inputs[0]
        inputs[1 + np.arange(2), changed] = independent[np.arange(2), changed]
    inputs.setflags(write=False)
    cached = EvidenceFeatures(torch.tensor(inputs))
    # The same selected rows are used for passive and interventional panels.
    query = np.arange(2)[:, None]
    designs = np.stack(
        [
            (f[1:][query, rows] - f[0][rows]).reshape(-1, 3)
            for architecture in GRAMMAR
            for f in (cached.at(architecture).numpy(),)
        ]
    )
    message_changes = designs[:, :, 1].reshape(len(GRAMMAR), 2, length - 1, width)
    if intervene:
        assert not np.count_nonzero(designs[:, :, 0])
        designs = designs[:, :, 1:]
    u, singular, _ = np.linalg.svd(designs, full_matrices=False)
    tolerance = np.maximum(singular[:, :1], 1.0) * 1e-12
    nonzero = singular > tolerance
    return Panel(
        inputs, rows, u * nonzero[:, None, :], nonzero.sum(axis=1), message_changes
    )


def library_order():
    receipt = json.loads(SEARCH_RECEIPT.read_bytes())
    counts = Counter(Architecture(*row["motif"]) for row in receipt["source"])
    return ranked_order(counts), set(counts)


def evaluate_case(expected, cohort, seed, shape, panels, prior, grammar_positions):
    coefficient, observations, labels = observe(expected, seed, shifted_size=True)
    perturbation = np.random.default_rng(seed + 913).uniform(
        -1.0, 1.0, size=(3, *shape)
    )
    normal = np.random.default_rng(seed + 319).permutation(len(GRAMMAR))
    order_fixed = {"uniform": tuple(GRAMMAR[i] for i in normal), "library": prior}
    passive, intervention, witness = panels
    clean = [
        oracle(expected, coefficient, panel.inputs) for panel in (passive, intervention)
    ]
    truth = grammar_positions.get(expected)
    rows = []
    for noise in NOISES:
        # Reuse the identical noise draw for both policies and scale it by amplitude.
        cutoff = 2 * noise + 1e-10
        start = perf_counter_ns()
        passive_scores = passive.scores(
            passive.contrasts(clean[0] + noise * perturbation)
        )
        passive_order = np.argsort(passive_scores, kind="stable")
        passive_ns = perf_counter_ns() - start
        start = perf_counter_ns()
        response = intervention.contrasts(clean[1] + noise * perturbation)
        scores = intervention.scores(response)
        viable = scores <= cutoff
        score_order = np.argsort(scores, kind="stable")
        intervention_ns = perf_counter_ns() - start
        start = perf_counter_ns()
        interval_order = sorted(
            prior, key=lambda arch: not viable[grammar_positions[arch]]
        )
        prior_sort_ns = perf_counter_ns() - start
        start = perf_counter_ns()
        witness_scores = witness.scores(response)
        witness_order = np.argsort(witness_scores, kind="stable")
        witness_ns = perf_counter_ns() - start
        assert np.all(witness_scores <= scores + 1e-10)
        if truth is not None:
            assert viable[truth] and passive_scores[truth] <= cutoff
        orders = {
            **order_fixed,
            "passive": tuple(GRAMMAR[i] for i in passive_order),
            "intervention": tuple(GRAMMAR[i] for i in score_order),
            "observer_relation": tuple(GRAMMAR[i] for i in witness_order),
            "intervention_then_library": interval_order,
        }
        measured = {}
        for arm, order in orders.items():
            selected, found = search(islice(order, FIT_BUDGET), observations, labels)
            row = {
                "fits": found["attempts"],
                "selected": None,
                "search_ns": found["search_ns"],
            }
            if selected:
                assert selected[0] == expected
                size_error, rollout_error = verify(
                    selected, coefficient, expected, observations, labels
                )
                assert max(size_error, rollout_error) < TOLERANCE
                row.update(
                    selected=selected[0].signature,
                    out_of_size_max_error=size_error,
                    rollout_max_error=rollout_error,
                )
            measured[arm] = row
        rows.append(
            {
                "noise": noise,
                "cutoff": cutoff,
                "passive_compatible": int(np.count_nonzero(passive_scores <= cutoff)),
                "intervention_compatible": int(viable.sum()),
                "observer_relation_compatible": int(
                    np.count_nonzero(witness_scores <= cutoff)
                ),
                "true_passive_rms": None
                if truth is None
                else float(passive_scores[truth]),
                "true_intervention_rms": None
                if truth is None
                else float(scores[truth]),
                "passive_ranking_ns": passive_ns,
                "intervention_ranking_ns": intervention_ns,
                "prior_sort_ns": prior_sort_ns,
                "observer_relation_ranking_ns": witness_ns,
                "arms": measured,
            }
        )
    return {
        "cohort": cohort,
        "seed": seed,
        "shape": shape,
        "target": expected.signature if truth is not None else expected,
        "results": rows,
    }


def evaluate():
    prior, source = library_order()
    positions = {arch: i for i, arch in enumerate(GRAMMAR)}
    start = perf_counter_ns()
    panels = {}
    for shape in PROBE_SHAPES:
        active = build_panel(shape, intervene=True)
        panels[shape] = (
            build_panel(shape, intervene=False),
            active,
            ObserverRelations.from_panel(active),
        )
    cache_ns = perf_counter_ns() - start
    unseen = tuple(arch for arch in GRAMMAR if arch not in source and arch not in NOVEL)
    cases = []
    for cohort, systems in (
        ("new_composition", unseen),
        ("reuse", sorted(source)),
        ("outside_grammar", ("local_sine", "attention_blend") * 3),
    ):
        for expected in systems:
            seed = 107381 + len(cases) * 101
            shape = PROBE_SHAPES[len(cases) % len(PROBE_SHAPES)]
            cases.append(
                evaluate_case(
                    expected, cohort, seed, shape, panels[shape], prior, positions
                )
            )
    return {
        "format": "visuaml-motif-probe-search-v1",
        "candidate_count": len(GRAMMAR),
        "fit_budget": FIT_BUDGET,
        "target_queries_per_panel": 3,
        "cache_ns": cache_ns,
        "panel_ranks": {
            f"{length}x{width}": [
                dict(Counter(map(int, panel.ranks))) for panel in group[:2]
            ]
            for (length, width), group in panels.items()
        },
        "cases": cases,
    }


def summary(receipt):
    result = {}
    for cohort in ("new_composition", "reuse", "outside_grammar"):
        cases = [case for case in receipt["cases"] if case["cohort"] == cohort]
        result[cohort] = []
        for i, noise in enumerate(NOISES):
            rows = [case["results"][i] for case in cases]
            result[cohort].append(
                {
                    "noise": noise,
                    "cases": len(rows),
                    "median_passive_compatible": median(
                        row["passive_compatible"] for row in rows
                    ),
                    "median_intervention_compatible": median(
                        row["intervention_compatible"] for row in rows
                    ),
                    "arms": {
                        arm: {
                            "selected": sum(
                                row["arms"][arm]["selected"] is not None for row in rows
                            ),
                            "median_fits": median(
                                row["arms"][arm]["fits"] for row in rows
                            ),
                        }
                        for arm in ARMS
                    },
                }
            )
    return result


def untimed(value):
    if isinstance(value, dict):
        return {
            key: untimed(item) for key, item in value.items() if not key.endswith("_ns")
        }
    if isinstance(value, list):
        return [untimed(item) for item in value]
    return value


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
        assert untimed(json.loads(encoded)) == untimed(json.loads(OUT.read_bytes()))
        print("Reproduced all bounded search outcomes and probe diagnostics.")
    print(json.dumps(receipt["summary"], indent=2))


if __name__ == "__main__":
    main()
