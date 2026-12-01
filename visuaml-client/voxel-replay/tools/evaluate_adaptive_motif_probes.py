"""Compare fixed and adaptive sparse probes for identifying attention motifs."""

from argparse import ArgumentParser
from dataclasses import dataclass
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
    TOLERANCE,
    EvidenceFeatures,
    observe,
    oracle,
    search,
    verify,
)

OUT = Path(__file__).resolve().parents[1] / "evidence" / "adaptive-motif-probes.json"
BANK = 24
QUERIES = 5
SHORTLIST = 4
SHAPES = ((7, 5), (11, 7))
SIGMAS = (0.003, 0.03, 0.075)
POLICIES = (
    "random",
    "fixed_information",
    "adaptive_variance",
    "adaptive_information",
    "adaptive_shortlist",
)
LOOKAHEAD_SAMPLES = 24
PRIOR_SCALE = 0.35


@dataclass(frozen=True)
class ProbeBank:
    inputs: np.ndarray
    tokens: np.ndarray
    channels: np.ndarray
    design: np.ndarray

    @classmethod
    def at_shape(cls, shape, seed):
        length, width = shape
        rng = np.random.default_rng(seed)
        inputs = rng.uniform(-1.1, 1.1, size=(BANK, length, width))
        tokens = np.stack([rng.choice(length, size=2, replace=False) for _ in inputs])
        channels = rng.integers(width, size=tokens.shape)
        samples = np.arange(BANK)[:, None]
        cached = EvidenceFeatures(torch.from_numpy(inputs))
        design = np.stack(
            [cached.at(model).numpy()[samples, tokens, channels] for model in GRAMMAR]
        )
        return cls(inputs, tokens, channels, design)

    def read(self, probe, model, coefficient):
        outputs = oracle(model, coefficient, self.inputs[probe : probe + 1])[0]
        return outputs[self.tokens[probe], self.channels[probe]]


@dataclass
class Belief:
    mean: np.ndarray
    covariance: np.ndarray
    log_weight: np.ndarray
    noise_variance: float

    @classmethod
    def initial(cls, sigma):
        count = len(GRAMMAR)
        return cls(
            np.zeros((count, 3)),
            np.broadcast_to(np.eye(3) * PRIOR_SCALE**2, (count, 3, 3)).copy(),
            np.full(count, -np.log(count)),
            sigma**2,
        )

    def update(self, design, target):
        innovation = target - (design @ self.mean[..., None]).squeeze(-1)
        cross = self.covariance @ design.swapaxes(-1, -2)
        response = design @ cross + self.noise_variance * np.eye(2)
        factor = np.linalg.solve(response, cross.swapaxes(-1, -2)).swapaxes(-1, -2)
        self.mean += (factor @ innovation[..., None]).squeeze(-1)
        self.covariance -= factor @ cross.swapaxes(-1, -2)
        self.covariance = (self.covariance + self.covariance.swapaxes(-1, -2)) / 2
        whitened = np.linalg.solve(response, innovation[..., None]).squeeze(-1)
        self.log_weight -= (
            np.linalg.slogdet(response)[1] + (innovation * whitened).sum(-1)
        ) / 2
        self.log_weight -= np.logaddexp.reduce(self.log_weight)

    def predictive(self, d):
        prediction = (d @ self.mean[:, None, :, None]).squeeze(-1)
        conditional = d @ self.covariance[:, None] @ d.swapaxes(
            -1, -2
        ) + self.noise_variance * np.eye(2)
        return prediction, conditional

    def acquisition(self, bank):
        prediction, conditional = self.predictive(bank.design)
        weight = np.exp(self.log_weight)
        centered = prediction - np.einsum("a,aqi->qi", weight, prediction)
        between = np.einsum("a,aqi,aqj->qij", weight, centered, centered)
        within = np.einsum("a,aqij->qij", weight, conditional)
        total = within + between
        # Gaussian maximum-entropy upper bound on expected information about
        # the candidate's discrete identity, in nats.
        information = (
            np.linalg.slogdet(total)[1]
            - np.einsum("a,aq->q", weight, np.linalg.slogdet(conditional)[1])
        ) / 2
        magnitude = np.trace(total, axis1=-2, axis2=-1)
        return information, magnitude

    def shortlist_value(self, design, normal_draws):
        """Estimate posterior top-four mass averaged over possible observations."""
        mean, covariance = self.predictive(design)
        samples = len(normal_draws)
        cumulative = np.exp(self.log_weight).cumsum()
        labels = np.searchsorted(cumulative, (np.arange(samples) + 0.5) / samples)
        factor = np.linalg.cholesky(covariance[labels])
        simulated = mean[labels] + (factor @ normal_draws[:, None, :, None]).squeeze(-1)
        error = simulated.transpose(1, 0, 2)[None] - mean[:, :, None, :]
        precision = np.linalg.inv(covariance)
        distance = np.einsum("aqsi,aqij,aqsj->aqs", error, precision, error)
        log_weight = (
            self.log_weight[:, None, None]
            - (np.linalg.slogdet(covariance)[1][:, :, None] + distance) / 2
        )
        log_weight -= np.logaddexp.reduce(log_weight, axis=0)
        top = np.partition(log_weight, -SHORTLIST, axis=0)[-SHORTLIST:]
        return np.exp(top).sum(axis=0).mean(axis=-1)


def evaluate_case(model, seed, bank, sigma, fixed_information, positions):
    coef, observations, targets = observe(model, seed, shifted_size=True)
    rng = np.random.default_rng(seed + 935)
    noise = rng.normal(0, sigma, (BANK, 2))
    # Replay identical output noise when two policies choose the same query.
    first = int(fixed_information[0])
    shuffled = rng.permutation(BANK)
    random = np.r_[first, shuffled[shuffled != first]]
    planning_rng = np.random.default_rng(563820)
    normal = planning_rng.normal(size=(QUERIES, LOOKAHEAD_SAMPLES // 2, 2))
    normal = np.concatenate((normal, -normal), axis=1)
    truth = positions.get(model)
    observed = {}
    arms = {}
    for policy in POLICIES:
        belief = Belief.initial(sigma)
        probes, ranks, posterior, margins = [], [], [], []
        elapsed = 0
        for step in range(QUERIES):
            start = perf_counter_ns()
            if policy == "random":
                probe = int(random[step])
            elif policy == "fixed_information" or step == 0:
                probe = int(fixed_information[step])
            elif policy == "adaptive_shortlist":
                remaining = np.setdiff1d(np.arange(BANK), probes)
                value = belief.shortlist_value(bank.design[:, remaining], normal[step])
                probe = int(remaining[np.argmax(value)])
            else:
                info, variance = belief.acquisition(bank)
                score = info if policy == "adaptive_information" else variance
                score[probes] = -np.inf
                probe = int(np.argmax(score))
            elapsed += perf_counter_ns() - start
            probes.append(probe)
            if probe not in observed:
                observed[probe] = bank.read(probe, model, coef) + noise[probe]
            start = perf_counter_ns()
            belief.update(bank.design[:, probe], observed[probe])
            order = np.argsort(-belief.log_weight, kind="stable")
            elapsed += perf_counter_ns() - start
            ranks.append(
                None if truth is None else int(np.flatnonzero(order == truth)[0]) + 1
            )
            posterior.append(float(np.exp(belief.log_weight[order[0]])))
            margins.append(
                float(belief.log_weight[order[0]] - belief.log_weight[order[1]])
            )
        assert len(set(probes)) == QUERIES
        selected, validation = search(
            tuple(GRAMMAR[i] for i in order[:SHORTLIST]), observations, targets
        )
        result = None
        if selected is not None:
            assert selected[0] == model
            size_error, rollout_error = verify(
                selected, coef, model, observations, targets
            )
            assert max(size_error, rollout_error) < TOLERANCE
            result = {
                "architecture": selected[0].signature,
                "size_error": size_error,
                "rollout_error": rollout_error,
            }
        if truth is not None:
            assert (ranks[-1] <= SHORTLIST) == (result is not None)
        arms[policy] = {
            "probe_order": probes,
            "true_rank": ranks,
            "top_posterior": posterior,
            "top_log_margin": margins,
            "decision_ns": elapsed,
            "full_fits": validation["attempts"],
            "verified": result,
        }
    return {
        "target": model.signature if truth is not None else model,
        "seed": seed,
        "sigma": sigma,
        "arms": arms,
    }


def evaluate():
    cases = []
    start = perf_counter_ns()
    banks = [
        ProbeBank.at_shape(shape, 93841 + i * 373) for i, shape in enumerate(SHAPES)
    ]
    fixed = {
        sigma: [
            np.argsort(-Belief.initial(sigma).acquisition(bank)[0], kind="stable")
            for bank in banks
        ]
        for sigma in SIGMAS
    }
    setup_ns = perf_counter_ns() - start
    positions = {model: i for i, model in enumerate(GRAMMAR)}
    new = tuple(
        model for model in GRAMMAR if model not in SOURCE and model not in NOVEL
    )
    for sigma in SIGMAS:
        for i, model in enumerate((*new, "local_sine", "attention_blend")):
            bank_id = i % len(banks)
            row = evaluate_case(
                model,
                50861 + i * 119,
                banks[bank_id],
                sigma,
                fixed[sigma][bank_id],
                positions,
            )
            cases.append({**row, "shape": SHAPES[bank_id]})
    return {
        "format": "visuaml-adaptive-motif-probes-v1",
        "candidates": len(GRAMMAR),
        "bank_inputs": BANK,
        "target_calls": QUERIES,
        "values_per_call": 2,
        "shortlist": SHORTLIST,
        "lookahead_samples": LOOKAHEAD_SAMPLES,
        "coefficient_prior_sd": PRIOR_SCALE,
        "setup_ns": setup_ns,
        "cases": cases,
    }


def summarize(receipt):
    results = {}
    for sigma in SIGMAS:
        cases = [
            case["arms"]
            for case in receipt["cases"]
            if case["sigma"] == sigma and not isinstance(case["target"], str)
        ]
        results[str(sigma)] = {
            policy: {
                "top_one_by_query": [
                    sum(c[policy]["true_rank"][i] == 1 for c in cases)
                    for i in range(QUERIES)
                ],
                "top_four_by_query": [
                    sum(c[policy]["true_rank"][i] <= SHORTLIST for c in cases)
                    for i in range(QUERIES)
                ],
                "median_final_rank": median(c[policy]["true_rank"][-1] for c in cases),
                "validated": sum(c[policy]["verified"] is not None for c in cases),
                "median_decision_ns": median(c[policy]["decision_ns"] for c in cases),
            }
            for policy in POLICIES
        }
    return results


def stable(value):
    if isinstance(value, dict):
        return {k: stable(v) for k, v in value.items() if not k.endswith("_ns")}
    if isinstance(value, list):
        return [stable(item) for item in value]
    return value


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    receipt = evaluate()
    receipt["summary"] = summarize(receipt)
    encoded = json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    if args.write:
        OUT.write_text(encoded, encoding="utf-8", newline="\n")
    if args.reload:
        assert stable(json.loads(encoded)) == stable(json.loads(OUT.read_bytes()))
        print("Reproduced sparse probe selection, ranking, and independent rollouts.")
    print(json.dumps(receipt["summary"], indent=2))


if __name__ == "__main__":
    main()
