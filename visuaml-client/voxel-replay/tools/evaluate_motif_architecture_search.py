"""Search executable typed attention motifs and audit their cross-size transfer."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from itertools import combinations, product
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from motif_index import MotifIndex, MotifRecord

OUT = Path(__file__).resolve().parents[1] / "evidence" / "motif-architecture-search.json"
GEOMETRIES = ("dot", "cosine", "squared_distance", "manhattan")
SUPPORTS = ("dense", "causal", "cycle")
NORMALIZERS = ("softmax", "energy", "signed")
MESSAGES = ("raw", "channel_roll", "channel_cross")
TOLERANCE = 1e-9
FIT_BUDGET = 24
FAMILY = "attention-dynamics"
SIGNATURE = ("latent:f64[batch,tokens,channels]", "->", "latent:f64[batch,tokens,channels]")
STAGES = ("geometry", "support", "normalize", "message")
OUTSIDE = ("local_sine", "attention_blend")*2


@dataclass(frozen=True, order=True)
class Architecture:
    geometry: str
    support: str
    normalization: str
    message: str

    @property
    def signature(self):
        return (self.geometry, self.support, self.normalization, self.message)

    @property
    def key(self):
        return "attention/" + "/".join(self.signature)


GRAMMAR = tuple(Architecture(*parts) for parts in product(GEOMETRIES, SUPPORTS, NORMALIZERS, MESSAGES))
SOURCE = (
    Architecture("dot", "causal", "softmax", "raw"),
    Architecture("squared_distance", "dense", "softmax", "channel_roll"),
    Architecture("manhattan", "cycle", "energy", "channel_cross"),
    Architecture("cosine", "dense", "signed", "raw"),
    Architecture("dot", "cycle", "signed", "channel_roll"),
    Architecture("cosine", "causal", "energy", "channel_cross"),
)
NOVEL = (
    Architecture("cosine", "dense", "signed", "channel_roll"),
    Architecture("manhattan", "cycle", "energy", "raw"),
    Architecture("dot", "causal", "softmax", "channel_cross"),
    Architecture("squared_distance", "cycle", "signed", "channel_roll"),
    Architecture("manhattan", "dense", "softmax", "channel_roll"),
    Architecture("cosine", "causal", "energy", "raw"),
)


def pair_geometry(spec, latent):
    """B x T x D to B x T x T."""
    if spec == "dot":
        return (latent @ latent.mT) / np.sqrt(latent.shape[-1])
    if spec == "cosine":
        unit = torch.nn.functional.normalize(latent, dim=-1)
        return unit @ unit.mT
    delta = latent[:, :, None, :] - latent[:, None, :, :]
    return -delta.square().mean(dim=-1) if spec == "squared_distance" else -delta.abs().mean(dim=-1)


def token_support(spec, length):
    """T x T relation held fixed while executing a motif."""
    positions = torch.arange(length)
    distance = (positions[:, None]-positions).abs()
    if spec == "causal":
        return positions[:, None] >= positions
    if spec == "cycle":
        return (distance <= 1) | (distance == length-1)
    return torch.ones((length, length), dtype=torch.bool)


def normalized(spec, scores, support):
    if spec == "softmax":
        return torch.softmax(scores.masked_fill(~support, -torch.inf), dim=-1)
    if spec == "energy":
        weight = torch.where(support, 1+scores.square(), 0.)
        return weight / weight.sum(dim=-1, keepdim=True)
    weight = torch.where(support, scores.tanh(), 0.)
    return weight / (1+weight.abs().sum(dim=-1, keepdim=True))


def transform(spec, latent):
    if spec == "raw":
        return latent
    rolled = latent.roll(1, dims=-1)
    return rolled if spec == "channel_roll" else latent * rolled


def assemble_features(latent, weights, messages):
    aggregate = weights @ messages
    return torch.stack((latent, aggregate, latent * aggregate), dim=-1)


def features(arch, latent):
    scores = pair_geometry(arch.geometry, latent)
    support = token_support(arch.support, latent.shape[1])
    return assemble_features(latent, normalized(arch.normalization, scores, support),
                             transform(arch.message, latent))


class EvidenceFeatures:
    """Share geometric scores, supports, normalizers and messages across fits."""

    def __init__(self, latent):
        self.latent = latent
        self.scores = {}
        self.supports = {}
        self.messages = {}
        self.weights = {}

    def at(self, arch):
        key = (arch.geometry, arch.support, arch.normalization)
        if key not in self.weights:
            if arch.geometry not in self.scores:
                self.scores[arch.geometry] = pair_geometry(arch.geometry, self.latent)
            if arch.support not in self.supports:
                self.supports[arch.support] = token_support(arch.support, self.latent.shape[1])
            self.weights[key] = normalized(arch.normalization, self.scores[arch.geometry], self.supports[arch.support])
        if arch.message not in self.messages:
            self.messages[arch.message] = transform(arch.message, self.latent)
        return assemble_features(self.latent, self.weights[key], self.messages[arch.message])


def operations(architecture):
    return (*[f"{stage}:{name}" for stage, name in zip(STAGES, architecture.signature, strict=True)],
            "weighted_sum", "pointwise_product")


def architecture_from_record(record):
    slots = dict(op.split(":", 1) for op in record.operations if ":" in op)
    return Architecture(*(slots[stage] for stage in STAGES))


def architecture_graph(arch):
    nodes = ("latent", "scores", "support", "weights", "messages", "aggregate", "products", "next_latent")
    edges = (
        ("geometry." + arch.geometry, ("latent",), ("scores",)),
        ("support." + arch.support, ("latent",), ("support",)),
        ("normalize." + arch.normalization, ("scores", "support"), ("weights",)),
        ("message." + arch.message, ("latent",), ("messages",)),
        ("weighted_sum", ("weights", "messages"), ("aggregate",)),
        ("pointwise_product", ("latent", "aggregate"), ("products",)),
        ("scalars_to_state", ("latent", "aggregate", "products"), ("next_latent",)),
    )
    return {"nodes": [{"id": name} for name in nodes],
            "hyperedges": [{"operation": op, "inputs": sources, "outputs": sinks}
                           for op, sources, sinks in edges]}


def oracle(arch, coefficient, latent):
    """Independent per-row target implementation with no candidate operations."""
    if arch == "local_sine":
        # Contains a cubic local term and a two-token roll outside the grammar.
        return .27*latent + .22*np.sin(2.1*np.roll(latent, 2, axis=1)) + .08*latent**3
    if arch == "attention_blend":
        return .58*oracle(SOURCE[0], coefficient, latent) + .42*oracle(SOURCE[5], coefficient, latent)
    output = np.zeros_like(latent)
    for b, state in enumerate(latent):
        length, width = state.shape
        values = []
        for vector in state:
            rolled = np.concatenate((vector[-1:], vector[:-1]))
            values.append({"raw": vector, "channel_roll": rolled, "channel_cross": vector*rolled}[arch.message])
        values = np.stack(values)
        for i, row in enumerate(state):
            if arch.support == "causal":
                allowed = list(range(i+1))
            elif arch.support == "cycle":
                allowed = [(i-1)%length, i, (i+1)%length]
            else:
                allowed = list(range(length))
            scores = []
            for j in allowed:
                neighbor = state[j]
                if arch.geometry == "cosine":
                    denominator = np.linalg.norm(row)*np.linalg.norm(neighbor)
                    score = np.dot(row, neighbor)/denominator if denominator else 0.
                elif arch.geometry == "dot":
                    score = np.dot(row, neighbor)/width**.5
                elif arch.geometry == "squared_distance":
                    score = -np.mean((row-neighbor)**2)
                else:
                    score = -np.mean(np.abs(row-neighbor))
                scores.append(score)
            scores = np.asarray(scores)
            if arch.normalization == "softmax":
                weights = np.exp(scores-scores.max())
                weights /= weights.sum()
            elif arch.normalization == "energy":
                weights = 1+scores**2
                weights /= weights.sum()
            else:
                weights = np.tanh(scores)
                weights /= 1+np.sum(np.abs(weights))
            mixed = np.sum(weights[:, None]*values[allowed], axis=0)
            output[b, i] = coefficient[0]*row + coefficient[1]*mixed + coefficient[2]*(row*mixed)
    return output


def observe(arch, seed, shifted_size):
    generator = np.random.default_rng(seed)
    coef = np.array([.20, .29, -.07]) + generator.uniform(-.035, .035, size=3)
    dimensions = ((4, 6, 4), (4, 8, 5), (3, 11, 7), (3, 7, 6))
    if shifted_size:
        dimensions = ((4, 7, 5), (4, 10, 7), (3, 13, 9), (3, 9, 8))
    arrays = [generator.uniform(-1.1, 1.1, size=shape) for shape in dimensions]
    tensors = [torch.from_numpy(x) for x in arrays]
    targets = [oracle(arch, coef, x) for x in arrays]
    return coef, tensors, targets


def fit(arch, cached, target):
    design = cached.at(arch).reshape(-1, 3).numpy()
    return np.linalg.lstsq(design, target.ravel(), rcond=None)[0]


def execute(arch, coefficient, observed):
    return features(arch, observed) @ coefficient


def errors(arch, coefficient, observed, target):
    prediction = execute(arch, torch.from_numpy(coefficient), observed).numpy()
    return float(np.max(np.abs(prediction - target)))


def search(order, observations, targets, *, exhaustive=False):
    selected = None
    attempts = 0
    first_match = None
    best_error = float("inf")
    compatible = 0
    start = perf_counter_ns()
    fit_state, validation_state = (EvidenceFeatures(state) for state in observations[:2])
    for attempts, candidate in enumerate(order, start=1):
        coefficient = fit(candidate, fit_state, targets[0])
        prediction = (validation_state.at(candidate) @ torch.from_numpy(coefficient)).numpy()
        error = float(np.max(np.abs(prediction-targets[1])))
        compatible += error < TOLERANCE
        if error < best_error:
            best_error = error
        if error < TOLERANCE and first_match is None:
            selected = candidate, coefficient, error
            first_match = attempts
            if not exhaustive:
                break
    elapsed = perf_counter_ns()-start
    return selected, {"attempts": attempts, "first_match": first_match, "compatible_tested": compatible,
                      "best_validation_error": best_error, "search_ns": elapsed}


def ranked_order(counts):
    pairs = Counter()
    primitives = Counter()
    for architecture, count in counts.items():
        typed_operations = tuple(enumerate(architecture.signature))
        for primitive in typed_operations:
            primitives[primitive] += count
        for pair in combinations(typed_operations, 2):
            pairs[pair] += count

    def priority(candidate):
        operations = tuple(enumerate(candidate.signature))
        return (-counts.get(candidate, 0), -sum(pairs[pair] for pair in combinations(operations, 2)),
                -sum(primitives[primitive] for primitive in operations), candidate.signature)

    return tuple(sorted(GRAMMAR, key=priority))


def verify(selected, coefficient, reference, observations, targets):
    arch, learned, _ = selected
    holdout = errors(arch, learned, observations[2], targets[2])
    y = observations[3].clone()
    expected = observations[3].numpy()
    max_trace_error = 0.
    for _ in range(6):
        y = execute(arch, torch.from_numpy(learned), y)
        expected = oracle(reference, coefficient, expected)
        max_trace_error = max(max_trace_error, float(np.max(np.abs(y.numpy()-expected))))
    return holdout, max_trace_error


def symmetry_checks(records):
    # Dense pairwise geometry must commute with a relabeling of token positions.
    rng = np.random.default_rng(29384)
    x = torch.from_numpy(rng.uniform(-1, 1, (2, 9, 7)))
    permutation = rng.permutation(9)
    max_relabel_error, max_cycle_error = 0., 0.
    causal_breaks = 0
    checked = {"dense": 0, "cycle": 0, "causal": 0}
    for architecture in records:
        checked[architecture.support] += 1
        original = features(architecture, x)
        moved = features(architecture, x[:, permutation])
        arbitrary = float((moved-original[:, permutation]).abs().max())
        if architecture.support == "dense":
            max_relabel_error = max(max_relabel_error, arbitrary)
        if architecture.support == "cycle":
            moved = features(architecture, x.roll(2, dims=1))
            error = float((moved-original.roll(2, dims=1)).abs().max())
            max_cycle_error = max(max_cycle_error, error)
        if architecture.support == "causal":
            causal_breaks += arbitrary > 1e-4
    assert max(max_relabel_error, max_cycle_error) < TOLERANCE
    assert causal_breaks == checked["causal"]
    return {"checked": checked, "dense_relabel_max_error": max_relabel_error,
            "cycle_rotation_max_error": max_cycle_error, "causal_relabel_noninvariant": causal_breaks}


def evaluate():
    source, source_records = [], []
    # Earlier systems supply only architectures that passed independent checks.
    for i in range(18):
        motif = SOURCE[i % len(SOURCE)]
        coefficient, arrays, targets = observe(motif, 25001+i, False)
        found, receipt = search(GRAMMAR, arrays, targets)
        assert found and found[0] == motif
        verify_error = verify(found, coefficient, motif, arrays, targets)
        assert max(verify_error) < TOLERANCE
        source_records.append(MotifRecord(f"source-{i}", FAMILY, SIGNATURE, operations(found[0]),
                                          ("source-only",), f"synthetic-source:{25001+i}"))
        source.append({"seed": 25001+i, "motif": found[0].signature, "validation_error": verify_error,
                       **receipt})

    index = MotifIndex(source_records)
    retrieved = index.find(family=FAMILY, signature=SIGNATURE, tags=("source-only",))
    counts = Counter(architecture_from_record(record) for record in retrieved)
    assert counts == Counter(SOURCE*3)
    reordered = ranked_order(counts)
    collected, verified_architectures = [], set(counts)
    cohorts = (("reuse", SOURCE*2), ("new_composition", NOVEL*2), ("outside_grammar", OUTSIDE))
    for cohort, targets_in_cohort in cohorts:
        for j, expected in enumerate(targets_in_cohort):
            seed = 70610+j+len(collected)*19
            coefficient, arrays, targets = observe(expected, seed, True)
            candidate_rows = {}
            shuffled = np.random.default_rng(seed+88091).permutation(len(GRAMMAR))
            variants = {
                "exhaustive": (GRAMMAR, True),
                "uniform_order": (tuple(GRAMMAR[i] for i in shuffled), False),
                "library_order": (reordered, False),
            }
            if len(collected)%2:
                variants = dict(reversed(tuple(variants.items())))
            for arm, (order, exhaustive) in variants.items():
                selected, receipt = search(order, arrays, targets, exhaustive=exhaustive)
                if not isinstance(expected, Architecture):
                    assert selected is None
                else:
                    assert selected and selected[0] == expected
                    if exhaustive:
                        assert receipt["compatible_tested"] == 1
                    size_error, rollout_error = verify(selected, coefficient, expected, arrays, targets)
                    assert max(size_error, rollout_error) < TOLERANCE
                    receipt.update({"architecture": selected[0].signature, "learned_coefficients": selected[1].tolist(),
                                    "out_of_size_error": size_error, "replay_error": rollout_error})
                    verified_architectures.add(selected[0])
                candidate_rows[arm] = receipt
            collected.append({"cohort": cohort, "seed": seed, "target": expected.signature if isinstance(expected, Architecture) else expected,
                              "arms": candidate_rows})

    catalog = []
    for architecture in sorted(verified_architectures):
        catalog.append({"key": architecture.key, "family": FAMILY,
                        "signature": SIGNATURE, "architecture": architecture.signature,
                        "operations": operations(architecture),
                        "tags": ("typed", "float64", "finite-replay"),
                        "source": "motif-architecture-search.json#" + architecture.key,
                        "hypergraph": architecture_graph(architecture), "source_count": counts.get(architecture, 0)})
    return {"grammar_size": len(GRAMMAR), "fit_budget": FIT_BUDGET, "source": source, "cases": collected,
            "motif_catalog": catalog, "source_records_retrieved": len(retrieved),
            "symmetry": symmetry_checks(verified_architectures)}


def summarize(receipt):
    grouped = {cohort: [row for row in receipt["cases"] if row["cohort"] == cohort]
               for cohort in ("reuse", "new_composition", "outside_grammar")}
    return {cohort: {
        arm: {
            "systems": len(cases), "verified": sum(row["arms"][arm]["first_match"] is not None for row in cases),
            "validating_candidate_by_budget": sum(row["arms"][arm]["first_match"] is not None and
                                                  row["arms"][arm]["first_match"] <= FIT_BUDGET for row in cases),
            "median_fits": float(np.median([row["arms"][arm]["attempts"] for row in cases])),
            "median_ms": float(np.median([row["arms"][arm]["search_ns"] for row in cases]))/1e6,
        } for arm in ("exhaustive", "uniform_order", "library_order")
    } for cohort, cases in grouped.items()}


def without_timings(value):
    if isinstance(value, dict):
        return {name: without_timings(item) for name, item in value.items()
                if name not in ("search_ns", "median_ms")}
    if isinstance(value, list):
        return [without_timings(item) for item in value]
    return value


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = evaluate()
    result["summary"] = summarize(result)
    serialized = json.dumps(result, indent=2)+"\n"
    if args.write:
        OUT.write_text(serialized, encoding="utf-8", newline="\n")
    if args.reload:
        assert without_timings(json.loads(serialized)) == without_timings(json.loads(OUT.read_bytes()))
        print("Reproduced all architecture decisions, coefficients, trajectories, and symmetry checks.")
    print(json.dumps(result["summary"], indent=2))
    print(json.dumps(result["symmetry"], indent=2))


if __name__ == "__main__":
    main()
