"""Check indexed retrieval against an independent scan and time the same lookups."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
from itertools import islice
import json
from math import ceil
import platform
from statistics import median
from time import perf_counter_ns

from motif_index import (
    ADAPTIVE_PROBE_SIGNATURE,
    BINDING_ADJOINT_SIGNATURE, BINDING_FORWARD_SIGNATURE, BINDING_GRADIENT_SIGNATURE,
    BINDING_INTERACTION_SIGNATURE,
    CONTEXT_EDIT_SIGNATURE, DEMONSTRATION_ROUTING_SIGNATURE, EVIDENCE,
    COUPLED_GRAMMAR_SIGNATURE,
    EXPANDED_GRAMMAR_SIGNATURE,
    FACTOR_LEARNING_SIGNATURE,
    GATED_MODEL_TRANSFER_SIGNATURE,
    GATE_LEARNING_SIGNATURE,
    JACOBIAN_SIGNATURE,
    INTERACTION_SIGNATURE, LATENT_GEOMETRY_SIGNATURE, LEARNING_SIGNATURE, OBSERVABLE_SIGNATURE,
    MOTIF_PROBE_SIGNATURE, OPTIMIZER_SIGNATURE, PERIODIC_RECEIPT, PLANAR_SIGNATURE, RECURRENT_POLAR_SIGNATURE,
    QWEN_HEAD_RELAY_SIGNATURE,
    ATTENTION_COMPOSITION_SIGNATURE,
    QUERY_MOMENTS_SIGNATURE,
    QUERY_LEARNING_SIGNATURE,
    QUERY_PROTECTION_SIGNATURE,
    QUERY_SEQUENCE_SIGNATURE,
    QUERY_ROUTING_SIGNATURE,
    INCREMENTAL_QUERY_ROUTING_SIGNATURE,
    QUERY_ROUTING_SUPPORT_SIGNATURE,
    QUERY_PARAPHRASE_SUPPORT_SIGNATURE,
    QUERY_RELATIVE_ABLATION_SIGNATURE,
    MOTIF_CONTINUAL_SIGNATURE,
    OUTPUT_AWARE_CONTINUAL_SIGNATURE,
    FACTOR_CONTINUAL_SIGNATURE,
    CONTINUAL_SCALE_SIGNATURE,
    COMPUTATIONAL_ADDRESSING_SIGNATURE,
    NATURAL_STORIES_SIGNATURE,
    FUNCTIONAL_GEOMETRY_SIGNATURE,
    ALIGNMENT_REPLICATION_SIGNATURE,
    VERIFIED_PROPOSALS_SIGNATURE,
    DEPENDENCY_REPAIR_SIGNATURE,
    CATALOGUE_ACQUISITION_SIGNATURE,
    SEMANTIC_COMPILATION_SIGNATURE,
    CROSSED_EDIT_DIAGNOSIS_SIGNATURE,
    REFINEMENT_REPAIR_SIGNATURE,
    ROUTING_ALIGNMENT_SIGNATURE,
    TYPED_WORKFLOW_SIGNATURE,
    CONTINUAL_COMPOSITION_SIGNATURE,
    CONTINUAL_ORDER_SIGNATURE,
    QUERY_INSTRUCTION_PROBE_SIGNATURE,
    QUERY_INSTRUCTION_DEPTH_SIGNATURE,
    QUERY_INSTRUCTION_POSITION_SIGNATURE,
    QUERY_INSTRUCTION_INTERCHANGE_SIGNATURE,
    QUERY_INSTRUCTION_OUTPUT_SIGNATURE,
    QUERY_INSTRUCTION_SUBSPACE_SIGNATURE,
    QUERY_OUTPUT_SUBSPACE_SIGNATURE,
    QUERY_CORRECTION_SIGNATURE,
    QUERY_COVERAGE_SIGNATURE,
    QUERY_ALIGNMENT_SIGNATURE,
    QWEN_ONE_TOKEN_ATTENTION_SIGNATURE,
    QWEN_TOKEN_RELAYS_SIGNATURE,
    QWEN_GATE_QUADRATURE_SIGNATURE,
    QWEN_THREE_GATE_SIGNATURE,
    QWEN_EDIT_COMPOSITION_SIGNATURE,
    QWEN_CURVATURE_SIGNATURE, QWEN_GATE_TRANSPORT_SIGNATURE, QWEN_MLP_MIDPOINT_SIGNATURE,
    RING_LEARNING_SIGNATURE, RING_SCOPE_SIGNATURE,
    TENSOR_FACTOR_SIGNATURE,
    SWITCH_SIGNATURE, MotifIndex, MotifRecord, load_catalog,
)


def scan(records, *, signature=None, family=None, operation=None, tags=(), limit=None):
    matches = (
        row for row in records
        if (signature is None or row.signature == signature)
        and (family is None or row.family == family)
        and (operation is None or operation in row.operations)
        and all(tag in row.tags for tag in tags)
    )
    return tuple(islice(matches, limit))


def fixture(size):
    return tuple(
        MotifRecord(
            f"generated:{index}",
            f"fixture-family:{index%17}",
            (f"geometry:{index%127}", "edge", "->", "tensor"),
            ("message", f"aggregation:{index%13}"),
            (f"shape:{index%31}", "generated"),
        )
        for index in range(size)
    )


def checks(records, index):
    assert index.get("not-a-real-key") is None
    assert index.find(limit=0) == ()
    assert index.find() == records
    assert index.find(signature=SWITCH_SIGNATURE, tags=("trained-network", "trained-network")) == scan(
        records, signature=SWITCH_SIGNATURE, tags=("trained-network", "trained-network")
    )
    assert all(index.get(row.key) == row for row in records)
    for query in ({"limit": -1}, {"tags": "trained-network"}, {"signature": "state"}):
        try:
            index.find(**query)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid query did not fail: {query}")
    signatures = sorted({row.signature for row in records})
    for row, signature in zip(records, signatures, strict=False):
        for query in (
            {"family": row.family, "limit": 3},
            {"signature": signature, "operation": row.operations[0], "limit": 9},
            {"family": row.family, "tags": (row.tags[0],), "limit": 4},
        ):
            assert index.find(**query) == scan(records, **query), query
    assert len(index.fingerprint()) == 64
    assert index.fingerprint() == MotifIndex(records).fingerprint()
    assert index.fingerprint() != MotifIndex(reversed(records)).fingerprint()
    try:
        MotifIndex((records[0], records[0]))
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate keys were accepted")


def time_batch(call, query, repeat):
    start = perf_counter_ns()
    for _ in range(repeat):
        call(**query)
    return (perf_counter_ns()-start)/repeat


def benchmark(records, queries, samples, repeat):
    builds = []
    for _ in range(samples):
        start = perf_counter_ns()
        index = MotifIndex(records)
        builds.append(perf_counter_ns()-start)
    build = median(builds)
    results = {}
    for name, query in queries.items():
        def baseline(**kwargs):
            return scan(records, **kwargs)

        expected = baseline(**query)
        assert index.find(**query) == expected, query
        indexed, scanned = [], []
        for i in range(samples):
            order = ((index.find, indexed), (baseline, scanned))
            if i%2:
                order = order[::-1]
            for call, rows in order:
                rows.append(time_batch(call, query, repeat))
        ns_indexed, ns_scan = median(indexed), median(scanned)
        results[name] = {
            "query": query, "result_count": len(expected), "median_indexed_ns": ns_indexed,
            "median_scan_ns": ns_scan, "scan_over_indexed": ns_scan/ns_indexed,
            "estimated_lookups_to_repay_build": ceil(build/(ns_scan-ns_indexed)) if ns_scan > ns_indexed else None,
        }
    return {"records": len(records), "build_median_ns": build, "lookups": results}


def build_periodic_evidence():
    """Verify two exact fixtures and archive all inputs used by the checker."""
    import numpy as np
    from periodic_observable_certificate import LinearCycle, certify_periodic, verify_divergence, verify_invariant

    read = np.eye(2, dtype=int)[[0]]
    observers = np.eye(3, dtype=int)[[0]]
    swap = np.eye(2, dtype=int)[[1, 0]]
    delay = np.array([[0, 0], [1, 0]])
    source = LinearCycle((swap,), (read,))
    lifted = np.eye(3, dtype=int)
    lifted[:2, :2] = swap
    lifted[2, :2] = [3, 7]
    target = LinearCycle((lifted, lifted), (observers, observers))
    left_inputs = np.eye(2, dtype=int)
    right_inputs = np.vstack((left_inputs, [4, 3]))
    positive = ("periodic:paired-span", source, target, left_inputs, right_inputs, 0, 1)
    zero = LinearCycle((np.eye(1, dtype=int),), (np.zeros((1, 1), dtype=int),))
    tail = np.eye(2, dtype=int)[[1]]
    delayed = LinearCycle((np.eye(2, dtype=int), delay), (tail, tail))
    negative = ("periodic:delayed-divergence", zero, delayed, np.array([[0]]), np.array([[1], [0]]), 0, 0)
    entries = []
    for key, left, right, x, y, left_phase, right_phase in (positive, negative):
        phases = {"source_phase": left_phase, "target_phase": right_phase}
        certificate = certify_periodic(left, right, x, y, **phases)
        expect_invariant = key == positive[0]
        assert certificate.equivalent == expect_invariant
        verifier = verify_invariant if expect_invariant else verify_divergence
        verified = verifier(left, right, x, y, certificate, **phases)
        if not expect_invariant:
            assert certificate.divergence.step == 2
        assert verified
        def circuit(system):
            return {"transitions": [layer.tolist() for layer in system.transitions],
                    "observations": [layer.tolist() for layer in system.observations]}

        entries.append({"key": key, "modulus": 17, "input_columns": x.shape[1], "observation_width": 1,
                        "source": circuit(left), "target": circuit(right), "source_inputs": x.tolist(),
                        "target_inputs": y.tolist(), "independent_verification": verified,
                        "proof": asdict(certificate), **phases})
    return {"format": "visuaml-periodic-index-v1", "examples": entries}


def transfer_checks(index):
    match = {"observer": "two-public-and-private", "port": "public",
             "outcome": "match", "evidence": "finite-numeric"}
    full = index.find_transfer(**match, minimum_steps=96)
    public = index.find_transfer(observer="two-public", port="public", outcome="match", minimum_steps=96)
    witness = index.find_transfer(observer="two-public-and-private", port="restricted-public",
                                  outcome="obstruction", evidence="bounded-numeric-witness")
    exact = {"observer": "periodic-linear:1", "port": "paired-initial-span", "arithmetic": "gf17"}
    expected = tuple(row for row in index.records if row.transfer is not None
                     and row.transfer.observer == match["observer"]
                     and row.transfer.port == match["port"]
                     and row.transfer.outcome == match["outcome"]
                     and row.transfer.evidence == match["evidence"]
                     and row.transfer.observed_steps >= 96)
    assert full == expected
    assert len(full) == 162 and len(public) == 54 and len(witness) == 54
    assert index.find_transfer(**match, minimum_steps=97) == ()
    assert all(row.transfer.radius == 4 for row in witness)
    assert len(index.find_transfer(**exact, outcome="match", evidence="exact-invariant", minimum_steps=10**12)) == 1
    different = index.find_transfer(**exact, outcome="divergence", evidence="exact-counterexample")
    assert len(different) == 1 and different[0].transfer.observed_steps == 3
    assert index.find_transfer(**match | {"evidence": "exact-invariant"}) == ()
    assert index.find_transfer(**(exact | {"arithmetic": "gf65521"})) == ()
    return {"full_numeric": len(full), "public_projection": len(public), "restricted_port_witness": len(witness),
            "exact_invariant": 1, "exact_counterexample": len(different)}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=32768)
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument("--repeat", type=int, default=24)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if min(args.size, args.samples, args.repeat) < 1:
        parser.error("size, samples, and repeat must be positive")
    proof_receipt = json.dumps(build_periodic_evidence(), indent=2)+"\n"
    proof_path = EVIDENCE / PERIODIC_RECEIPT
    if args.write:
        proof_path.write_text(proof_receipt, encoding="utf-8", newline="\n")
    else:
        assert proof_path.read_text(encoding="utf-8") == proof_receipt
    actual = load_catalog()
    index = MotifIndex(actual)
    checks(actual, index)
    transfer_counts = transfer_checks(index)
    real_queries = {
        "trained-switches": {"signature": SWITCH_SIGNATURE, "operation": "affine-update", "tags": ("trained-network",)},
        "all-exact-dynamics": {"family": "exact-dynamics"},
        "executor": {"operation": "hardmax"},
        "missing-family": {"family": "does-not-exist"},
    }
    architectures = index.find(family="attention-dynamics")
    if architectures:
        exemplar = architectures[0]
        real_queries["attention-by-signature"] = {
            "family": exemplar.family, "signature": exemplar.signature, "operation": exemplar.operations[0]
        }
    geometry = index.find(signature=PLANAR_SIGNATURE, tags=("necessary-obstruction",))
    if geometry:
        assert all(row.family == "tensor-resource-geometry" and row.transfer is None for row in geometry)
        real_queries["planar-price-obstructions"] = {
            "signature": PLANAR_SIGNATURE, "tags": ("necessary-obstruction",),
        }
    jacobians = index.find(signature=JACOBIAN_SIGNATURE, tags=("width:96", "spread"))
    if jacobians:
        assert len(jacobians) == 6 and all(row.transfer is None for row in jacobians)
        real_queries["local-jacobian-fingerprints"] = {
            "signature": JACOBIAN_SIGNATURE, "tags": ("width:96", "spread"),
        }
    updates = index.find(signature=LEARNING_SIGNATURE, operation="softmax-attention")
    if updates:
        assert len(updates) == 1 and updates[0].transfer is None
        real_queries["learning-transport"] = {"signature": LEARNING_SIGNATURE, "operation": "softmax-attention"}
    optimizer_records = index.find(signature=OPTIMIZER_SIGNATURE, operation="adam")
    if optimizer_records:
        assert len(optimizer_records) == 2
        assert len(index.find(signature=OPTIMIZER_SIGNATURE, operation="diagonal-moment-migration",
                              tags=("dense-basis",))) == 0
        real_queries["optimizer-checkpoint-transport"] = {"signature": OPTIMIZER_SIGNATURE, "operation": "adam"}
    gates = index.find(signature=CONTEXT_EDIT_SIGNATURE, operation="patch-final-residual")
    if gates:
        assert len(gates) == 2 and all(gate.transfer is None for gate in gates)
        real_queries["scoped-local-edits"] = {"signature": CONTEXT_EDIT_SIGNATURE, "operation": "patch-final-residual"}
    observables = index.find(signature=OBSERVABLE_SIGNATURE)
    if observables:
        assert len(observables) == 3
        tag = next(label for label in observables[0].tags if label.startswith("key:"))
        real_queries["canonical-observable-form"] = {"signature": OBSERVABLE_SIGNATURE, "tags": (tag,)}
    rings = index.find(signature=RING_LEARNING_SIGNATURE, operation="frozen-even-stream")
    if rings:
        assert len(rings) == 4
        real_queries["reflection-separated-learning"] = {
            "signature": RING_LEARNING_SIGNATURE, "operation": "frozen-even-stream", "tags": ("weights:softmax",)}
    routes = index.find(signature=DEMONSTRATION_ROUTING_SIGNATURE, operation="pointwise-direction-witness")
    if routes:
        assert len(routes) == 3
        real_queries["demonstration-routing"] = {
            "signature": DEMONSTRATION_ROUTING_SIGNATURE, "operation": "pointwise-direction-witness",
            "tags": ("finite-replay",)}
    scopes = index.find(signature=RING_SCOPE_SIGNATURE, operation="receptive-field-exclusion")
    if scopes:
        assert len(scopes) == 3
        real_queries["ring-scope-discovery"] = {
            "signature": RING_SCOPE_SIGNATURE, "operation": "receptive-field-exclusion",
            "tags": ("distances:2,4",)}
    interactions = index.find(signature=INTERACTION_SIGNATURE, tags=("source:analytic",))
    if interactions:
        assert len(interactions) == 7
        real_queries["mixed-input-interaction"] = {
            "signature": INTERACTION_SIGNATURE, "operation": "mixed-contrast",
            "tags": ("source:analytic", "order:3")}
    factors = index.find(signature=TENSOR_FACTOR_SIGNATURE, operation="fit-new-core")
    if factors:
        assert len(factors) == 12
        real_queries["sampled-separable-factors"] = {
            "signature": TENSOR_FACTOR_SIGNATURE, "operation": "fit-new-core", "tags": ("rank:2",)}
    learning_bias = index.find(signature=FACTOR_LEARNING_SIGNATURE)
    if learning_bias:
        assert len(learning_bias) == 4
        real_queries["coordinate-sensitive-factor-learning"] = {
            "signature": FACTOR_LEARNING_SIGNATURE, "operation": "anchored-spectral-probe",
            "tags": ("choice:factor-rotated",)}
    recurrent = index.find(signature=RECURRENT_POLAR_SIGNATURE)
    if recurrent:
        assert len(recurrent) == 3
        real_queries["recurrent-polar-dynamics"] = {
            "signature": RECURRENT_POLAR_SIGNATURE, "operation": "rotation-probe", "tags": ("refuted:true",)}
    geometry = index.find(signature=LATENT_GEOMETRY_SIGNATURE)
    if geometry:
        assert len(geometry) == 3
        real_queries["latent-polar-geometry"] = {
            "signature": LATENT_GEOMETRY_SIGNATURE, "operation": "held-out-chart-validation",
            "tags": ("chart:quadratic",)}
    binding = index.find(signature=BINDING_INTERACTION_SIGNATURE)
    if binding:
        assert len(binding) == 2
        real_queries["local-binding-interaction"] = {
            "signature": BINDING_INTERACTION_SIGNATURE, "operation": "mixed-contrast"}
    binding_gradients = index.find(signature=BINDING_GRADIENT_SIGNATURE)
    if binding_gradients:
        assert len(binding_gradients) == 2
        real_queries["local-binding-gradient"] = {
            "signature": BINDING_GRADIENT_SIGNATURE, "operation": "cached-suffix"}
    binding_adjoint = index.find(signature=BINDING_ADJOINT_SIGNATURE)
    if binding_adjoint:
        assert len(binding_adjoint) == 2
        real_queries["donor-free-binding-edit"] = {
            "signature": BINDING_ADJOINT_SIGNATURE, "operation": "low-rank-correction"}
    binding_forward = index.find(signature=BINDING_FORWARD_SIGNATURE)
    if binding_forward:
        assert len(binding_forward) == 2
        real_queries["forward-binding-edit"] = {
            "signature": BINDING_FORWARD_SIGNATURE, "operation": "protected-score-nullspace"}
    probe_search = index.find(signature=MOTIF_PROBE_SIGNATURE)
    if probe_search:
        assert len(probe_search) == 2
        real_queries["attention-probe-screen"] = {
            "signature": MOTIF_PROBE_SIGNATURE, "operation": "bounded-probe-noise"}
    adaptive = index.find(signature=ADAPTIVE_PROBE_SIGNATURE)
    if adaptive:
        assert len(adaptive) == 2
        real_queries["adaptive-attention-probe"] = {
            "signature": ADAPTIVE_PROBE_SIGNATURE, "operation": "bayesian-probe-selection"}
    expanded = index.find(signature=EXPANDED_GRAMMAR_SIGNATURE)
    if expanded:
        assert all(len(row.tags) == 3 for row in expanded)
        real_queries["composed-attention"] = {
            "signature": EXPANDED_GRAMMAR_SIGNATURE,
            "operation": "shared-state-plus-weighted-branches",
            "tags": ("branch:cube",)}
    coupled = index.find(signature=COUPLED_GRAMMAR_SIGNATURE)
    if coupled:
        assert any("factor-real-affine" in row.operations for row in coupled)
        real_queries["factorable-coupled-attention"] = {
            "signature": COUPLED_GRAMMAR_SIGNATURE, "operation": "factor-real-affine"}
    gate_learning = index.find(signature=GATE_LEARNING_SIGNATURE)
    if gate_learning:
        assert len(gate_learning) == 3
        real_queries["multiplicative-gate-learning"] = {
            "signature": GATE_LEARNING_SIGNATURE, "operation": "affine-gate-product"}
    qwen_gate = index.find(signature=QWEN_GATE_TRANSPORT_SIGNATURE)
    if qwen_gate:
        assert len(qwen_gate) == 2
        real_queries["local-qwen-gate-transport"] = {
            "signature": QWEN_GATE_TRANSPORT_SIGNATURE, "operation": "opposing-port-rescale"}
    curvature = index.find(signature=QWEN_CURVATURE_SIGNATURE)
    if curvature:
        assert len(curvature) == 2
        real_queries["local-qwen-curvature"] = {
            "signature": QWEN_CURVATURE_SIGNATURE, "operation": "finite-midpoint-replay"}
    mlp_midpoint = index.find(signature=QWEN_MLP_MIDPOINT_SIGNATURE)
    if mlp_midpoint:
        assert len(mlp_midpoint) == 1
        real_queries["local-qwen-mlp-midpoint"] = {
            "signature": QWEN_MLP_MIDPOINT_SIGNATURE, "operation": "finite-component-removal"}
    gate_transfer = index.find(signature=GATED_MODEL_TRANSFER_SIGNATURE)
    if gate_transfer:
        assert len(gate_transfer) == 2
        real_queries["local-gated-model-transfer"] = {
            "signature": GATED_MODEL_TRANSFER_SIGNATURE, "operation": "finite-component-removal"}
    gate_composition = index.find(signature=QWEN_EDIT_COMPOSITION_SIGNATURE)
    if gate_composition:
        assert len(gate_composition) == 1
        real_queries["local-qwen-edit-composition"] = {
            "signature": QWEN_EDIT_COMPOSITION_SIGNATURE,
            "operation": "gate-effect-compensation"}
    three_gate = index.find(signature=QWEN_THREE_GATE_SIGNATURE)
    if three_gate:
        assert len(three_gate) == 1
        real_queries["local-qwen-three-gate"] = {
            "signature": QWEN_THREE_GATE_SIGNATURE, "operation": "local-three-edit-prediction"}
    gate_quadrature = index.find(signature=QWEN_GATE_QUADRATURE_SIGNATURE)
    if gate_quadrature:
        assert len(gate_quadrature) == 1
        real_queries["local-qwen-gate-quadrature"] = {
            "signature": QWEN_GATE_QUADRATURE_SIGNATURE, "operation": "midpoint-path-integration"}
    token_relays = index.find(signature=QWEN_TOKEN_RELAYS_SIGNATURE)
    if token_relays:
        assert len(token_relays) == 1
        real_queries["local-qwen-token-relays"] = {
            "signature": QWEN_TOKEN_RELAYS_SIGNATURE, "operation": "position-conditioned-attention-cut"}
    head_relay = index.find(signature=QWEN_HEAD_RELAY_SIGNATURE)
    if head_relay:
        assert len(head_relay) == 1
        real_queries["local-qwen-head-relay"] = {
            "signature": QWEN_HEAD_RELAY_SIGNATURE, "operation": "attention-weight-value-split"}
    one_token_attention = index.find(signature=QWEN_ONE_TOKEN_ATTENTION_SIGNATURE)
    if one_token_attention:
        assert len(one_token_attention) == 1
        real_queries["local-qwen-one-token-attention"] = {
            "signature": QWEN_ONE_TOKEN_ATTENTION_SIGNATURE, "operation": "single-source-odds-update"}
    attention_composition = index.find(signature=ATTENTION_COMPOSITION_SIGNATURE)
    if attention_composition:
        real_queries["local-attention-composition"] = {
            "signature": ATTENTION_COMPOSITION_SIGNATURE, "operation": "shared-softmax-normalization"}
    gpt2_composition = index.find(signature=ATTENTION_COMPOSITION_SIGNATURE, tags=("model:gpt2",))
    if gpt2_composition:
        assert len(gpt2_composition) == 2
        real_queries["local-gpt2-attention-composition"] = {
            "signature": ATTENTION_COMPOSITION_SIGNATURE, "tags": ("model:gpt2",)}
    query_moments = index.find(signature=QUERY_MOMENTS_SIGNATURE)
    if query_moments:
        assert len(query_moments) == 2
        real_queries["local-gpt2-query-moments"] = {
            "signature": QUERY_MOMENTS_SIGNATURE, "operation": "query-value-covariance"}
    query_learning = index.find(signature=QUERY_LEARNING_SIGNATURE)
    if query_learning:
        assert len(query_learning) == 1
        real_queries["local-gpt2-query-learning"] = {
            "signature": QUERY_LEARNING_SIGNATURE, "operation": "held-out-query-transfer"}
    query_protection = index.find(signature=QUERY_PROTECTION_SIGNATURE)
    if query_protection:
        assert len(query_protection) == 1
        real_queries["local-gpt2-query-protection"] = {
            "signature": QUERY_PROTECTION_SIGNATURE, "operation": "full-vocabulary-preservation"}
    for model in ("gpt2", "qwen"):
        sequence_query = {
            "signature": QUERY_SEQUENCE_SIGNATURE, "operation": "held-out-task-retention", "tags": (f"model:{model}",)}
        query_sequence = index.find(**sequence_query)
        if query_sequence:
            assert len(query_sequence) == 1
            real_queries[f"local-{model}-query-sequence"] = sequence_query
    query_routing = index.find(signature=QUERY_ROUTING_SIGNATURE)
    if query_routing:
        assert len(query_routing) == 2
        real_queries["local-query-routing"] = {
            "signature": QUERY_ROUTING_SIGNATURE, "operation": "false-activation-audit"}
    incremental_routing = index.find(signature=INCREMENTAL_QUERY_ROUTING_SIGNATURE)
    if incremental_routing:
        assert len(incremental_routing) == 2
        real_queries["local-query-routing-incremental"] = {
            "signature": INCREMENTAL_QUERY_ROUTING_SIGNATURE, "operation": "ridge-sufficient-statistics"}
    routing_support = index.find(signature=QUERY_ROUTING_SUPPORT_SIGNATURE)
    if routing_support:
        assert len(routing_support) == 2
        real_queries["local-query-routing-support"] = {
            "signature": QUERY_ROUTING_SUPPORT_SIGNATURE, "operation": "open-set-veto"}
    paraphrase_support = index.find(signature=QUERY_PARAPHRASE_SUPPORT_SIGNATURE)
    if paraphrase_support:
        assert len(paraphrase_support) == 2
        real_queries["local-query-paraphrase-support"] = {
            "signature": QUERY_PARAPHRASE_SUPPORT_SIGNATURE, "operation": "template-subspace-projection"}
    relative_ablation = index.find(signature=QUERY_RELATIVE_ABLATION_SIGNATURE)
    if relative_ablation:
        assert len(relative_ablation) == 2
        real_queries["local-query-relative-ablation"] = {
            "signature": QUERY_RELATIVE_ABLATION_SIGNATURE, "operation": "matched-suffix-audit"}
    for name, signature, operation, expected in (
        ("natural-stories-reading", NATURAL_STORIES_SIGNATURE, "held-out-log-rt", 2),
        ("functional-geometry", FUNCTIONAL_GEOMETRY_SIGNATURE, "affine-response-interval", 2),
        ("alignment-replication", ALIGNMENT_REPLICATION_SIGNATURE, "matched-spectrum-replication", 1),
        ("verified-proposals", VERIFIED_PROPOSALS_SIGNATURE, "independent-witness-verification", 1),
        ("dependency-repair", DEPENDENCY_REPAIR_SIGNATURE, "bounded-dependent-recomputation", 1),
        ("catalogue-acquisition", CATALOGUE_ACQUISITION_SIGNATURE, "acquisition-budget-ablation", 1),
        ("semantic-compilation", SEMANTIC_COMPILATION_SIGNATURE, "scope-tree-decoding", 2),
        ("crossed-edit-diagnosis", CROSSED_EDIT_DIAGNOSIS_SIGNATURE, "historical-forced-failure-replay", 2),
        ("refinement-repair", REFINEMENT_REPAIR_SIGNATURE, "selective-repair", 2),
        ("routing-alignment", ROUTING_ALIGNMENT_SIGNATURE, "causal-noise-alignment", 1),
    ):
        matches = index.find(signature=signature)
        if matches:
            assert len(matches) == expected
            real_queries[name] = {"signature": signature, "operation": operation}
    for name, signature, operation in (
        ("computational-addressing", COMPUTATIONAL_ADDRESSING_SIGNATURE, "oracle-addressing"),
        ("continual-typed-workflow", TYPED_WORKFLOW_SIGNATURE, "typed-schedule-search"),
        ("continual-enrollment-scale", CONTINUAL_SCALE_SIGNATURE, "sequential-enrollment"),
        ("continual-edit-composition", CONTINUAL_COMPOSITION_SIGNATURE, "serial-native-token-composition"),
        ("continual-routing-word-order", CONTINUAL_ORDER_SIGNATURE, "token-multiset-collision"),
    ):
        matches = index.find(signature=signature)
        if matches:
            assert len(matches) == 2
            real_queries[name] = {"signature": signature, "operation": operation}
    factor_continual = index.find(signature=FACTOR_CONTINUAL_SIGNATURE)
    if factor_continual:
        assert len(factor_continual) == 2
        real_queries["local-factorized-continual"] = {
            "signature": FACTOR_CONTINUAL_SIGNATURE, "operation": "prospective-generation-audit"}
    output_aware_continual = index.find(signature=OUTPUT_AWARE_CONTINUAL_SIGNATURE)
    if output_aware_continual:
        assert len(output_aware_continual) == 2
        real_queries["local-output-aware-continual"] = {
            "signature": OUTPUT_AWARE_CONTINUAL_SIGNATURE, "operation": "forced-generation-audit"}
    motif_continual = index.find(signature=MOTIF_CONTINUAL_SIGNATURE)
    if motif_continual:
        assert len(motif_continual) == 2
        real_queries["local-motif-continual"] = {
            "signature": MOTIF_CONTINUAL_SIGNATURE, "operation": "native-greedy-generation"}
    instruction_probe = index.find(signature=QUERY_INSTRUCTION_PROBE_SIGNATURE)
    if instruction_probe:
        assert len(instruction_probe) == 2
        real_queries["local-query-instruction-probe"] = {
            "signature": QUERY_INSTRUCTION_PROBE_SIGNATURE, "operation": "held-out-task-family"}
    instruction_depth = index.find(signature=QUERY_INSTRUCTION_DEPTH_SIGNATURE)
    if instruction_depth:
        assert len(instruction_depth) == 2
        real_queries["local-query-instruction-depth"] = {
            "signature": QUERY_INSTRUCTION_DEPTH_SIGNATURE, "operation": "threshold-free-pair-order"}
    instruction_position = index.find(signature=QUERY_INSTRUCTION_POSITION_SIGNATURE)
    if instruction_position:
        assert len(instruction_position) == 2
        real_queries["local-query-instruction-position"] = {
            "signature": QUERY_INSTRUCTION_POSITION_SIGNATURE, "operation": "aligned-position-ids"}
    instruction_interchange = index.find(signature=QUERY_INSTRUCTION_INTERCHANGE_SIGNATURE)
    if instruction_interchange:
        assert len(instruction_interchange) == 2
        real_queries["local-query-instruction-interchange"] = {
            "signature": QUERY_INSTRUCTION_INTERCHANGE_SIGNATURE, "operation": "activation-interchange"}
    instruction_output = index.find(signature=QUERY_INSTRUCTION_OUTPUT_SIGNATURE)
    if instruction_output:
        assert len(instruction_output) == 2
        real_queries["local-query-instruction-output"] = {
            "signature": QUERY_INSTRUCTION_OUTPUT_SIGNATURE, "operation": "native-output-interchange"}
    instruction_subspace = index.find(signature=QUERY_INSTRUCTION_SUBSPACE_SIGNATURE)
    if instruction_subspace:
        assert len(instruction_subspace) == 2
        real_queries["local-query-instruction-subspace"] = {
            "signature": QUERY_INSTRUCTION_SUBSPACE_SIGNATURE, "operation": "held-out-donor-subspace"}
    output_subspace = index.find(signature=QUERY_OUTPUT_SUBSPACE_SIGNATURE)
    if output_subspace:
        assert len(output_subspace) == 2
        real_queries["local-query-output-subspace"] = {
            "signature": QUERY_OUTPUT_SUBSPACE_SIGNATURE, "operation": "output-gradient-projector"}
    query_correction = index.find(signature=QUERY_CORRECTION_SIGNATURE)
    if query_correction:
        assert len(query_correction) == 1
        real_queries["local-gpt2-query-correction"] = {
            "signature": QUERY_CORRECTION_SIGNATURE, "operation": "finite-margin-repair"}
    query_coverage = index.find(signature=QUERY_COVERAGE_SIGNATURE)
    if query_coverage:
        assert len(query_coverage) == 1
        real_queries["local-gpt2-query-coverage"] = {
            "signature": QUERY_COVERAGE_SIGNATURE, "operation": "held-out-gradient-coverage"}
    query_alignment = index.find(signature=QUERY_ALIGNMENT_SIGNATURE)
    if query_alignment:
        assert len(query_alignment) == 1
        real_queries["local-gpt2-query-alignment"] = {
            "signature": QUERY_ALIGNMENT_SIGNATURE, "operation": "update-aligned-calibration"}
    # Starting from a witnessed row makes the typed multi-selector query a hit.
    rows = fixture(args.size)
    anchor = rows[len(rows)//2]
    scan_queries = {
        "typed-intersection": {"signature": anchor.signature, "family": anchor.family,
                               "operation": anchor.operations[1], "tags": (anchor.tags[0],)},
        "type-only": {"signature": anchor.signature},
        "broad-family": {"family": anchor.family},
        "broad-family-limit": {"family": anchor.family, "limit": 5},
        "missing-family": {"family": "does-not-exist"},
    }
    report = {
        "scope": "single-process warm CPython lookups, including returned tuple",
        "python": platform.python_version(), "machine": platform.platform(),
        "samples": args.samples, "lookups_per_sample": args.repeat,
        "catalog_sha256": index.fingerprint(), "transfer_query_checks": transfer_counts,
        "evidence_record_families": dict(Counter(row.family for row in actual)),
        "evidence": benchmark(actual, real_queries, args.samples, args.repeat),
        "synthetic_scaling_fixture": benchmark(rows, scan_queries, args.samples, args.repeat),
    }
    output = json.dumps(report, indent=2)+"\n"
    if args.write:
        (EVIDENCE / "motif-index-benchmark.json").write_text(output, encoding="utf-8", newline="\n")
    print(output, end="")


if __name__ == "__main__":
    main()
