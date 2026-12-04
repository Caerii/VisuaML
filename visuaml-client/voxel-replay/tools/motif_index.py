"""Type and capability lookup over evidence-backed VisuaML motifs."""

from collections import defaultdict
from dataclasses import astuple, dataclass
from hashlib import sha256
import json
from pathlib import Path
from types import MappingProxyType

EVIDENCE = Path(__file__).resolve().parents[1] / "evidence"
PERIODIC_RECEIPT = "motif-index-periodic-evidence.json"
TRAINED_OBSERVABLE_RECEIPT = "trained-observable-signature.json"
OBSERVABLE_SIGNATURE = ("phase:anchored", "input:two-lanes-and-affine-constant",
                        "->", "observation:trained-switch-first-two-lanes")
PLANAR_RECEIPT = "planar-tensor-price.json"
SPECTRAL_RECEIPT = "spectral-composition.json"
LEARNING_RECEIPT = "learning-motif-transport.json"
OPTIMIZER_RECEIPT = "optimizer-basis-transport.json"
RING_LEARNING_RECEIPT = "ring-learning-components.json"
RING_LEARNING_SIGNATURE = ("f64[examples,ring-tokens,channels]", "weights:reflection-equivariant",
                           "->", "prediction:reflection-even-plus-odd")
DEMONSTRATION_ROUTING_RECEIPT = "ring-context-routing.json"
DEMONSTRATION_ROUTING_SIGNATURE = ("observations:aligned-reflection-difference", "noise:pointwise-bounded",
                                   "->", "route:directional-or-unresolved")
RING_SCOPE_RECEIPT = "ring-scope-discovery.json"
RING_SCOPE_SIGNATURE = ("intervention:single-ring-token", "observation:reflection-odd",
                        "->", "evidence:nonlocal-dependency")
INTERACTION_RECEIPT = "interaction-motif-discovery.json"
INTERACTION_SIGNATURE = ("intervention:anchored-subsets", "noise:pointwise-bounded",
                         "->", "evidence:mixed-input-interaction")
TENSOR_FACTOR_RECEIPT = "tensor-factor-transfer.json"
TENSOR_FACTOR_SIGNATURE = ("f64:left-port[-1,1]", "f64:right-port[-1,1]",
                           "->", "features:separable-factor-spaces")
FACTOR_LEARNING_RECEIPT = "factor-learning-bias.json"
FACTOR_LEARNING_SIGNATURE = ("f64[point,coordinate:2]", "probe:anchored-response-spectrum",
                             "->", "evidence:coordinate-sensitive-learning")
RECURRENT_POLAR_RECEIPT = "recurrent-polar-motifs.json"
RECURRENT_POLAR_SIGNATURE = ("f64[state:plane]", "f64:control", "->", "evidence:radius-and-phase")
RECURRENT_ROLLBACK_RECEIPT = "recurrent-rollback-motifs.json"
GUARDED_ROLLBACK_RECEIPT = "guarded-recurrent-rollback.json"
NATIVE_ROLLBACK_RECEIPTS = {
    "qwen3.5-0.8b": "local-qwen3.5-0.8b-base-rollback-directions-cuda.json",
    "qwen3.5-2b": "local-qwen3.5-2b-base-rollback-directions-cuda.json",
}
RECURRENT_ROLLBACK_SIGNATURE = ("f64[recurrent-state]", "edit:writable-port", "future:fixed-inputs",
                                "->", "evidence:partial-reset-output-residue")
PIECEWISE_TRANSITION_RECEIPT = "piecewise-motif-discovery.json"
PIECEWISE_TRANSITION_SIGNATURE = ("f64[state:2]", "f64:control", "probe:boundary-normal",
                                  "->", "evidence:local-transition-and-boundary")
RECURRENT_LINE_RECEIPT = "recurrent-line-regions.json"
RECURRENT_LINE_READOUT_RECEIPT = "recurrent-line-readout.json"
CLOSED_RECURRENT_BLOCK_RECEIPT = "closed-recurrent-blocks.json"
CLOSED_RECURRENT_BASELINE_RECEIPT = "closed-recurrent-baselines.json"
RECURRENT_ATTRACTOR_RECEIPT = "recurrent-attractors.json"
RECURRENT_ATTRACTOR_SENSITIVITY_RECEIPT = "recurrent-attractor-sensitivity.json"
ATTRACTOR_DISPATCH_RECEIPT = "attractor-dispatch.json"
QWEN_DELTA_READ_PROGRAM_RECEIPTS = ("local-qwen-delta-read-program-08b.json", "local-qwen-delta-read-program-2b.json")
QWEN_DELTA_DOWNSTREAM_RECEIPTS = ("local-qwen-delta-downstream-guards-08b.json",
                                 "local-qwen-delta-downstream-guards-2b.json")
QWEN_GUARD_REFINEMENT_RECEIPTS = ("local-qwen-guard-refinement-08b.json", "local-qwen-guard-refinement-2b.json")
QWEN_GUARD_BANK_RECEIPTS = ("local-qwen-guard-bank-08b.json", "local-qwen-guard-bank-2b.json")
QWEN_ONE_PASS_RECEIPTS = ("local-qwen-one-pass-guards-08b.json", "local-qwen-one-pass-guards-2b.json")
QWEN_GUARD_CASCADE_RECEIPTS = ("local-qwen-guard-cascade-08b.json", "local-qwen-guard-cascade-2b.json")
QWEN_CACHE_FORK_RECEIPTS = ("local-qwen-cache-forks-08b.json", "local-qwen-cache-forks-2b.json")
QWEN_BATCHED_CACHE_FORK_RECEIPTS = ("local-qwen-batched-cache-forks-08b.json", "local-qwen-batched-cache-forks-2b.json")
QWEN_SEGMENTED_ATTENTION_RECEIPTS = ("local-qwen-segmented-attention-08b.json", "local-qwen-segmented-attention-2b.json")
QWEN_SHARED_TRUNK_RECEIPTS = ("local-qwen-shared-trunk-08b.json", "local-qwen-shared-trunk-2b.json")
QWEN_GROUPED_TRUNK_RECEIPTS = ("local-qwen-grouped-trunk-08b.json", "local-qwen-grouped-trunk-2b.json")
DELTA_READ_PROGRAM_SIGNATURE = ("state:key-by-value", "writes:fixed-gated-delta",
                                "queries:time-indexed", "->", "evidence:affine-read-map")
RECURRENT_ATTRACTOR_SIGNATURE = ("state:full-dimensional-box", "control:periodic",
                                 "->", "evidence:affine-return-map")
RECURRENT_GATE_LEARNING_RECEIPT = "recurrent-gate-learning.json"
RECURRENT_FEATURE_SOLVE_RECEIPT = "recurrent-feature-solve.json"
RECURRENT_BOUNDARY_TRANSFER_RECEIPT = "recurrent-boundary-transfer.json"
ADAPTIVE_BOUNDARY_TRANSFER_RECEIPT = "adaptive-boundary-transfer.json"
BOUNDARY_TRANSFER_TRIAGE_RECEIPT = "boundary-transfer-triage.json"
BOUNDARY_ANCHOR_RECEIPT = "boundary-anchor-alignment.json"
ACTIVE_BOUNDARY_ANCHOR_RECEIPT = "active-boundary-anchors.json"
NONLINEAR_BOUNDARY_ANCHOR_RECEIPT = "nonlinear-boundary-alignment.json"
ACTIVE_CURVATURE_ANCHOR_RECEIPT = "active-curvature-anchors.json"
CALIBRATED_GATE_RECEIPT = "calibrated-gate-rollouts.json"
GATE_REVISION_REPAIR_RECEIPT = "gate-revision-repair.json"
GATE_CALIBRATION_SIGNATURE = ("score:transferred-gate-margin", "labels:receiver-branch",
                              "calibration:whole-episodes", "->", "evidence:selective-rollout")
BOUNDARY_ANCHOR_SIGNATURE = ("paired:receiver-state-and-source-score", "feature:learned-boundary-direction",
                             "->", "evidence:audited-direction-pullback")
BOUNDARY_TRANSFER_SIGNATURE = ("feature:learned-boundary-direction", "chart:source-from-receiver",
                               "observations:receiver-transitions", "->", "evidence:held-out-rollout-transfer")
RECURRENT_LINE_SIGNATURE = ("rational:initial-state-line", "rational:fixed-control-schedule",
                            "->", "evidence:exact-affine-state-regions")
LATENT_GEOMETRY_RECEIPT = "latent-polar-geometry.json"
LATENT_GEOMETRY_SIGNATURE = ("f64[latent:plane]", "probe:origin-jacobian",
                             "->", "evidence:validated-polar-chart")
BINDING_INTERACTION_RECEIPT = "local-binding-interactions.json"
BINDING_INTERACTION_SIGNATURE = ("prompt:matched-name-quartet", "intervention:last-token-residual",
                                 "->", "evidence:paired-name-logit-margin")
BINDING_GRADIENT_RECEIPT = "local-binding-gradients.json"
BINDING_GRADIENT_SIGNATURE = ("prompt:matched-name-quartet", "probe:fixed-prefix-score-gradient",
                              "->", "evidence:context-dependent-intervention")
QWEN_HEAD_RELAY_RECEIPT = "local-qwen-head-relay.json"
QWEN_HEAD_RELAY_SIGNATURE = ("state:qwen-readout-attention-heads", "probe:independent-keys-and-values",
                             "->", "evidence:causal-relay-and-head-replay")
QWEN_ONE_TOKEN_ATTENTION_RECEIPT = "local-qwen-one-token-attention.json"
QWEN_ONE_TOKEN_ATTENTION_SIGNATURE = ("state:fixed-query-softmax-attention", "edit:affine-single-token",
                                     "->", "evidence:finite-attention-replay")
QWEN_ATTENTION_COMPOSITION_RECEIPT = "local-qwen-attention-composition.json"
GPT2_ATTENTION_COMPOSITION_RECEIPT = "local-gpt2-attention-composition.json"
GPT2_QUERY_MOMENTS_RECEIPT = "local-gpt2-query-moments.json"
GPT2_QUERY_LEARNING_RECEIPT = "local-gpt2-query-learning.json"
GPT2_QUERY_PROTECTION_RECEIPT = "local-gpt2-query-protection.json"
GPT2_QUERY_SEQUENCE_RECEIPT = "local-gpt2-query-sequence.json"
QWEN_QUERY_SEQUENCE_RECEIPT = "local-qwen-query-sequence.json"
QUERY_ROUTING_RECEIPT = "local-query-routing.json"
INCREMENTAL_QUERY_ROUTING_RECEIPT = "local-query-routing-incremental.json"
QUERY_ROUTING_SUPPORT_RECEIPT = "local-query-routing-support.json"
QUERY_PARAPHRASE_SUPPORT_RECEIPT = "local-query-routing-paraphrase-support.json"
QUERY_RELATIVE_ABLATION_RECEIPT = "local-query-routing-relative-ablation.json"
NATURAL_STORIES_RECEIPT = "local-natural-stories-reading.json"
FUNCTIONAL_GEOMETRY_RECEIPT = "local-functional-geometry.json"
ALIGNMENT_REPLICATION_RECEIPT = "local-alignment-replication.json"
VERIFIED_PROPOSALS_RECEIPT = "local-verified-proposals.json"
DEPENDENCY_REPAIR_RECEIPT = "local-certificate-dependency-repair.json"
CATALOGUE_ACQUISITION_RECEIPT = "local-catalogue-acquisition.json"
SEMANTIC_COMPILATION_RECEIPT = "local-semantic-compilation.json"
CROSSED_EDIT_DIAGNOSIS_RECEIPT = "local-crossed-edit-diagnosis.json"
REFINEMENT_REPAIR_RECEIPT = "local-refinement-repair.json"
ROUTING_ALIGNMENT_RECEIPT = "local-routing-alignment.json"
COMPUTATIONAL_ADDRESSING_RECEIPT = "local-computational-addressing-crossed.json"
TYPED_WORKFLOW_RECEIPT = "local-continual-typed-workflow.json"
CONTINUAL_SCALE_RECEIPT = "local-continual-enrollment-scale.json"
CONTINUAL_COMPOSITION_RECEIPT = "local-continual-edit-composition.json"
CONTINUAL_ORDER_RECEIPT = "local-continual-routing-word-order.json"
FACTOR_CONTINUAL_RECEIPT = "local-factorized-continual.json"
OUTPUT_AWARE_CONTINUAL_RECEIPT = "local-output-aware-continual.json"
MOTIF_CONTINUAL_RECEIPT = "local-motif-continual-learning.json"
QUERY_INSTRUCTION_PROBE_RECEIPT = "local-query-instruction-probe.json"
QUERY_INSTRUCTION_DEPTH_RECEIPT = "local-query-instruction-depth.json"
QUERY_INSTRUCTION_POSITION_RECEIPT = "local-query-instruction-position.json"
QUERY_INSTRUCTION_INTERCHANGE_RECEIPT = "local-query-instruction-interchange.json"
QUERY_INSTRUCTION_OUTPUT_RECEIPT = "local-query-instruction-output.json"
QUERY_INSTRUCTION_SUBSPACE_RECEIPT = "local-query-instruction-subspace.json"
QUERY_OUTPUT_SUBSPACE_RECEIPT = "local-query-instruction-output-subspace.json"
QUERY_OUTPUT_SUBSPACE_SIGNATURE = ("state:late-fragment-residual", "edit:output-aware-rank-four-projector",
                                   "->", "evidence:held-out-native-output-transfer")
QUERY_INSTRUCTION_SUBSPACE_SIGNATURE = ("state:late-fragment-residual", "edit:low-rank-donor-contrast",
                                         "->", "evidence:finite-native-output-components")
QUERY_INSTRUCTION_OUTPUT_SIGNATURE = ("state:aligned-fragment-residual", "edit:paired-activation-swap",
                                       "->", "evidence:native-next-token-change")
QUERY_INSTRUCTION_INTERCHANGE_SIGNATURE = ("state:aligned-instruction-residual", "edit:paired-activation-swap",
                                            "->", "evidence:downstream-instruction-readout")
QUERY_INSTRUCTION_POSITION_SIGNATURE = ("state:aligned-residual-readout", "probe:answer-quote-contrast",
                                         "->", "evidence:absolute-position-control")
QUERY_INSTRUCTION_DEPTH_SIGNATURE = ("state:residual-by-depth-and-position", "probe:answer-quote-contrast",
                                      "->", "evidence:held-out-instruction-readability")
NATURAL_STORIES_SIGNATURE = ("stimulus:corrected-natural-stories", "edit:context-residual",
                             "audit:held-out-reading-time")
FUNCTIONAL_GEOMETRY_SIGNATURE = ("port:local-neural-intervention", "audit:affine-gain-interval",
                                 "control:matched-rank-one-alignment")
ALIGNMENT_REPLICATION_SIGNATURE = ("model:gaussian-routing", "control:matched-spectrum",
                                    "audit:multi-seed-class-prior-replication")
VERIFIED_PROPOSALS_SIGNATURE = ("proposal:trained-subset-mask", "verifier:independent-integer-sum",
                                "fallback:complete-search")
DEPENDENCY_REPAIR_SIGNATURE = ("state:checked-dependency-graph", "fault:cached-certificate",
                               "recovery:bounded-descendant-repair")
CATALOGUE_ACQUISITION_SIGNATURE = ("source:frozen-typed-and-repair-motifs", "control:matched-training",
                                   "audit:held-out-acquisition-budget")
SEMANTIC_COMPILATION_SIGNATURE = ("scope:nested-execution-tree", "control:frozen-grammar",
                                  "audit:native-edit-localization")
CROSSED_EDIT_DIAGNOSIS_SIGNATURE = ("evidence:immutable-crossed-confirmation", "control:forced-native-token",
                                    "audit:output-competition")
REFINEMENT_REPAIR_SIGNATURE = ("contract:declared-input-output-relation", "fault:same-type-or-incompatible",
                               "execution:verified-local-repair")
ROUTING_ALIGNMENT_SIGNATURE = ("state:gaussian-nearest-prototype", "control:equal-covariance-spectrum",
                               "edit:noise-axis-alignment")
COMPUTATIONAL_ADDRESSING_SIGNATURE = ("state:layer-specific-policy-prototypes", "control:oracle-action-and-identity",
                                     "audit:selective-native-execution")
TYPED_WORKFLOW_SIGNATURE = ("interface:typed-native-tokens", "plan:bounded-unique-chain",
                            "audit:intermediate-type-check")
CONTINUAL_SCALE_SIGNATURE = ("state:frozen-edit-bank", "audit:sequential-enrollment",
                             "control:target-scratch-and-irrelevant-motif")
CONTINUAL_COMPOSITION_SIGNATURE = ("edit:independent-readout-maps", "interface:native-generated-token",
                                   "audit:serial-composition")
CONTINUAL_ORDER_SIGNATURE = ("state:contextual-residual-by-depth", "control:identical-token-multiset",
                             "audit:order-sensitive-routing")
FACTOR_CONTINUAL_SIGNATURE = ("state:frozen-input-embeddings", "probe:matched-intent-and-policy-contrasts",
                              "edit:append-frozen-code-payload", "audit:prospective-generation")
OUTPUT_AWARE_CONTINUAL_SIGNATURE = ("state:final-hidden-activation", "edit:code-readout-span",
                                    "guard:development-calibrated-routing", "audit:forced-greedy-generation")
MOTIF_CONTINUAL_SIGNATURE = ("state:frozen-pre-edit-residual", "edit:append-query-bank-slot",
                            "guard:matched-quoted-requests", "audit:native-greedy-generation")
QUERY_INSTRUCTION_PROBE_SIGNATURE = ("state:pre-edit-residual", "probe:paired-instruction-contrast",
                                      "->", "evidence:cross-task-operation-routing")
QUERY_RELATIVE_ABLATION_SIGNATURE = ("state:pre-edit-residual", "guard:relative-task-evidence",
                                     "->", "evidence:matched-suffix-routing")
QUERY_PARAPHRASE_SUPPORT_SIGNATURE = ("state:pre-edit-residual", "guard:paraphrase-aware-class-support",
                                      "->", "evidence:template-transfer-and-open-set-routing")
QUERY_ROUTING_SUPPORT_SIGNATURE = ("state:pre-edit-residual", "guard:class-conditional-reference-support",
                                   "->", "evidence:open-set-routing-rejection")
INCREMENTAL_QUERY_ROUTING_SIGNATURE = ("state:fixed-residual-feature-map", "edit:append-task-route",
                                      "->", "evidence:incremental-routing-and-retention")
QUERY_ROUTING_SIGNATURE = ("state:pre-edit-residual", "edit:task-specific-query-bank",
                           "->", "evidence:held-out-routing-and-false-activation")
GPT2_QUERY_CORRECTION_RECEIPT = "local-gpt2-query-correction.json"
GPT2_QUERY_COVERAGE_RECEIPT = "local-gpt2-query-coverage.json"
GPT2_QUERY_ALIGNMENT_RECEIPT = "local-gpt2-query-alignment.json"
QUERY_ALIGNMENT_SIGNATURE = ("state:cumulative-query-edits", "guard:proposed-update-overlap",
                             "->", "evidence:directional-task-retention")
QUERY_COVERAGE_SIGNATURE = ("state:cumulative-query-edits", "guard:equal-rank-calibration-subsets",
                            "->", "evidence:held-out-margin-coverage")
QUERY_CORRECTION_SIGNATURE = ("state:cumulative-query-edits", "guard:previous-task-margin-residuals",
                              "->", "evidence:finite-sequential-correction")
QUERY_SEQUENCE_SIGNATURE = ("state:cumulative-query-edits", "guard:previous-task-margin-jacobians",
                            "->", "evidence:held-out-task-retention")
QUERY_PROTECTION_SIGNATURE = ("task:two-name-margin", "guard:unrelated-next-token-distribution",
                              "->", "evidence:held-out-query-preservation")
QUERY_LEARNING_SIGNATURE = ("state:pretrained-query-and-fixed-keys-values", "task:two-name-margin",
                            "->", "evidence:shared-query-update-transfer")
QUERY_MOMENTS_SIGNATURE = ("state:fixed-keys-and-values", "edit:query-direction",
                           "->", "evidence:directional-attention-moments")
ATTENTION_COMPOSITION_SIGNATURE = ("state:fixed-query-softmax-attention", "edit:independent-affine-token-edits",
                                  "->", "evidence:shared-normalization-interactions")
QWEN_ATTENTION_COMPOSITION_SIGNATURE = ATTENTION_COMPOSITION_SIGNATURE
QWEN_TOKEN_RELAYS_RECEIPT = "local-qwen-token-relays.json"
QWEN_TOKEN_RELAYS_SIGNATURE = ("state:qwen-token-local-gate-edits", "probe:conditional-attention-cut",
                               "->", "evidence:cross-token-score-relay")
QWEN_GATE_QUADRATURE_RECEIPT = "local-qwen-gate-quadrature.json"
QWEN_GATE_QUADRATURE_SIGNATURE = ("state:qwen-mixed-gate-input", "probe:integrated-directional-derivatives",
                                  "->", "evidence:finite-gate-prediction")
QWEN_THREE_GATE_RECEIPT = "local-qwen-three-gate.json"
QWEN_THREE_GATE_SIGNATURE = ("state:qwen-three-gate-edits", "probe:third-order-conditional-contrast",
                             "->", "evidence:local-jacobian-hessian-correction")
QWEN_EDIT_COMPOSITION_RECEIPT = "local-qwen-edit-composition.json"
QWEN_EDIT_COMPOSITION_SIGNATURE = ("state:qwen-staged-gate-edits", "probe:frozen-and-recomputed-edit",
                                    "->", "evidence:cross-layer-edit-composition")
GATED_MODEL_TRANSFER_RECEIPT = "local-gated-model-transfer.json"
GATED_MODEL_TRANSFER_SIGNATURE = ("state:pretrained-gated-feedforward", "probe:finite-midpoint-allocation",
                                 "->", "evidence:cross-architecture-gate-transport")
QWEN_MLP_MIDPOINT_RECEIPT = "local-qwen-mlp-midpoint.json"
QWEN_MLP_MIDPOINT_SIGNATURE = ("state:qwen-gated-mlp-midpoint", "probe:remove-product-component",
                                "->", "evidence:score-and-channel-transport")
QWEN_CURVATURE_RECEIPT = "local-qwen-curvature-transport.json"
QWEN_CURVATURE_SIGNATURE = ("state:qwen-opposed-residual-trajectories", "probe:transported-midpoint",
                            "->", "evidence:downstream-curvature-by-stage")
QWEN_GATE_TRANSPORT_RECEIPT = "local-qwen-gate-transport.json"
QWEN_GATE_TRANSPORT_SIGNATURE = ("state:qwen-gated-mlp", "probe:opposing-and-reciprocal-scales",
                                  "->", "evidence:local-product-and-score-transport")
GATE_LEARNING_RECEIPT = "multiplicative-gate-learning.json"
GATE_LEARNING_SIGNATURE = ("motif:affine-gate-product", "update:shared-or-independent-gate-input",
                            "->", "evidence:gate-splitting-learning")
COUPLED_GRAMMAR_RECEIPT = "motif-coupled-grammar.json"
COUPLED_GRAMMAR_SIGNATURE = ("state:token-channel-array", "composition:additive-or-multiplicative",
                             "->", "evidence:verified-branch-structure")
EXPANDED_GRAMMAR_RECEIPT = "motif-grammar-expansion.json"
EXPANDED_GRAMMAR_SIGNATURE = ("state:token-channel-array", "branches:two-additive-motifs",
                               "->", "evidence:verified-composed-update")
ADAPTIVE_PROBE_RECEIPT = "adaptive-motif-probes.json"
ADAPTIVE_PROBE_SIGNATURE = ("state:token-channel-array", "probe:sparse-adaptive-observation",
                            "->", "evidence:verified-attention-shortlist")
MOTIF_PROBE_RECEIPT = "motif-probe-search.json"
MOTIF_PROBE_SIGNATURE = ("state:token-channel-array", "probe:three-input-response",
                         "->", "evidence:attention-candidate-screen")
BINDING_FORWARD_RECEIPT = "local-binding-forward-probes.json"
BINDING_FORWARD_SIGNATURE = ("prompt:matched-name-quartet", "probe:finite-score-response",
                             "->", "evidence:constrained-activation-edit")
BINDING_ADJOINT_RECEIPT = "local-binding-adjoint.json"
BINDING_ADJOINT_SIGNATURE = ("prompt:matched-name-quartet", "features:normalization-gradient",
                             "->", "evidence:donor-free-score-edit")
CONTEXT_EDIT_RECEIPT = "local-context-gated-edits.json"
CONTEXT_EDIT_SIGNATURE = ("prompt:registered-entity", "scope:frozen-latent-classifier",
                          "->", "edit:optional-residual")
OPTIMIZER_SIGNATURE = ("parameters:channel-factors", "optimizer:stateful-checkpoint",
                       "->", "evidence:finite-learning-trace")
LEARNING_SIGNATURE = ("parameters:channel-factors", "optimizer:full-batch-gradient-descent",
                      "->", "evidence:finite-learning-trace")
JACOBIAN_SIGNATURE = ("point:residual-state", "derivative:ordered-low-rank-factors",
                      "->", "spectrum:jacobian-singular-values")
PLANAR_SIGNATURE = ("placed:binary-wire-product", "target:planar-shared-label", "->", "proof:restriction-obstruction")
SWITCH_SIGNATURE = ("phase:bits4", "state:vector[mod17]", "->", "phase:bits4", "state:vector[mod17]")


@dataclass(frozen=True, slots=True)
class TransferScope:
    observer: str
    port: str
    evidence: str
    outcome: str
    observed_steps: int | None
    fit_steps: int | None = None
    tolerance: float | None = None
    radius: float | None = None
    arithmetic: str = "f64"

    def __post_init__(self):
        if not self.observer or not self.port or not self.arithmetic:
            raise ValueError("transfer evidence requires an observer, port, and arithmetic")
        kinds = {
            "finite-numeric": "match",
            "bounded-numeric-witness": "obstruction",
            "exact-invariant": "match",
            "exact-counterexample": "divergence",
        }
        if kinds.get(self.evidence) != self.outcome:
            raise ValueError("outcome does not match evidence kind")
        if self.evidence == "exact-invariant":
            if self.observed_steps is not None:
                raise ValueError("an exact invariant has unbounded observed scope")
        elif type(self.observed_steps) is not int or self.observed_steps < 1:
            raise ValueError("bounded evidence requires positive observed steps")


@dataclass(frozen=True, slots=True)
class MotifRecord:
    key: str
    family: str
    signature: tuple[str, ...]
    operations: tuple[str, ...]
    tags: tuple[str, ...] = ()
    source: str = ""
    transfer: TransferScope | None = None

    def __post_init__(self):
        if not isinstance(self.key, str) or not self.key or not isinstance(self.family, str) or not self.family:
            raise ValueError("key and family must be non-empty strings")
        if not isinstance(self.source, str):
            raise ValueError("source must be a string")
        if self.transfer is not None and not isinstance(self.transfer, TransferScope):
            raise ValueError("transfer must be a TransferScope")
        for name in ("signature", "operations", "tags"):
            raw = getattr(self, name)
            if isinstance(raw, str):
                raise ValueError(f"{name} must be a sequence of labels")
            labels = tuple(raw)
            if any(not isinstance(label, str) or not label for label in labels):
                raise ValueError(f"{name} must contain non-empty strings")
            object.__setattr__(self, name, labels)
        if not self.signature:
            raise ValueError("signature must describe at least one type")


class MotifIndex:
    """An immutable snapshot with exact selectors and stable ingestion order."""

    __slots__ = ("_records", "_by_key", "_postings")

    def __init__(self, records):
        self._records = tuple(records)
        by_key = {}
        postings = defaultdict(list)
        for index, record in enumerate(self.records):
            if record.key in by_key:
                raise ValueError(f"duplicate motif key: {record.key}")
            by_key[record.key] = record
            postings["signature", record.signature].append(index)
            postings["family", record.family].append(index)
            if record.transfer is not None:
                for selector in ("observer", "port", "outcome", "evidence", "arithmetic"):
                    postings[f"transfer:{selector}", getattr(record.transfer, selector)].append(index)
            for kind, labels in (("operation", record.operations), ("tag", record.tags)):
                for label in dict.fromkeys(labels):
                    postings[kind, label].append(index)
        self._by_key = MappingProxyType(by_key)
        self._postings = MappingProxyType({key: tuple(rows) for key, rows in postings.items()})

    @property
    def records(self):
        return self._records

    def fingerprint(self):
        """Hash selectors and source locators in this ingestion order."""
        digest = sha256(b"visuaml-motif-index-v2\n")
        for row in self.records:
            scope = astuple(row.transfer) if row.transfer is not None else None
            labels = (row.key, row.family, row.signature, row.operations, row.tags, row.source, scope)
            digest.update(json.dumps(labels, separators=(",", ":"), ensure_ascii=True).encode("ascii")+b"\n")
        return digest.hexdigest()

    def get(self, key):
        """Return the matching record or None."""
        return self._by_key.get(key)

    def find_transfer(self, *, observer, port, outcome=None, evidence=None, arithmetic=None, minimum_steps=None):
        """Find compatible evidence. Coverage filters apply only to positive claims."""
        if minimum_steps is not None and (outcome != "match" or type(minimum_steps) is not int or minimum_steps < 1):
            raise ValueError("minimum_steps requires a positive integer and outcome='match'")
        if not isinstance(observer, str) or not isinstance(port, str) or not observer or not port:
            raise ValueError("observer and port must be non-empty strings")
        filters = {"observer": observer, "port": port, "outcome": outcome, "evidence": evidence, "arithmetic": arithmetic}
        requested = [(field, value) for field, value in filters.items() if value is not None]
        selected = min((self._postings.get((f"transfer:{field}", value), ()) for field, value in requested),
                       key=len)
        found = []
        for index in selected:
            row = self.records[index]
            scope = row.transfer
            if all(getattr(scope, field) == value for field, value in requested) and (
                minimum_steps is None or scope.observed_steps is None or scope.observed_steps >= minimum_steps
            ):
                found.append(row)
        return tuple(found)

    def find(self, *, signature=None, family=None, operation=None, tags=(), limit=None):
        """Return records matching every supplied selector, in ingestion order."""
        if limit is not None and (type(limit) is not int or limit < 0):
            raise ValueError("limit must be a non-negative integer")
        if limit == 0:
            return ()
        if isinstance(signature, str) or isinstance(tags, str):
            raise ValueError("signature and tags must be sequences of labels")
        signature = tuple(signature) if signature is not None else None
        tags = tuple(tags)
        keys = [("tag", tag) for tag in dict.fromkeys(tags)]
        if signature is not None:
            keys.append(("signature", signature))
        if family is not None:
            keys.append(("family", family))
        if operation is not None:
            keys.append(("operation", operation))
        if not keys:
            return self.records[:limit]
        selected = min((self._postings.get(key, ()) for key in keys), key=len)
        if len(keys) == 1:
            return tuple(self.records[index] for index in selected[:limit])
        found = []
        for index in selected:
            row = self.records[index]
            if (signature is None or row.signature == signature) and (family is None or row.family == family) and (
                operation is None or operation in row.operations
            ) and all(tag in row.tags for tag in tags):
                found.append(row)
                if limit is not None and len(found) == limit:
                    break
        return tuple(found)


def _switch_record(key, template, source, *tags):
    guard, left, right = template
    return MotifRecord(key, "switched-dynamics", SWITCH_SIGNATURE,
                       (f"guard:{guard}", "affine-update", "modular-reduction"),
                       ("exact", f"branch-pair:{left}:{right}", *tags), source)


def _read(evidence, name):
    return json.loads((evidence / name).read_text(encoding="utf-8"))


def _accepted(trace):
    return bool(trace and trace[-1].get("certificate", {}).get("accepted") is True)


def _transfer_record(key, scope, source, *labels):
    tags = (f"observer:{scope.observer}", f"port:{scope.port}", f"evidence:{scope.evidence}",
            f"outcome:{scope.outcome}", *labels)
    return MotifRecord(key, "intervention-transfer", (f"edit:{scope.arithmetic}", "->", f"trace:{scope.arithmetic}[{scope.observer}]"),
                       ("intervention", "observation"), tags, source, scope)


def _numeric_transfer(root, path):
    receipt = _read(root, path)
    tolerance, replay_steps = receipt["match_tolerance"], receipt["horizon"]
    all_sensors, public = "two-public-and-private", "two-public"
    for case in receipt["cases"]:
        family, start = case["family"], case["phase"]
        key = f"{case['motif']}:{case['source']}:{case['target']}:{case['sample']}:{family}"
        source = f"{path}#cases:{key}"
        port = "restricted-public" if case["blocked_coordinate"] is not None else "public"
        qualifiers = (f"fixture:{family}", f"phase:{start}", f"target-port-width:{case['port_width']}")
        if case["blocked_coordinate"] is not None:
            qualifiers += (f"blocked-coordinate:{case['blocked_coordinate']}",)
        final = case["runs"][-1]
        if max(final["fit_max_error"], final["heldout_max_error"]) < tolerance:
            scope = TransferScope(all_sensors, port, "finite-numeric", "match", replay_steps,
                                  final["fit_steps"], tolerance)
            yield _transfer_record(f"observable:{key}:full", scope, source, *qualifiers)
        else:
            witness = next((run for run in case["runs"] if run["obstruction"] is not None), None)
            if witness is not None:
                scope = TransferScope(all_sensors, port, "bounded-numeric-witness", "obstruction",
                                      witness["fit_steps"], witness["fit_steps"], tolerance,
                                      receipt["witness_port_radius"])
                yield _transfer_record(f"observable:{key}:witness", scope,
                                       f"{source}:fit:{witness['fit_steps']}", *qualifiers)
            if final["public_max_error"] < tolerance:
                scope = TransferScope(public, port, "finite-numeric", "match", replay_steps,
                                      final["fit_steps"], tolerance)
                yield _transfer_record(f"observable:{key}:projection", scope, source, *qualifiers)
        wider = case["wider_port"]
        if wider is not None and max(wider["fit_max_error"], wider["heldout_max_error"]) < tolerance:
            scope = TransferScope(all_sensors, "public", "finite-numeric", "match", replay_steps,
                                  final["fit_steps"], tolerance)
            opened = (f"fixture:{family}", f"phase:{start}", f"target-port-width:{case['port_width']+1}",
                      f"opened-coordinate:{case['blocked_coordinate']}")
            yield _transfer_record(f"observable:{key}:opened-port", scope, f"{source}:wider_port", *opened)


def _exact_transfer(root):
    receipt = _read(root, PERIODIC_RECEIPT)
    if receipt["format"] != "visuaml-periodic-index-v1":
        raise ValueError("unsupported periodic evidence format")
    for row in receipt["examples"]:
        if not row["independent_verification"]:
            continue
        field, proof = f"gf{row['modulus']}", row["proof"]
        observer = f"periodic-linear:{row['observation_width']}"
        if proof["invariant"] is not None:
            scope = TransferScope(observer, "paired-initial-span", "exact-invariant", "match", None, arithmetic=field)
        else:
            steps = proof["divergence"]["step"]+1
            scope = TransferScope(observer, "paired-initial-span", "exact-counterexample", "divergence", steps, arithmetic=field)
        qualifiers = (f"joint-period:{proof['period']}", f"input-columns:{row['input_columns']}",
                      f"source-phase:{row['source_phase']}", f"target-phase:{row['target_phase']}")
        yield _transfer_record(row["key"], scope, f"{PERIODIC_RECEIPT}#examples:{row['key']}", *qualifiers)


def _planar_rejections(root):
    from planar_tensor_price import PriceBounds, PriceRejection, SharedLabel, Wire, verify_rejection

    receipt = _read(root, PLANAR_RECEIPT)
    if receipt.get("format") != "visuaml-planar-spectral-price-v1":
        raise ValueError(f"{PLANAR_RECEIPT}: unsupported receipt format")
    for name, fixture in receipt["fixtures"].items():
        evidence = fixture["example_rejection"]
        if evidence is None:
            continue
        label = SharedLabel(tuple(map(tuple, fixture["target"])), alphabet=2)
        wires = tuple(Wire(tuple(map(tuple, spec["endpoints"])), spec["alphabet"]) for spec in evidence["wires"])
        stored = evidence["certificate"]
        rejection = PriceRejection(PriceBounds(**stored["target"]), PriceBounds(**stored["resource"]))
        if not verify_rejection((label,), wires, rejection):
            raise ValueError(f"{PLANAR_RECEIPT}: invalid price obstruction for {name}")
        yield MotifRecord(f"planar-price:{name}", "tensor-resource-geometry", PLANAR_SIGNATURE,
                          ("local-linear-restriction", "mean-width", "independent-wire-price"),
                          ("necessary-obstruction", "planar-integer", "any-field"),
                          f"{PLANAR_RECEIPT}#fixtures:{name}:example_rejection")


def _jacobian_fingerprints(root):
    receipt = _read(root, SPECTRAL_RECEIPT)
    if receipt.get("format") != "visuaml-pointwise-jacobian-sv-v1":
        raise ValueError(f"{SPECTRAL_RECEIPT}: unsupported receipt format")
    for case in receipt["cases"]:
        key = case["key"]
        yield MotifRecord(f"local-jacobian:{key}", "pointwise-jacobian", JACOBIAN_SIGNATURE,
                          ("residual-composition", "subspace-alignment", "singular-values"),
                          ("float64-measurement", "point:origin", f"width:{case['width']}", case["family"]),
                          f"{SPECTRAL_RECEIPT}#cases:{key}")


def _learning_transport_records(root):
    receipt = _read(root, LEARNING_RECEIPT)
    if receipt.get("format") != "visuaml-learning-motif-transport-v1":
        raise ValueError(f"{LEARNING_RECEIPT}: unsupported receipt format")
    steps = receipt["steps"]
    for kind, summary in receipt["summary"].items():
        if not 0 <= summary["max_factor_gap_under_transport"] < 1e-11:
            continue
        yield MotifRecord(f"learning:expert:{kind}", "learning-dynamics", LEARNING_SIGNATURE,
                          ("basis-change", "gradient-transport", "linear-expert"),
                          ("float64-measurement", kind, f"steps:{steps}"), f"{LEARNING_RECEIPT}#summary:{kind}")
    if 0 <= receipt["attention"]["transport_max_gap"] < 1e-11:
        yield MotifRecord("learning:softmax-attention:anisotropic", "learning-dynamics", LEARNING_SIGNATURE,
                          ("basis-change", "gradient-transport", "softmax-attention"),
                          ("float64-measurement", "anisotropic", f"steps:{steps}"), f"{LEARNING_RECEIPT}#attention")


def _optimizer_transport_records(root):
    receipt = _read(root, OPTIMIZER_RECEIPT)
    if receipt.get("format") != "visuaml-optimizer-basis-transport-v1":
        raise ValueError(f"{OPTIMIZER_RECEIPT}: unsupported receipt format")
    steps = f"steps:{receipt['continued_steps']}"
    for method in ("momentum", "adam"):
        report = receipt["summary"][method]
        if 0 <= report["two_rewrites_max_gap"] < 1e-11:
            yield MotifRecord(f"learning:{method}:source-basis", "learning-dynamics", OPTIMIZER_SIGNATURE,
                              ("basis-change", method, "source-basis-checkpoint"),
                              ("float64-measurement", "dense-basis", "repeated-rewrite", steps),
                              f"{OPTIMIZER_RECEIPT}#summary:{method}")
    report = receipt["summary"]["diagonal_migration"]
    if 0 <= report["max_gap"] < 1e-11:
        yield MotifRecord("learning:adam:diagonal-coordinate-migration", "learning-dynamics", OPTIMIZER_SIGNATURE,
                          ("basis-change", "adam", "diagonal-moment-migration"),
                          ("float64-measurement", "monomial-basis", steps),
                          f"{OPTIMIZER_RECEIPT}#summary:diagonal_migration")


def _context_edit_records(root):
    receipt = _read(root, CONTEXT_EDIT_RECEIPT)
    if receipt.get("format") != "visuaml-context-gated-edits-v1" or receipt["restored_bit_exact"] is not True:
        raise ValueError(f"{CONTEXT_EDIT_RECEIPT}: unsupported or unverified receipt")
    for arm, threshold in (("name_and_learned_context", "nearest-prototype"),
                           ("calibrated_abstention", "calibrated-margin")):
        report = receipt["arms"][arm][-1]
        if report["live_residual_error"] < 1e-6:
            yield MotifRecord(f"local-edit:{arm}", "context-gated-learning", CONTEXT_EDIT_SIGNATURE,
                              ("route-by-name", "classify-context", "patch-final-residual"),
                              ("qwen2.5-0.5b", "frozen-backbone", "finite-local-evidence", threshold),
                              f"{CONTEXT_EDIT_RECEIPT}#arms:{arm}")


def _trained_observable_forms(root):
    from periodic_observable_signature import ObservableForm, ObservableSignature

    path = TRAINED_OBSERVABLE_RECEIPT
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-trained-observable-signature-v1":
        raise ValueError(f"{path}: unsupported receipt format")
    if receipt["scope"] != {
        "modulus": 17, "readout_lanes": [0,1], "input_columns": ["first-lane", "last-lane", "homogeneous-constant"],
        "phase_anchor": 0, "observation_precedes_transition": True,
    }:
        raise ValueError(f"{path}: unexpected observation contract")
    for group in receipt["groups"]:
        form = group["form"]
        phases = tuple(ObservableForm(*(tuple(map(tuple, row[name])) for name in
                                      ("transition", "observation", "injection"))) for row in form["phases"])
        key = ObservableSignature(form["modulus"], form["input_count"], form["output_count"], phases)
        digest = key.digest()
        if digest != group["key"] or not phases or (key.modulus,key.input_count,key.output_count) != (17,3,2):
            raise ValueError(f"{path}: invalid observable signature")
        yield MotifRecord(f"observable:{digest}", "canonical-observable-dynamics", OBSERVABLE_SIGNATURE,
                          ("periodic-linear", "observable-reduction", "impulse-equivalence"),
                          ("rounded-trained-network", "phase-anchored", f"key:{digest}"),
                          f"{path}#groups:{digest}")


def _ring_learning_records(root):
    path = RING_LEARNING_RECEIPT
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-ring-learning-components-v1":
        raise ValueError(f"{path}: unsupported receipt format")
    protected = defaultdict(list)
    for row in receipt["continual"]:
        if row["mode"] == "protected":
            protected[row["family"], row["rule"]].append(row)
    expected = {(family, rule) for family in ("gated-difference", "signed-routing")
                for rule in ("signed", "softmax")}
    if protected.keys() != expected:
        raise ValueError(f"{path}: missing protected adaptation groups")
    for (family, rule), rows in sorted(protected.items()):
        if len({row["seed"] for row in rows}) != 4 or len(rows) != 4 or any(
            row["source_even_drift"] != 0 for row in rows
        ):
            raise ValueError(f"{path}: inconsistent protected adaptation receipt")
        yield MotifRecord(f"ring-learning:{family}:{rule}", "reflection-separated-learning",
                          RING_LEARNING_SIGNATURE, ("ring-components", "frozen-even-stream", "odd-stream-sgd"),
                          ("finite-replay", f"task:{family}", f"weights:{rule}"),
                          f"{path}#continual:{family}:{rule}:protected")


def _demonstration_routing_records(root):
    path = DEMONSTRATION_ROUTING_RECEIPT
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-ring-context-routing-v1":
        raise ValueError(f"{path}: unsupported receipt format")
    fixture = receipt["exact_fixture"]
    if (fixture["identified_routes"] != [0, 1, 2] or fixture["silent_candidates"] != [0, 1, 2]
            or fixture["outside_candidates"]):
        raise ValueError(f"{path}: invalid bounded-error fixture")
    yield MotifRecord("demonstration-routing:bounded-error-fixture", "demonstration-routing",
                      DEMONSTRATION_ROUTING_SIGNATURE, ("pointwise-direction-witness", "compatible-routes"),
                      ("exact-fixture", "closed-catalogue"), f"{path}#exact_fixture")
    for policy in ("random", "disagreement"):
        shared = receipt["summary"][f"shared-only/{policy}/4"]
        silent = receipt["summary"][f"silent/{policy}/4"]
        if shared["total"] != 80 or silent["total"] != 240 or any(
            row["direction_witness"] or row["guarded_directional"] for row in (shared, silent)
        ):
            raise ValueError(f"{path}: inconsistent bounded direction evidence")
        yield MotifRecord(f"demonstration-routing:{policy}", "demonstration-routing",
                          DEMONSTRATION_ROUTING_SIGNATURE,
                          ("pointwise-direction-witness", "compatible-routes", "probe-selection"),
                          ("finite-replay", "empirical-route-fit", f"policy:{policy}"),
                          f"{path}#summary:shared-only/{policy}/4")


def _ring_scope_records(root):
    path = RING_SCOPE_RECEIPT
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-ring-scope-discovery-v1":
        raise ValueError(f"{path}: unsupported receipt format")
    limit = 2 * receipt["protocol"]["noise_per_aligned_response"]
    groups = defaultdict(list)
    for row in receipt["runs"]:
        if "new_routes" not in row:
            continue
        observed = tuple(probe["distance"] for probe in row["witnesses"]
                         if max(map(abs, probe["contrasts"])) > limit)
        if observed != tuple(row["scope"]) or not row["legacy_outputs_preserved"]:
            raise ValueError(f"{path}: inconsistent intervention witness")
        if any(probe["legacy_max_abs_contrast"] != 0 for probe in row["witnesses"] if probe["distance"] > 1):
            raise ValueError(f"{path}: legacy locality countercheck failed")
        if any(distance > 1 for distance in observed):
            groups[row["family"], observed].append(row)
    for (family, distances), rows in sorted(groups.items()):
        offsets = ",".join(map(str, distances))
        yield MotifRecord(f"ring-scope:{family}:{offsets}", "ring-scope-discovery", RING_SCOPE_SIGNATURE,
                          ("single-token-contrast", "receptive-field-exclusion", "train-residual-stream"),
                          ("finite-replay", f"distances:{offsets}", f"runs:{len(rows)}"),
                          f"{path}#runs:{family}")


def _interaction_records(root):
    path = INTERACTION_RECEIPT
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-interaction-motifs-v1":
        raise ValueError(f"{path}: unsupported receipt format")
    ports = receipt["ports"]
    noise = receipt["noise_cap"]
    groups = defaultdict(set)
    for origin in ("analytic", "learned"):
        for row in receipt[origin]:
            witnessed = []
            for probe in row["witnesses"]:
                slots = tuple(probe["ports"])
                cap = 2**len(slots) * noise
                active = abs(probe["contrast"]) > cap
                if probe["bound"] != cap or probe["max_abs"] != abs(probe["contrast"]) or active != probe["witness"]:
                    raise ValueError(f"{path}: inconsistent interaction witness")
                if active:
                    witnessed.append(slots)
            if witnessed != [tuple(edge) for edge in row["edges"]]:
                raise ValueError(f"{path}: interaction scope disagrees with observations")
            for slots in witnessed:
                if len(slots) >= 2:
                    groups[origin, row["family"], slots].add(row["seed"])
    for (origin, family, slots), seeds in sorted(groups.items()):
        names = "+".join(ports[i] for i in slots)
        yield MotifRecord(f"interaction:{origin}:{family}:{names}", "mixed-input-interaction",
                          INTERACTION_SIGNATURE, ("mixed-contrast", "tensor-product-features"),
                          (f"source:{origin}", f"order:{len(slots)}", f"ports:{names}", f"seeds:{len(seeds)}"),
                          f"{path}#{origin}:{family}")


def _tensor_factor_records(root):
    from tensor_cross_factors import CrossFactors

    path = TENSOR_FACTOR_RECEIPT
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-tensor-factor-transfer-v1":
        raise ValueError(f"{path}: unsupported receipt format")
    threshold = receipt["configuration"]["acceptance_mse"]
    for row in receipt["runs"]:
        factors = CrossFactors.from_record(row)
        rank = len(factors.pivots)
        transfer = row["transfer"]["harvested"]
        novel = row["novel"]["harvested"]
        if rank != factors.certified_rank_floor or transfer["parameters"] != 1 + 2 * rank**2:
            raise ValueError(f"{path}: invalid factor bank rank")
        if (transfer["accepted"] != (transfer["validation_mse"] < threshold)
                or novel["accepted"] != (novel["validation_mse"] < threshold)):
            raise ValueError(f"{path}: transfer validation decision mismatch")
        if transfer["accepted"]:
            yield MotifRecord(f"tensor-factors:{rank}:{row['seed']}", "sampled-separable-factors",
                              TENSOR_FACTOR_SIGNATURE, ("matrix-cross", "chebyshev-port-functions", "fit-new-core"),
                              (f"rank:{rank}", "finite-replay", "held-out-gated-transfer"),
                              f"{path}#runs:{row['family']}:{row['seed']}")


def _factor_learning_records(root):
    path = FACTOR_LEARNING_RECEIPT
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-factor-learning-bias-v1":
        raise ValueError(f"{path}: unsupported receipt format")
    groups = defaultdict(list)
    for row in receipt["cases"]:
        ranks = {}
        for frame, probe in row["probe"].items():
            ranks[frame] = sum(value > probe["noise_bound"] for value in probe["singular_values"])
            if ranks[frame] != probe["rank_floor"]:
                raise ValueError(f"{path}: inconsistent spectral rank evidence")
        preferred = min(ranks, key=lambda frame: (ranks[frame], frame))
        expected = "factor-" + preferred if ranks[preferred] <= 2 else "dense"
        if row["chosen_model"] != expected:
            raise ValueError(f"{path}: inconsistent architecture decision")
        groups[row["family"], expected].append(row["seed"])
    for (family, model), seeds in sorted(groups.items()):
        yield MotifRecord(f"factor-learning:{family}:{model}", "coordinate-sensitive-factor-learning",
                          FACTOR_LEARNING_SIGNATURE, ("anchored-spectral-probe", "matched-training-budget"),
                          ("finite-replay", f"choice:{model}", f"seeds:{len(seeds)}"),
                          f"{path}#summary:{family}")


def _recurrent_polar_records(root):
    path = RECURRENT_POLAR_RECEIPT
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-recurrent-polar-motifs-v1":
        raise ValueError(f"{path}: unsupported receipt format")
    phase = receipt["phase_error_control"]
    radial = receipt["radial_error_control"]
    if (abs(phase["phase_difference_radians"] - receipt["horizon"] * phase["per_step_phase_bias"]) > 1e-11
            or radial["max_observed_error"] > radial["uniform_error_bound"]):
        raise ValueError(f"{path}: inconsistent error controls")
    yield MotifRecord("recurrent-polar:component-error", "recurrent-polar-dynamics", RECURRENT_POLAR_SIGNATURE,
                      ("contracting-radius", "accumulating-phase"), ("controlled-perturbation",),
                      f"{path}#phase_error_control")
    grouped = defaultdict(set)
    for row in receipt["cases"]:
        probe = row["probe"]
        refuted = probe["max_norm"] > probe["noise_bound"]
        if refuted != probe["refuted"] or probe["proposed_model"] != ("dense" if refuted else "polar"):
            raise ValueError(f"{path}: inconsistent rotation probe")
        grouped[row["family"], refuted].add(row["seed"])
    for (family, refuted), seeds in sorted(grouped.items()):
        yield MotifRecord(f"recurrent-polar:{family}", "recurrent-polar-dynamics", RECURRENT_POLAR_SIGNATURE,
                          ("rotation-probe", "recurrent-rollout"),
                          ("finite-replay", f"refuted:{str(refuted).lower()}", f"seeds:{len(seeds)}"),
                          f"{path}#summary:{family}")


def _recurrent_rollback_records(root, *, guarded):
    path = GUARDED_ROLLBACK_RECEIPT if guarded else RECURRENT_ROLLBACK_RECEIPT
    receipt = _read(root, path)
    groups = defaultdict(list)
    for model in receipt["models"]:
        groups[model["architecture"]].extend(model["trials"])
    for architecture, trials in sorted(groups.items()):
        if guarded:
            operations = ("target-and-guard-constrained-write", "multiple-interludes", "partial-reset")
            for trial in trials:
                arms = trial["arms"]
                target = arms["aligned"]["gain"]
                if not all(abs(row["gain"]-target) <= 1e-11 and abs(row["guard"]) <= 1e-11
                           for row in arms.values()):
                    raise ValueError(f"{path}: inconsistent target or guard")
            conditions = ("unseen-interlude", "checked-immediate-guard")
        else:
            operations = ("jacobian-probe", "matched-target-write", "partial-reset")
            conditions = ("planned-interlude", "unseen-interlude", "observed-immediate-guard")
        mode = "guarded" if guarded else "matched-target"
        yield MotifRecord(f"recurrent-rollback:{architecture}:{mode}", "recurrent-partial-reset",
                          RECURRENT_ROLLBACK_SIGNATURE, operations,
                          ("synthetic-trained-model", "finite-replay", *conditions, f"trials:{len(trials)}"),
                          f"{path}#models:{architecture}")


def _native_rollback_record(root, model, path):
    receipt = _read(root, path)
    trials = [row["trial"] for row in receipt["results"] if "trial" in row]
    for trial in trials:
        for arm in trial["arms"].values():
            for name in receipt["interludes"]:
                footprint = arm[name]["footprint"]
                if footprint["attention_window"] != 0. or footprint["late_recurrent"] != 0.:
                    raise ValueError(f"{path}: report contains an inexact port reset")
    return MotifRecord(f"recurrent-rollback:{model}:native", "recurrent-partial-reset",
                       ("state:qwen-cache", "edit:rank-two-attention-window-and-recurrent-band",
                        "future:text-interlude", "->", "evidence:partial-reset-output-residue"),
                       ("finite-difference-probe", "native-greedy-readout", "partial-reset"),
                       ("frozen-model", "bf16", "unseen-interlude", "alternate-wording", f"trials:{len(trials)}"),
                       f"{path}#results")


def _piecewise_transition_records(root):
    path = PIECEWISE_TRANSITION_RECEIPT
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-piecewise-discovery-v1":
        raise ValueError(f"{path}: unsupported receipt format")
    groups = defaultdict(set)
    scopes = (("grid", "rows", [r for r in receipt["rows"] if not r["off_grid"]], None),
              ("off-grid", "rows", [r for r in receipt["rows"] if r["off_grid"]], None),
              ("refinement", "fresh_refinement", receipt["fresh_refinement"], "refined"),
              ("budget-targeted", "equal_query_budget", receipt["equal_query_budget"], "refined"),
              ("budget-random", "equal_query_budget", receipt["equal_query_budget"], "random_control"))
    for scope, fragment, rows, arm in scopes:
        for row in rows:
            refined = row[arm] if arm is not None else None
            chosen = refined["chosen"] if refined is not None else row["chosen"]
            boundary = refined["boundary"] if chosen in ("refined-piecewise", "random-piecewise") else row["boundary"]
            if chosen.endswith("piecewise") and (boundary is None or not boundary["confirmed"]):
                raise ValueError(f"{path}: selected piecewise behavior without a confirmed boundary")
            groups[scope, fragment, row["kind"], chosen, row["fits"][chosen]["order"]].add(row["seed"])
    for (scope, fragment, reference, chosen, order), seeds in sorted(groups.items()):
        operations = ("regime-fit", "two-scale-boundary-probe", "recurrent-rollout")
        if chosen == "refined-piecewise":
            operations += ("boundary-refinement",)
        if chosen == "random-piecewise":
            operations += ("random-sample-refinement",)
        yield MotifRecord(f"piecewise-transition:{scope}:{reference}:{chosen}:{order}", "state-dependent-transition",
                          PIECEWISE_TRANSITION_SIGNATURE, operations,
                          ("synthetic-reference", f"scope:{scope}", f"selected:{chosen}", f"local-order:{order}",
                           f"reference:{reference}", f"seeds:{len(seeds)}"),
                          f"{path}#{fragment}")


def _recurrent_line_records(root):
    path = RECURRENT_LINE_RECEIPT
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-recurrent-line-regions-v1":
        raise ValueError(f"{path}: unsupported receipt format")
    for key in ("fold", "contracting", "cancelled_gate"):
        counts = receipt["controls"][key]["counts"]
        if not all(1 <= c["output_regions"] <= c["gate_regions"] for c in counts):
            raise ValueError(f"{path}: inconsistent region counts")
        yield MotifRecord(f"recurrent-line:control:{key}", "recurrent-line-composition", RECURRENT_LINE_SIGNATURE,
                          ("gate-preimage", "state-region-coalescing", "exact-replay"),
                          ("constructed-reference", f"horizon:{len(counts)}",
                           f"terminal-state-regions:{counts[-1]['output_regions']}"), f"{path}#controls:{key}")
    learned = defaultdict(list)
    for model in receipt["learned"]:
        learned[model["family"]].extend(model["runs"])
    for family, runs in sorted(learned.items()):
        if not all(0 <= run["native_max_error"] <= 1e-10 for run in runs):
            raise ValueError(f"{path}: inconsistent native replay audit")
        regions = max(run["counts"][-1]["output_regions"] for run in runs)
        yield MotifRecord(f"recurrent-line:learned:{family}", "recurrent-line-composition", RECURRENT_LINE_SIGNATURE,
                          ("gate-preimage", "state-region-coalescing", "exact-replay"),
                          ("synthetic-trained-model", f"runs:{len(runs)}", f"max-terminal-state-regions:{regions}"),
                          f"{path}#learned:{family}")


def _recurrent_line_readout_records(root):
    path = RECURRENT_LINE_READOUT_RECEIPT
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-recurrent-line-readout-v1":
        raise ValueError(f"{path}: unsupported receipt format")
    groups = defaultdict(int)
    for row in receipt["rows"]:
        status = row["status"]
        if status == "audited":
            tolerance = receipt["absolute_audit_tolerance"]
            if (not 0 <= row["native_error"] <= tolerance or not 0 <= row["compiled_error"] <= tolerance
                    or not 1 <= row["regions"] <= row["peak_gate_regions"] <= receipt["max_regions"]):
                raise ValueError(f"{path}: inconsistent readout audit")
            for timing in row["timing"]:
                saving = timing["native_seconds"] - timing["compiled_seconds"]
                batches = timing["break_even_batches"]
                if ((saving <= 0 and batches is not None)
                        or (saving > 0 and (batches is None or
                            not (batches - 1) * saving <= row["build_seconds"] < batches * saving))):
                    raise ValueError(f"{path}: inconsistent setup-cost arithmetic")
            outcome = "one-region" if row["regions"] == 1 else "piecewise"
        elif status == "region_limit":
            outcome = status
        else:
            raise ValueError(f"{path}: unsupported readout outcome")
        groups[row["family"], row.get("training", "constructed"), outcome] += 1
    for (family, training, outcome), count in sorted(groups.items()):
        yield MotifRecord(f"recurrent-line-readout:{family}:{training}:{outcome}", "recurrent-line-readout",
                          RECURRENT_LINE_SIGNATURE, ("batched-final-state", "compile-cost-amortization"),
                          (f"family:{family}", f"training:{training}", f"outcome:{outcome}", f"cases:{count}"),
                          f"{path}#rows")


def _closed_recurrent_block_records(root):
    path = CLOSED_RECURRENT_BLOCK_RECEIPT
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-closed-recurrent-blocks-v1":
        raise ValueError(f"{path}: unsupported receipt format")
    counts = defaultdict(int)
    for row in receipt["rows"]:
        for block in row["blocks"]:
            status = block["status"]
            if block["block_steps"] * block["repeats"] != receipt["horizon"]:
                raise ValueError(f"{path}: block count does not cover the horizon")
            if status in ("audited", "numeric_rejection"):
                error = max(block["max_exact_error"], block["max_native_difference"], row["native_exact_error"])
                if ((error <= receipt["endpoint_tolerance"]) != (status == "audited")
                        or not 1 <= block["regions"] <= receipt["region_limit"]):
                    raise ValueError(f"{path}: inconsistent closed-block audit")
            elif status != "region_limit":
                raise ValueError(f"{path}: unsupported block outcome")
            counts[row["family"], status] += 1
    for (family, status), count in sorted(counts.items()):
        yield MotifRecord(f"closed-recurrent-block:{family}:{status}", "closed-recurrent-block",
                          RECURRENT_LINE_SIGNATURE, ("invariant-line-check", "periodic-block-reuse"),
                          (f"family:{family}", f"outcome:{status}", f"blocks:{count}",
                           f"horizon:{receipt['horizon']}"), f"{path}#rows")
    off_line = sum(row["outcome"] != "closed" for row in receipt["archived_closure"])
    yield MotifRecord("closed-recurrent-block:archived:closure-screen", "closed-recurrent-block",
                      RECURRENT_LINE_SIGNATURE, ("invariant-line-check",),
                      ("archived-trained-models", f"rejected:{off_line}/{len(receipt['archived_closure'])}"),
                      f"{path}#archived_closure")


def _closed_recurrent_baseline_records(root):
    path = CLOSED_RECURRENT_BASELINE_RECEIPT
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-closed-recurrent-baselines-v1":
        raise ValueError(f"{path}: unsupported receipt format")
    fold = receipt["fold"]
    if not fold["bitwise_equal"] or not 0 < fold["formula_seconds"] or not 0 < fold["repeat_seconds"]:
        raise ValueError(f"{path}: inconsistent analytic folding comparison")
    for row in receipt["contracting"]:
        if not (0 <= row["max_gap"] <= 1e-8 and row["whole_setup"] > 0 and row["repeat_setup"] > 0
                and row["whole_seconds"] > 0 and row["repeat_seconds"] > 0):
            raise ValueError(f"{path}: inconsistent whole-readout comparison")
    yield MotifRecord("closed-recurrent-block:fold:analytic-baseline", "closed-recurrent-block",
                      RECURRENT_LINE_SIGNATURE, ("triangle-wave-readout", "bitwise-comparison"),
                      ("constructed-reference", f"batch:{receipt['batch']}"), f"{path}#fold")
    yield MotifRecord("closed-recurrent-block:contracting:whole-readout-baseline", "closed-recurrent-block",
                      RECURRENT_LINE_SIGNATURE, ("whole-schedule-readout", "compile-cost-amortization"),
                      (f"cases:{len(receipt['contracting'])}", f"batch:{receipt['batch']}"), f"{path}#contracting")


def _recurrent_attractor_records(root):
    path = RECURRENT_ATTRACTOR_RECEIPT
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-recurrent-attractors-v1":
        raise ValueError(f"{path}: unsupported receipt format")
    groups = defaultdict(list)
    for row in receipt["rows"]:
        status = row["status"]
        if status == "certified":
            if not 0 <= row["short_exact_error"] <= receipt["tolerance"]:
                raise ValueError(f"{path}: invalid exact audit")
            for result in row["results"]:
                if (not 0 <= result["accepted"] <= result["states"]
                        or bool(result["timing"]) != (result["max_difference"] <= receipt["tolerance"])):
                    raise ValueError(f"{path}: invalid fallback audit")
        elif status != "no_certificate":
            raise ValueError(f"{path}: unsupported attractor outcome")
        groups[row["training"], row["family"], status].append(row)
    for (training, family, status), rows in sorted(groups.items()):
        yield MotifRecord(f"recurrent-attractor:{training}:{family}:{status}", "recurrent-attractor",
                          RECURRENT_ATTRACTOR_SIGNATURE, ("fixed-gate-region", "weighted-box-contraction", "matrix-power"),
                          (f"training:{training}", f"family:{family}", f"outcome:{status}", f"cases:{len(rows)}"),
                          f"{path}#rows")


def _recurrent_attractor_sensitivity_records(root):
    path = RECURRENT_ATTRACTOR_SENSITIVITY_RECEIPT
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-recurrent-attractor-sensitivity-v1":
        raise ValueError(f"{path}: unsupported receipt format")
    groups = defaultdict(int)
    for row in receipt["rows"]:
        if (not 0 <= row["derivative_crosscheck_error"] <= 1e-6
                or not 0 <= row["bounded_probes"] <= receipt["probes"]
                or not 0 <= row["positive_gain_share"] <= 1 or not 0 <= row["median_switch_share"] <= 1):
            raise ValueError(f"{path}: invalid sensitivity audit")
        groups[row["family"], row["certificate"] or "teacher"] += 1
    for (family, outcome), count in sorted(groups.items()):
        yield MotifRecord(f"recurrent-attractor-sensitivity:{family}:{outcome}", "recurrent-attractor-sensitivity",
                          RECURRENT_ATTRACTOR_SIGNATURE, ("gate-switch-trace", "finite-time-jacobian-product"),
                          (f"family:{family}", f"certificate:{outcome}", f"cases:{count}", f"steps:{receipt['steps']}"),
                          f"{path}#rows")


def _attractor_dispatch_records(root):
    path = ATTRACTOR_DISPATCH_RECEIPT
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-attractor-dispatch-v1":
        raise ValueError(f"{path}: unsupported receipt format")
    full_work = receipt["blocks"] * receipt["batch_size"]
    counts = defaultdict(int)
    misses = 0
    for row in receipt["rows"]:
        if row["status"] == "no_certificate":
            misses += 1
            continue
        if row["status"] != "certified":
            raise ValueError(f"{path}: unsupported dispatch certificate state")
        for test in row["results"]:
            plans = test["plans"]
            if (plans["direct"]["native_row_blocks"] != full_work
                    or test["selected_numerical_pass"] != (row["selected_plan"] in plans)):
                raise ValueError(f"{path}: inconsistent dispatch accounting")
            for plan, metrics in plans.items():
                if not 0 <= metrics["native_row_blocks"] <= full_work or metrics["seconds"] <= 0:
                    raise ValueError(f"{path}: invalid recurrent work ledger")
                if plan != "direct" and not 0 <= test["numerical_gaps"][plan] <= receipt["numerical_tolerance"]:
                    raise ValueError(f"{path}: timed plan exceeds the numerical tolerance")
                counts[test["distribution"], plan] += 1
    for (distribution, plan), count in sorted(counts.items()):
        yield MotifRecord(f"attractor-dispatch:{distribution}:{plan}", "attractor-dispatch",
                          RECURRENT_ATTRACTOR_SIGNATURE, ("native-prefix", "certified-suffix", "full-cost-measurement"),
                          (f"distribution:{distribution}", f"plan:{plan}", f"cases:{count}"), f"{path}#rows")
    if misses:
        yield MotifRecord("attractor-dispatch:no-certificate", "attractor-dispatch",
                          RECURRENT_ATTRACTOR_SIGNATURE, ("native-replay",),
                          (f"cases:{misses}", "certificate-unavailable"), f"{path}#rows")


def _qwen_delta_read_program_records(root, path):
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-qwen-delta-read-program-v1":
        raise ValueError(f"{path}: unsupported Qwen read program receipt")
    groups = defaultdict(list)
    for row in receipt["rows"]:
        if not 0 <= max(row["max_native_read_error"], row["model_prefill_max_error"]) <= receipt["tolerance"]:
            raise ValueError(f"{path}: the native read audit exceeds its tolerance")
        status = row["edit_status"]
        if status == "audited":
            if not 0 <= row["retained_target_fraction"] <= 1 + 1e-12:
                raise ValueError(f"{path}: invalid protected read gain")
        elif status != "insufficient_influence":
            raise ValueError(f"{path}: unsupported Qwen read program outcome")
        groups[status].append(row)
    for row in receipt["live"]:
        if not 0 <= row["max_error"] <= receipt["tolerance"]:
            raise ValueError(f"{path}: the live read audit exceeds its tolerance")
    tags = (f"checkpoint:{receipt['checkpoint']}", f"revision:{receipt['revision']}", "recorded-drive")
    for status, rows in sorted(groups.items()):
        yield MotifRecord(f"delta-read-program:{receipt['revision']}:{status}", "qwen-delta-read-program",
                          DELTA_READ_PROGRAM_SIGNATURE, ("adjoint-read-transport", "rank-one-edit-replay"),
                          (*tags, f"outcome:{status}", f"cases:{len(rows)}"), f"{path}#rows")
    if receipt["live"]:
        yield MotifRecord(f"delta-read-program:{receipt['revision']}:live", "qwen-delta-read-program",
                          DELTA_READ_PROGRAM_SIGNATURE, ("live-memory-intervention", "matched-split-sham"),
                          (*tags, f"cases:{len(receipt['live'])}"), f"{path}#live")


def _qwen_delta_downstream_records(root, path):
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-qwen-delta-downstream-guards-v1":
        raise ValueError(f"{path}: unsupported downstream guard receipt")
    counts = defaultdict(int)
    for row in receipt["rows"]:
        status = row["status"]
        if status == "audited":
            if not 0 <= row["matched_target_error"] <= 5e-6:
                raise ValueError(f"{path}: unmatched native target response")
            for arm in row["arms"].values():
                if not 0 <= arm["max_read_error"] <= 5e-6:
                    raise ValueError(f"{path}: invalid native read audit")
        elif status != "insufficient_target_gain":
            raise ValueError(f"{path}: unsupported downstream guard outcome")
        counts[status] += 1
    for status, count in sorted(counts.items()):
        yield MotifRecord(f"delta-downstream-guard:{receipt['revision']}:{status}", "qwen-delta-downstream-guard",
                          DELTA_READ_PROGRAM_SIGNATURE, ("factor-adjoint", "live-logit-guard", "gain-matched-control"),
                          (f"checkpoint:{receipt['checkpoint']}", f"outcome:{status}", f"prompts:{count}"),
                          f"{path}#rows")


def _qwen_guard_refinement_records(root, path):
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-qwen-guard-refinement-v1":
        raise ValueError(f"{path}: unsupported guard refinement receipt")
    totals = defaultdict(int)
    for row in receipt["rows"]:
        status = row["status"]
        if status == "audited":
            arms = row["arms"]
            incumbent = arms["multi_static"]["fitted_margin_rms"]
            for stage in ("stale", "fresh"):
                scale = row[f"{stage}_scale"]
                options = row[f"{stage}_candidates"]
                scales = receipt["line_search_scales"]
                if len(scales) != len(options):
                    raise ValueError(f"{path}: one candidate is required for each line-search scale")
                best = min(range(len(options)), key=lambda i: options[i]["fitted_margin_rms"])
                improved = options[best]["fitted_margin_rms"] + 1e-6 < incumbent
                expected = options[best] if improved else arms["multi_static"]
                if arms[f"{stage}_correction"] != expected or scale != (scales[best] if improved else 0.):
                    raise ValueError(f"{path}: selected candidate disagrees with the fitted line-search rule")
            for item in (*arms.values(), *row["stale_candidates"], *row["fresh_candidates"]):
                if (abs(item["dose"] - receipt["dose"]) > 1e-5
                        or abs(item["target_scalar"] - row["planned_target"]) > 5e-6
                        or not 0 <= item["max_read_error"] <= 5e-6):
                    raise ValueError(f"{path}: candidate failed its matched native read audit")
        elif status != "insufficient_target_gain":
            raise ValueError(f"{path}: unsupported guard refinement outcome")
        totals[status] += 1
    for outcome, count in sorted(totals.items()):
        yield MotifRecord(f"qwen-guard-refinement:{receipt['revision']}:{outcome}", "qwen-guard-refinement",
                          DELTA_READ_PROGRAM_SIGNATURE, ("matched-norm-and-gain", "native-line-search",
                                                         "held-out-continuation"),
                          (f"checkpoint:{receipt['checkpoint']}", f"outcome:{outcome}", f"cases:{count}"),
                          f"{path}#rows")


def _qwen_guard_bank_records(root, path):
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-qwen-guard-bank-v1":
        raise ValueError(f"{path}: unsupported value guard bank")
    bank = receipt["basis"]
    if len(bank) != receipt["rank"] or any(len(row) != len(receipt["reference_value"]) for row in bank):
        raise ValueError(f"{path}: inconsistent value-space dimensions")
    for i, left in enumerate(bank):
        for j, right in enumerate(bank):
            overlap = sum(x * y for x, y in zip(left, right, strict=True))
            if not abs(overlap - int(i == j)) < 1e-10:
                raise ValueError(f"{path}: guard bank is not orthonormal")
    totals = defaultdict(int)
    longer = shorter = 0
    for row in receipt["rows"]:
        outcome = row["status"]
        if outcome == "audited":
            for arm in row["arms"].values():
                if (not 0 <= arm["read_error"] <= 5e-6 or abs(arm["dose"] - receipt["dose"]) > 1e-5
                        or abs(arm["target_scalar"] - row["target_scale"]) > 5e-6):
                    raise ValueError(f"{path}: invalid matched native read audit")
            baseline = row["arms"]["local_only"]["greedy"]["shared_prefix"]
            frozen = row["arms"]["frozen_bank"]["greedy"]["shared_prefix"]
            longer += int(frozen > baseline)
            shorter += int(frozen < baseline)
        elif outcome not in ("insufficient_target_gain", "short_clean_generation"):
            raise ValueError(f"{path}: unsupported guard bank outcome")
        totals[outcome] += 1
    for outcome, count in sorted(totals.items()):
        yield MotifRecord(f"qwen-guard-bank:{receipt['revision']}:{outcome}", "qwen-guard-bank",
                          DELTA_READ_PROGRAM_SIGNATURE, ("frozen-value-guard-basis", "held-out-native-generation"),
                          (f"checkpoint:{receipt['checkpoint']}", f"layer:{receipt['layer']}", f"head:{receipt['head']}",
                           f"rank:{receipt['rank']}", f"outcome:{outcome}", f"test-prompts:{count}",
                           f"longer-greedy-prefix:{longer}", f"shorter-greedy-prefix:{shorter}"),
                          f"{path}#basis")


def _qwen_one_pass_records(root, path):
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-qwen-one-pass-guards-v1":
        raise ValueError(f"{path}: unsupported one-pass guard receipt")
    screened = sorted(receipt["screen"], key=lambda row: min(row["clean_margins"]))
    expected = [(row["prompt"], "tight") for row in screened[:2]] + [
        (row["prompt"], "wide") for row in screened[-2:]]
    if [(row["prompt"], row["stratum"]) for row in receipt["rows"]] != expected:
        raise ValueError(f"{path}: edit cases disagree with the clean screen")
    groups = defaultdict(list)
    for row in receipt["rows"]:
        status = row["status"]
        if status == "audited":
            if not 0 <= row["timings"]["aggregate_linearity_error"] <= 1e-5:
                raise ValueError(f"{path}: invalid weighted gradient audit")
            for name, arm in row["arms"].items():
                if (not 0 <= arm["max_read_error"] <= 5e-6
                        or abs(arm["dose"] - row["planned_norm"]) > 1e-5
                        or abs(arm["target_scalar"] - row["planned_target"]) > 5e-6
                        or arm["passes_two_position_gate"] != all(arm["forced_same"][:2])):
                    raise ValueError(f"{path}: inconsistent native guard comparison")
                groups[name, row["stratum"]].append(arm)
        elif status not in ("insufficient_target_gain", "short_clean_generation"):
            raise ValueError(f"{path}: unsupported one-pass outcome")
    for (name, stratum), arms in sorted(groups.items()):
        full = sum(arm["greedy"]["first_divergence"] is None for arm in arms)
        gate_passes = sum(arm["passes_two_position_gate"] for arm in arms)
        later_divergences = sum(arm["passes_two_position_gate"] and arm["greedy"]["first_divergence"] is not None
                                for arm in arms)
        yield MotifRecord(f"qwen-one-pass:{receipt['revision']}:{name}:{stratum}", "qwen-one-pass-guard",
                          DELTA_READ_PROGRAM_SIGNATURE, ("clean-margin-screen", "matched-value-projection",
                                                         "native-greedy-verification"),
                          (f"checkpoint:{receipt['checkpoint']}", f"policy:{name}", f"stratum:{stratum}",
                           f"cases:{len(arms)}", f"full-greedy-matches:{full}", f"two-position-passes:{gate_passes}",
                           f"later-divergences:{later_divergences}"), f"{path}#rows")


def _qwen_guard_cascade_records(root, path):
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-qwen-guard-cascade-v1":
        raise ValueError(f"{path}: unsupported guard cascade receipt")
    screened = sorted(receipt["screen"], key=lambda row: min(row["clean_margins"]))
    expected = [(row["prompt"], "tight") for row in screened[:2]] + [
        (row["prompt"], "wide") for row in screened[-2:]]
    if [(row["prompt"], row["stratum"]) for row in receipt["rows"]] != expected:
        raise ValueError(f"{path}: the cascade cases disagree with the unedited screen")
    groups = defaultdict(list)
    for row in receipt["rows"]:
        plans = row["arms"]
        goals = [plan["target"] for plan in plans.values()]
        if max(goals) - min(goals) > 5e-6:
            raise ValueError(f"{path}: the warm and cold routes changed the target response budget")
        for name, plan in plans.items():
            accepted = [trial["method"] for trial in plan["trials"] if trial["status"] == "accepted"]
            if (accepted != ([] if plan["accepted"] is None else [plan["accepted"]])
                    or plan["backward_passes"] != sum(t["method"] == "weighted" for t in plan["trials"])
                    or not 0 <= plan["decision_seconds"] <= plan["end_to_end_seconds"]
                    or plan["full_match"] != (plan["tokens"] == row["stock_tokens"])):
                raise ValueError(f"{path}: inconsistent guard cascade accounting")
            if plan["accepted"] is None:
                if not plan["full_match"]:
                    raise ValueError(f"{path}: rejecting the edit did not resume the stock continuation")
            elif plan["tokens"][:plan["gate"]] != row["stock_tokens"][:plan["gate"]]:
                raise ValueError(f"{path}: accepted cache did not preserve its verified prefix")
            for trial in plan["trials"]:
                if trial["status"] != "infeasible" and (
                    not 0 <= trial["max_read_error"] <= 5e-6 or abs(trial["dose"] - receipt["dose"]) > 1e-5
                    or abs(trial["target"] - plan["target"]) > 5e-6
                ):
                    raise ValueError(f"{path}: a verified trial changed the edit budget")
            groups[name].append(plan)
    for name, plans in sorted(groups.items()):
        edited = [plan for plan in plans if plan["accepted"] is not None]
        yield MotifRecord(f"qwen-guard-cascade:{receipt['revision']}:{name}", "qwen-guard-cascade",
                          DELTA_READ_PROGRAM_SIGNATURE, ("native-greedy-verification", "accepted-cache-resume",
                                                         "end-to-end-timing"),
                          (f"checkpoint:{receipt['checkpoint']}", f"policy:{name}", f"cases:{len(plans)}",
                           f"edited:{len(edited)}", f"edited-full-matches:{sum(p['full_match'] for p in edited)}"),
                          f"{path}#rows")


def _qwen_cache_fork_records(root, path):
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-qwen-cache-forks-v1":
        raise ValueError(f"{path}: unsupported Qwen cache fork receipt")
    for row in receipt["rows"]:
        if row["source_max_error"] != 0.:
            raise ValueError(f"{path}: a fork changed the saved prefix")
        groups = defaultdict(list)
        for edit in row["edits"]:
            for name, trials in edit["routes"].items():
                for trial in trials:
                    if not 0 < trial["owned_bytes"] <= row["base_bytes"] or trial["total_seconds"] <= 0.:
                        raise ValueError(f"{path}: inconsistent cache cost measurement")
                    max_gap = max(trial["max_logit_gap"], trial["max_state_gap"])
                    if name == "share_state_block":
                        if not 0 <= max_gap <= receipt["tolerance"]:
                            raise ValueError(f"{path}: block warm replay exceeded its tolerance")
                    elif max_gap != 0. or not trial["same_greedy"]:
                        raise ValueError(f"{path}: same-kernel cache reuse changed native execution")
                groups[name].extend(trials)
        for name, trials in sorted(groups.items()):
            yield MotifRecord(f"qwen-cache-fork:{receipt['revision']}:{row['length']}:{name}", "qwen-cache-fork",
                              ("state:hybrid-prefix-cache", "edit:recurrent-head", "->", "evidence:isolated-replay"),
                              ("cache-ownership", "native-suffix-replay", "timed-decode"),
                              (f"checkpoint:{receipt['checkpoint']}", f"prompt-tokens:{row['length']}",
                               f"route:{name}", f"runs:{len(trials)}", f"copied-bytes:{trials[0]['owned_bytes']}"),
                              f"{path}#rows")


def _qwen_batched_cache_fork_records(root, path):
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-qwen-batched-cache-forks-v1":
        raise ValueError(f"{path}: unsupported batched Qwen cache fork receipt")
    for row in receipt["rows"]:
        if row["source_max_error"] != 0.:
            raise ValueError(f"{path}: a batched branch changed the saved prefix")
        groups = defaultdict(list)
        for run in row["runs"]:
            width = run["batch_size"]
            parity = run["shared_vs_dense"]
            serial = run["shared_vs_serial"]
            if (parity["same_two_tokens"] != width
                    or any(parity[k] != 0. for k in ("first_logit_gap", "shared_second_logit_gap", "shared_cache_gap"))
                    or not 0 <= serial["same_two_tokens"] <= serial["same_first_tokens"] <= width):
                raise ValueError(f"{path}: invalid cache comparison counts")
            for method in ("serial", "dense", "shared"):
                if run[method]["seconds"] <= 0 or run[method]["initial_owned_bytes"] <= 0:
                    raise ValueError(f"{path}: invalid measured branch cost")
            groups[width].append(run)
        for width, runs in sorted(groups.items()):
            matches = sum(run["shared_vs_serial"]["same_two_tokens"] for run in runs)
            yield MotifRecord(f"qwen-batched-cache-fork:{receipt['revision']}:{row['length']}:{width}",
                              "qwen-batched-cache-fork",
                              ("state:hybrid-prefix-cache", "edit:batched-recurrent-head", "->", "evidence:isolated-replay"),
                              ("borrowed-batch-view", "native-batched-verification", "serial-token-audit"),
                              (f"checkpoint:{receipt['checkpoint']}", f"prompt-tokens:{row['length']}",
                               f"branches:{width}", f"runs:{len(runs)}", f"serial-two-token-matches:{matches}"),
                              f"{path}#rows")


def _qwen_segmented_attention_records(root, path):
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-qwen-segmented-attention-v1":
        raise ValueError(f"{path}: unsupported segmented attention receipt")
    width, tolerance = receipt["batch_size"], receipt["tolerance"]
    for row in receipt["rows"]:
        if row["source_max_error"] != 0. or not row["runs"]:
            raise ValueError(f"{path}: expected paired runs with an unchanged source cache")
        for run in row["runs"]:
            evidence = run["equivalence"]
            if not 0 <= evidence["same_two_tokens"] <= evidence["same_first_tokens"] <= width:
                raise ValueError(f"{path}: invalid matched token counts")
            gaps = (evidence["first_logit_gap"], evidence["shared_second_logit_gap"], evidence["shared_cache_gap"])
            eligible = evidence["same_two_tokens"] == width and all(g is not None and 0 <= g <= tolerance for g in gaps)
            if run["eligible"] != eligible:
                raise ValueError(f"{path}: eligibility disagrees with equivalence measurements")
            for arm in ("native", "segmented"):
                measured = run[arm]
                kv = measured["after_two_decisions_owned_kv_bytes"]
                total = measured["after_two_decisions_bytes"]
                if measured["seconds"] <= 0 or not 0 < kv <= total:
                    raise ValueError(f"{path}: invalid measured branch cost")
        matches = sum(run["equivalence"]["same_two_tokens"] for run in row["runs"])
        eligible_runs = sum(run["eligible"] for run in row["runs"])
        kv_savings = min(run["native"]["after_two_decisions_owned_kv_bytes"]
                         - run["segmented"]["after_two_decisions_owned_kv_bytes"] for run in row["runs"])
        yield MotifRecord(f"qwen-segmented-attention:{receipt['revision']}:{row['length']}:{width}",
                          "qwen-segmented-attention",
                          ("state:shared-prefix", "state:private-tail", "->", "read:causal-attention"),
                          ("shared-prefix-attention", "stable-partition-merge", "native-cache-audit"),
                          (f"checkpoint:{receipt['checkpoint']}", f"prompt-tokens:{row['length']}", f"branches:{width}",
                           f"runs:{len(row['runs'])}", f"eligible-runs:{eligible_runs}", f"two-token-matches:{matches}",
                           f"min-owned-kv-bytes-saved:{kv_savings}"),
                          f"{path}#rows")


def _qwen_shared_trunk_records(root, path):
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-qwen-shared-trunk-v1" or receipt["source_max_error"] != 0.:
        raise ValueError(f"{path}: invalid shared trunk receipt")
    width, tolerance = receipt["batch_size"], receipt["tolerance"]
    for row in receipt["rows"]:
        layer, forced, runs = row["edit_layer"], row["forced_divergence"], row["runs"]
        if layer <= 0 or not runs:
            raise ValueError(f"{path}: expected an edit after a shared decoder layer and paired runs")
        for run in runs:
            baseline, shared, audit = run["baseline"], run["shared"], run["equivalence"]
            distinct = audit["distinct_continuation_tokens"]
            if (audit["token_matches"] != [width, width] or not 1 <= distinct <= width
                    or forced and distinct != width
                    or not all(0 <= audit[k] <= tolerance for k in ("max_logit_gap", "max_cache_gap"))
                    or shared["shared_layers_after_continuation"] != (layer if distinct == 1 else 0)):
                raise ValueError(f"{path}: invalid common trunk comparison")
            if not (0 < shared["cue_bytes"] < baseline["cue_bytes"]
                    and 0 < shared["continuation_bytes"] <= baseline["continuation_bytes"]
                    and 0 < shared["cue_seconds"] <= shared["total_seconds"]
                    and 0 < baseline["cue_seconds"] <= baseline["total_seconds"]):
                raise ValueError(f"{path}: invalid measured shared trunk cost")
        cue_savings = min(run["baseline"]["cue_bytes"] - run["shared"]["cue_bytes"] for run in runs)
        final_savings = min(run["baseline"]["continuation_bytes"] -
                            run["shared"]["continuation_bytes"] for run in runs)
        kind = "forced-divergence" if forced else "greedy"
        yield MotifRecord(f"qwen-shared-trunk:{receipt['revision']}:{layer}:{kind}",
                          "qwen-shared-trunk",
                          ("state:same-layer-prefix", "edit:single-recurrent-layer", "->", "state:candidate-tail"),
                          ("shared-upstream-execution", "fork-on-token-divergence", "full-width-cache-audit"),
                          (f"checkpoint:{receipt['checkpoint']}", f"edit-layer:{layer}", f"continuation:{kind}",
                           f"branches:{width}", f"runs:{len(runs)}", f"min-cue-bytes-saved:{cue_savings}",
                           f"min-continuation-bytes-saved:{final_savings}"),
                          f"{path}#rows")


def _qwen_grouped_trunk_records(root, path):
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-qwen-grouped-trunk-v1" or receipt["source_max_error"] != 0.:
        raise ValueError(f"{path}: invalid grouped trunk receipt")
    width, expected, runs = receipt["batch_size"], receipt["expected_group_counts"], receipt["runs"]
    if not runs or not expected or expected != sorted(expected) or expected[0] != 1 or expected[-1] != width:
        raise ValueError(f"{path}: invalid history schedule")
    savings = []
    for run in runs:
        baseline, grouped, comparisons = run["baseline"]["steps"], run["grouped"]["steps"], run["equivalence"]
        for target, a, b, comparison in zip(expected, baseline, grouped, comparisons, strict=True):
            if (b["histories"] != target or not 0 < b["cache_bytes"] <= a["cache_bytes"]
                    or not all(step["seconds"] > 0 for step in (a, b))
                    or comparison["top_token_matches"] != width
                    or not all(0 <= comparison[k] <= receipt["tolerance"]
                               for k in ("max_logit_gap", "max_cache_gap"))):
                raise ValueError(f"{path}: invalid grouped cache audit")
            savings.append(a["cache_bytes"] - b["cache_bytes"])
    yield MotifRecord(f"qwen-grouped-trunk:{receipt['revision']}:{receipt['edit_layer']}",
                      "qwen-grouped-trunk",
                      ("state:parent-history", "input:token-chunk", "->", "state:partitioned-layer-cache"),
                      ("history-refinement", "shared-upstream-execution", "full-width-cache-audit"),
                      (f"checkpoint:{receipt['checkpoint']}", f"branches:{width}", f"runs:{len(runs)}",
                       f"steps:{len(expected)}", f"max-cache-bytes-saved:{max(savings)}"),
                      f"{path}#runs")


def _recurrent_gate_learning_records(root):
    path = RECURRENT_GATE_LEARNING_RECEIPT
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-recurrent-gate-learning-v1":
        raise ValueError(f"{path}: unsupported receipt format")
    learned = defaultdict(list)
    for model in receipt["models"]:
        learned[model["family"], model["arm"]].extend(model["runs"])
    for (family, arm), runs in sorted(learned.items()):
        for run in runs:
            count = run["boundaries"]
            if not 0 <= count["matched"] <= min(count["teacher"], count["learned"]):
                raise ValueError(f"{path}: inconsistent boundary matches")
        switched = sum(run["regions"][-1] > 1 for run in runs)
        yield MotifRecord(f"recurrent-gate-learning:{family}:{arm}", "recurrent-gate-learning",
                          RECURRENT_LINE_SIGNATURE, ("matched-optimizer-updates", "held-out-boundary-audit"),
                          ("synthetic-trained-model", f"arm:{arm}", f"runs:{len(runs)}", f"switched-rollout:{switched}"),
                          f"{path}#models:{family}:{arm}")


def _recurrent_feature_solve_records(root):
    path = RECURRENT_FEATURE_SOLVE_RECEIPT
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-recurrent-feature-solve-v1":
        raise ValueError(f"{path}: unsupported receipt format")
    grouped = defaultdict(list)
    for row in receipt["rows"]:
        grouped[row["family"]].append(row["fits"])
    for family, runs in sorted(grouped.items()):
        if not all(0 < values["rank"] and 0 <= values["heldout_rmse"]
                   for fit in runs for values in fit.values()):
            raise ValueError(f"{path}: invalid fit evidence")
        yield MotifRecord(f"recurrent-feature-solve:{family}", "recurrent-gate-learning",
                          ("f64:one-step-transition-samples", "features:frozen-gate",
                           "->", "evidence:readout-span-and-fit-error"),
                          ("rank-revealing-least-squares", "frozen-feature-comparison"),
                          ("oracle-gate-control", f"runs:{len(runs)}", f"samples:{receipt['training_samples']}"),
                          f"{path}#rows:{family}")


def _boundary_transfer_records(root, path, method):
    receipt = _read(root, path)
    expected = {"fixed-bank": "visuaml-recurrent-boundary-transfer-v1",
                "spectral-router": "visuaml-adaptive-boundary-transfer-v1",
                "triage": "visuaml-boundary-transfer-triage-v1"}[method]
    if receipt.get("format") != expected:
        raise ValueError(f"{path}: unsupported receipt format")
    grouped = defaultdict(list)
    for row in receipt["rows"]:
        arms = row["arms"]
        if method != "fixed-bank":
            chosen = "transferred" if row["router"]["reuse"] else "scratch"
            if arms["routed"]["chosen"] != chosen or arms["routed"]["rollout_rmse"] != arms[chosen]["rollout_rmse"]:
                raise ValueError(f"{path}: inconsistent router decision evidence")
        if method == "triage":
            choice = arms["triage"]["chosen"]
            if choice not in ("transferred", "scratch", "spectral_only") or (
                arms["triage"]["rollout_rmse"] != arms[choice]["rollout_rmse"]
            ):
                raise ValueError(f"{path}: inconsistent triage decision evidence")
        grouped[row.get("distribution", "uniform"), row["regime"]].append(row)
    for (distribution, regime), rows in sorted(grouped.items()):
        operations = ("gate-direction-pullback", "matched-direction-search", "held-out-rollout")
        if method != "fixed-bank":
            operations += ("spectral-reuse-gate",)
        if method == "triage":
            operations += ("destination-only-direction-search",)
        yield MotifRecord(f"boundary-transfer:{method}:{distribution}:{regime}", "recurrent-boundary-transfer",
                          BOUNDARY_TRANSFER_SIGNATURE, operations,
                          ("synthetic-controlled", "known-coordinate-map", f"distribution:{distribution}",
                           f"regime:{regime}", f"fits:{len(rows)}"), f"{path}#rows")


def _boundary_anchor_records(root, path, *, active):
    receipt = _read(root, path)
    expected = "visuaml-active-boundary-anchors-v1" if active else "visuaml-boundary-anchor-alignment-v1"
    if receipt.get("format") != expected:
        raise ValueError(f"{path}: unsupported receipt format")
    groups = defaultdict(list)
    for row in receipt["rows"]:
        groups[row["pool" if active else "condition"]].append(row)
    for condition, rows in sorted(groups.items()):
        method = "active" if active else "paired"
        operations = ("scalar-score-pullback", "held-out-anchor-coverage", "held-out-rollout")
        if active:
            operations += ("smallest-eigenvalue-acquisition",)
        yield MotifRecord(f"boundary-anchor:{method}:{condition}", "recurrent-boundary-transfer",
                          BOUNDARY_ANCHOR_SIGNATURE, operations,
                          ("synthetic-controlled", "paired-stimuli", f"condition:{condition}", f"fits:{len(rows)}"),
                          f"{path}#rows")


def _curved_anchor_records(root, path, *, active):
    receipt = _read(root, path)
    expected = "visuaml-active-curvature-anchors-v1" if active else "visuaml-nonlinear-boundary-alignment-v1"
    if receipt.get("format") != expected:
        raise ValueError(f"{path}: unsupported receipt format")
    groups = defaultdict(list)
    for row in receipt["rows"]:
        if active:
            budget = str(receipt["rollout_budget"])
            for arm in row["arms"].values():
                result = arm[budget]
                if result["reused"] and not result["admitted"]:
                    raise ValueError(f"{path}: reused an unadmitted curved score")
        else:
            for name in ("joint_guard", "chart_guard"):
                chosen = row["arms"][name]["chosen"]
                if chosen != "scratch" and not row["charts"][chosen]["admitted"]:
                    raise ValueError(f"{path}: reused an unadmitted curved score")
        groups[row["pool" if active else "family"]].append(row)
    for condition, rows in sorted(groups.items()):
        method = "active" if active else "paired"
        operations = ("curved-score-pullback", "lifted-feature-coverage", "held-out-rollout")
        if active:
            operations += ("lifted-rank-acquisition",)
        yield MotifRecord(f"curved-anchor:{method}:{condition}", "recurrent-boundary-transfer",
                          BOUNDARY_ANCHOR_SIGNATURE, operations,
                          ("synthetic-controlled", "nonlinear-coordinate-map", f"condition:{condition}",
                           f"fits:{len(rows)}"), f"{path}#rows")


def _calibrated_gate_records(root, path, *, repair):
    receipt = _read(root, path)
    expected = "visuaml-gate-revision-repair-v1" if repair else "visuaml-calibrated-gate-rollouts-v1"
    if receipt.get("format") != expected:
        raise ValueError(f"{path}: unsupported receipt format")
    groups = defaultdict(int)
    for row in receipt["rows"]:
        arms = row["arms"]
        if repair and len({arm["target_labels"] for arm in arms.values()}) != 1:
            raise ValueError(f"{path}: unequal label cost")
        for arm in arms.values():
            steps = row["steps"] if repair else arm["steps"]
            episodes = row["episodes"] if repair else arm["episodes"]
            if (not 0 <= arm["wrong_accepted"] <= arm["accepted"] <= steps
                    or not 0 <= arm["episodes_with_error"] <= min(episodes, arm["wrong_accepted"])):
                raise ValueError(f"{path}: inconsistent rollout counts")
        groups[row["family"], row["condition"]] += 1
    method = "repair" if repair else "calibration"
    operations = ("episode-max-calibration", "exact-receiver-fallback")
    if repair:
        operations += ("active-offset-repair",)
    for (family, condition), fits in sorted(groups.items()):
        yield MotifRecord(f"selective-gate:{method}:{family}:{condition}", "recurrent-gate-calibration",
                          GATE_CALIBRATION_SIGNATURE, operations,
                          ("synthetic-controlled", "shared-branch-transitions", f"family:{family}",
                           f"condition:{condition}", f"fits:{fits}"), f"{path}#rows")


def _latent_geometry_records(root):
    path = LATENT_GEOMETRY_RECEIPT
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-latent-polar-geometry-v1":
        raise ValueError(f"{path}: unsupported receipt format")
    gate = receipt["configuration"]["relative_validation_cap"]
    groups = defaultdict(set)
    for row in receipt["cases"]:
        models = row["models"]
        candidates = ("recovered", "quadratic")
        for name, fitted in models.items():
            if fitted["accepted"] != (fitted["relative_error_visible"] < gate):
                raise ValueError(f"{path}: inconsistent chart validation")
        picked = next((name for name in candidates if name in models and models[name]["accepted"]), None)
        if picked != row["chosen_chart"]:
            raise ValueError(f"{path}: inconsistent chart choice")
        groups[row["family"], picked or "unresolved"].add(row["seed"])
    for (family, chart), seeds in sorted(groups.items()):
        yield MotifRecord(f"latent-polar:{family}:{chart}", "latent-polar-geometry", LATENT_GEOMETRY_SIGNATURE,
                          ("invariant-metric", "held-out-chart-validation"),
                          ("finite-replay", f"chart:{chart}", f"seeds:{len(seeds)}"),
                          f"{path}#summary:{family}")


def _binding_interaction_records(root):
    path = BINDING_INTERACTION_RECEIPT
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-local-binding-interactions-v1":
        raise ValueError(f"{path}: unsupported receipt format")
    for alias, row in sorted(receipt["models"].items()):
        mixed = row["mixed"]
        arms = mixed["arm_margins"]
        computed = [(joint - first) - (second - sham)
                    for sham, first, second, joint in zip(*(arms[k] for k in ("sham", "order", "repeat", "joint")),
                                                          strict=True)]
        if (row["held_out_rows"] != 4 * len(computed) or computed != mixed["live_contrasts"]
                or not row["clean_readout_restored_bitwise"]):
            raise ValueError(f"{path}: inconsistent matched activation replay")
        yield MotifRecord(f"local-binding-interaction:{alias}", "local-binding-interaction",
                          BINDING_INTERACTION_SIGNATURE, ("matched-activation-patch", "mixed-contrast"),
                          ("finite-replay", f"model:{alias}", f"projection-rank:{receipt['rank']}"),
                          f"{path}#models:{alias}")


def _binding_gradient_records(root):
    path = BINDING_GRADIENT_RECEIPT
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-local-binding-gradients-v1":
        raise ValueError(f"{path}: unsupported receipt format")
    for alias, row in sorted(receipt["models"].items()):
        measured = sum(len(batch["baseline"]) for batch in row["fixed_batch_scores"])
        if (measured != row["held_out_rows"] or not row["clean_replay_restored_bitwise"]
                or row["maximum_clean_gap"] >= 1e-7 or row["maximum_live_edit_gap"] >= 1e-7):
            raise ValueError(f"{path}: inconsistent cached replay")
        yield MotifRecord(f"local-binding-gradient:{alias}", "local-binding-gradient", BINDING_GRADIENT_SIGNATURE,
                          ("cached-suffix", "integrated-score-gradient", "norm-capped-edit"),
                          ("finite-replay", f"model:{alias}", "prompt-specific"),
                          f"{path}#models:{alias}")


def _binding_adjoint_records(root):
    path = BINDING_ADJOINT_RECEIPT
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-local-binding-adjoint-v1":
        raise ValueError(f"{path}: unsupported receipt format")
    for alias, row in sorted(receipt["models"].items()):
        count = row["held_out_rows"]
        if (len(row["clean_scores"]) != count or row["exact_full_hook_gap"]
                or not row["clean_replay_restored_bitwise"]):
            raise ValueError(f"{path}: inconsistent full-hook replay")
        for scope in ("effects", "half_budget_effects"):
            for arm in row[scope].values():
                if len(arm["scores"]) != count or len(arm["anchor_rms"]) != count:
                    raise ValueError(f"{path}: incomplete intervention evidence")
        yield MotifRecord(f"local-binding-adjoint:{alias}", "donor-free-binding-edit", BINDING_ADJOINT_SIGNATURE,
                          ("normalization-gradient", "low-rank-correction", "anchor-score-audit"),
                          ("finite-replay", f"model:{alias}", f"correction-rank:{receipt['rank']}"),
                          f"{path}#models:{alias}")


def _binding_forward_records(root):
    path = BINDING_FORWARD_RECEIPT
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-local-binding-forward-probes-v1":
        raise ValueError(f"{path}: unsupported receipt format")
    for alias, row in sorted(receipt["models"].items()):
        count = row["test_rows"]
        if (len(row["clean_scores"]) != count or not row["full_hook_guarded_match"]
                or any(len(arm["scores"]) != count for arm in row["results"].values())):
            raise ValueError(f"{path}: inconsistent forward replay")
        yield MotifRecord(f"local-binding-forward:{alias}", "forward-binding-edit", BINDING_FORWARD_SIGNATURE,
                          ("symmetric-forward-probes", "protected-score-nullspace"),
                          ("finite-replay", f"model:{alias}", f"probe-dimension:{receipt['dimensions']}"),
                          f"{path}#models:{alias}")


def _motif_probe_records(root):
    path = MOTIF_PROBE_RECEIPT
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-motif-probe-search-v1":
        raise ValueError(f"{path}: unsupported receipt format")
    budget = receipt["fit_budget"]
    for case in receipt["cases"]:
        for trial in case["results"]:
            outside = case["cohort"] == "outside_grammar"
            if not outside and any(
                trial[key] > trial["cutoff"]
                for key in ("true_passive_rms", "true_intervention_rms")
            ):
                raise ValueError(f"{path}: true response outside declared error bound")
            for arm in trial["arms"].values():
                selected = arm["selected"]
                if (arm["fits"] > budget or
                        (selected is not None and (outside or selected != case["target"]))):
                    raise ValueError(f"{path}: invalid bounded search outcome")
    yield MotifRecord("attention-probe:shared-readout", "attention-probe-screen", MOTIF_PROBE_SIGNATURE,
                      ("response-subspace-projection", "bounded-probe-noise"),
                      ("finite-replay", "shared-readout"), f"{path}#summary:new_composition")
    yield MotifRecord("attention-probe:fixed-observer", "attention-probe-screen", MOTIF_PROBE_SIGNATURE,
                      ("fixed-observer-cancellation", "bounded-probe-noise"),
                      ("finite-replay", "observer-specific-readout"), f"{path}#cases")


def _adaptive_probe_records(root):
    path = ADAPTIVE_PROBE_RECEIPT
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-adaptive-motif-probes-v1":
        raise ValueError(f"{path}: unsupported receipt format")
    budget = receipt["shortlist"]
    calls = receipt["target_calls"]
    for case in receipt["cases"]:
        known = not isinstance(case["target"], str)
        arms = case["arms"]
        if not {"adaptive_information", "adaptive_shortlist"}.issubset(arms):
            raise ValueError(f"{path}: missing adaptive policy")
        for row in arms.values():
            probes = row["probe_order"]
            ranks = row["true_rank"]
            verified = row["verified"]
            if len(probes) != calls or len(set(probes)) != calls or len(ranks) != calls:
                raise ValueError(f"{path}: inconsistent query count")
            matches = known and ranks[-1] <= budget
            if (row["full_fits"] > budget or bool(verified) != matches
                    or (verified and verified["architecture"] != case["target"])):
                raise ValueError(f"{path}: inconsistent shortlist verification")
    for mode, operation in (("information", "mixture-entropy-bound"),
                            ("shortlist", "expected-top-k-posterior")):
        yield MotifRecord(f"adaptive-attention-probe:{mode}", "adaptive-attention-probe", ADAPTIVE_PROBE_SIGNATURE,
                          ("bayesian-probe-selection", operation),
                          ("finite-replay", "shared-linear-readout"), f"{path}#summary")


def _expanded_grammar_records(root):
    path = EXPANDED_GRAMMAR_RECEIPT
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-motif-grammar-expansion-v1":
        raise ValueError(f"{path}: unsupported receipt format")
    verified = set()
    for case in receipt["cases"]:
        clean = case["results"][0]
        if clean["noise"] != 0:
            raise ValueError(f"{path}: expected clean discovery first")
        for row in clean["arms"].values():
            match = row["verified"]
            if match is None or not match["canonical_match"]:
                continue
            names = tuple(match["atoms"])
            if (case["cohort"] in ("single", "outside") or len(names) != 2
                    or names != tuple(case["target"])
                    or max(match["size_error"], match["rollout_error"]) >= 1e-9):
                raise ValueError(f"{path}: invalid composed motif verification")
            verified.add(names)
    harvested = receipt["harvested_pairs"]
    graphs = {tuple(branch["branch"] for branch in graph["paths"]): graph for graph in harvested}
    if set(graphs) != verified or len(graphs) != len(harvested):
        raise ValueError(f"{path}: harvested motifs do not match verified pairs")
    for branches in sorted(graphs):
        graph = graphs[branches]
        key = "+".join(branches)
        operations = tuple(dict.fromkeys(
            op for branch in graph["paths"] for op in branch["operators"]
        ))
        tags = ("finite-replay", *(f"branch:{branch}" for branch in branches))
        yield MotifRecord(f"composed-attention:{key}", "expanded-attention-motif",
                          EXPANDED_GRAMMAR_SIGNATURE, (graph["operation"], *operations), tags,
                          f"{path}#harvested_pairs:{key}")


def _coupled_grammar_records(root):
    path = COUPLED_GRAMMAR_RECEIPT
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-motif-coupled-grammar-v1":
        raise ValueError(f"{path}: unsupported receipt format")
    seen = set()
    for case in receipt["cases"]:
        clean = case["runs"][0]
        if clean["noise"] != 0:
            raise ValueError(f"{path}: expected clean discovery first")
        found = clean["accepted"]
        if found is None or not found["canonical_match"]:
            continue
        mode, kind, atoms = found["mode"], found["gate_kind"], found["atoms"]
        if (atoms != case["truth"]["branches"] or case["cohort"] == "outside"
                or max(found["shape_error"], found["rollout_error"]) >= 1e-9):
            raise ValueError(f"{path}: invalid coupled motif verification")
        if mode == "additive" and kind is None and len(atoms) == 3:
            operations = ("add-three-branches",)
            suffix = "three-branch-sum"
        elif mode == "product" and kind == "real-affine-product" and len(atoms) == 2:
            operations = ("multiply-messages", "shared-quadratic-gate", "factor-real-affine")
            suffix = kind
        elif mode == "product" and kind == "irreducible-real-quadratic" and len(atoms) == 2:
            operations = ("multiply-messages", "shared-quadratic-gate", "negative-discriminant")
            suffix = kind
        else:
            raise ValueError(f"{path}: invalid coupled topology")
        key = f"coupled:{suffix}:{'+'.join(atoms)}"
        if key not in seen:
            seen.add(key)
            yield MotifRecord(key, "coupled-attention-motif", COUPLED_GRAMMAR_SIGNATURE,
                              operations, ("finite-replay", suffix, *(f"branch:{a}" for a in atoms)),
                              f"{path}#cases:{case['seed']}")


def _gate_learning_records(root):
    path = GATE_LEARNING_RECEIPT
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-multiplicative-gate-learning-v1":
        raise ValueError(f"{path}: unsupported receipt format")
    for graph in receipt["graphs"]:
        if (graph["migration_error"] or graph["factor_spectrum_min"][0]
                or graph["squared_gap_min"] <= 0):
            raise ValueError(f"{path}: invalid checkpoint or local spectrum")
    for trial in receipt["trials"]:
        arms = trial["arms"]
        if (not 0 <= trial["graph"] < len(receipt["graphs"])
                or arms["factor"]["trajectory"][-1]["squared_gap"]
                or arms["squared_gap"]["migration_max_change"]):
            raise ValueError(f"{path}: invalid learning replay")
        if trial["task"] != "irreducible":
            edit = arms["port_learning"]
            if (edit["migration_max_change"] or not 0 < edit["replaced_labels"] < edit["total_labels"]
                    or not edit["held_port"]["port_factor"]["correct_branch_sign"]):
                raise ValueError(f"{path}: invalid signed-gap intervention")
    for mode, operation, scope in (
        ("invariant", "zero-half-gap-trajectory", "shared-input"),
        ("squared-gap", "function-preserving-checkpoint-map", "shared-input"),
        ("input-probes", "learn-signed-gap", "independent-gate-inputs"),
    ):
        yield MotifRecord(f"multiplicative-gate-learning:{mode}", "gate-splitting-learning",
                          GATE_LEARNING_SIGNATURE, (operation, "affine-gate-product"),
                          ("finite-replay", scope), f"{path}#summary")


def _qwen_gate_transport_records(root):
    path = QWEN_GATE_TRANSPORT_RECEIPT
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-local-qwen-gate-transport-v1":
        raise ValueError(f"{path}: unsupported receipt format")
    for row in receipt["layers"]:
        count = row["prompts"]
        if (len(row["clean"]) != count or not row["controls"]["full_hook_match"]
                or any(len(arm["scores"]) != count for arm in row["norm_matched"].values())):
            raise ValueError(f"{path}: inconsistent gate replay")
        for method, trials in row["methods"].items():
            channels = row["selected_channels"][method]
            if len(set(channels)) != receipt["channels"]:
                raise ValueError(f"{path}: inconsistent channel selection")
            for trial in trials:
                if len(trial["scores"]) != count or len(trial["linear_effect"]) != count:
                    raise ValueError(f"{path}: incomplete score transport")
        yield MotifRecord(f"local-qwen-gate-transport:{row['layer']}", "qwen-gate-transport",
                          QWEN_GATE_TRANSPORT_SIGNATURE,
                          ("opposing-port-rescale", "reciprocal-port-control", "matched-residual-norm"),
                          ("finite-replay", "model:qwen", f"block:{row['layer']}"),
                          f"{path}#layers:{row['layer']}")


def _qwen_curvature_records(root):
    path = QWEN_CURVATURE_RECEIPT
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-local-qwen-curvature-transport-v1":
        raise ValueError(f"{path}: unsupported receipt format")
    for row in receipt["layers"]:
        count = row["prompts"]
        stages = row["stages"]
        selected = row["selected_stage"]
        if selected not in stages or len(row["training_stage_rms"]) != len(stages):
            raise ValueError(f"{path}: invalid stage selection")
        for trial in row["test"]:
            if (len(trial["score_midpoints"]) != count or len(trial["innovations"]) != count
                    or any(len(terms) != len(stages) for terms in trial["innovations"])):
                raise ValueError(f"{path}: incomplete midpoint replay")
        finite = row["test"][-1]["finite_replay"]
        if len(finite["scores"]) != count or not 0 <= finite["same_sign_count"] <= count:
            raise ValueError(f"{path}: inconsistent finite replay")
        yield MotifRecord(f"local-qwen-curvature:{row['origin']}", "qwen-curvature-transport",
                          QWEN_CURVATURE_SIGNATURE,
                          ("score-cotangent", "stage-midpoint-innovation", "finite-midpoint-replay"),
                          ("finite-replay", f"source-block:{row['origin']}", f"selected-stage:{selected}"),
                          f"{path}#layers:{row['origin']}")


def _qwen_mlp_midpoint_records(root):
    path = QWEN_MLP_MIDPOINT_RECEIPT
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-local-qwen-mlp-midpoint-v1":
        raise ValueError(f"{path}: unsupported receipt format")
    count = receipt["held_out_rows"]
    parts = receipt["parts"]
    if (receipt["selected_part"] not in parts or len(receipt["stage_scores"]) != count
            or len(receipt["finite_component_scores"]) != count
            or any(len(row) != len(parts) for row in receipt["finite_component_scores"])
            or receipt["max_finite_closure_error"] >= 2e-5):
        raise ValueError(f"{path}: incomplete MLP midpoint replay")
    for trials in ("unmatched", "norm_matched", "train_calibrated"):
        if any(len(row["score_effects"]) != count for row in receipt[trials].values()):
            raise ValueError(f"{path}: incomplete component removal")
    yield MotifRecord(f"qwen-mlp-midpoint:{receipt['destination']}", "qwen-gate-midpoint",
                      QWEN_MLP_MIDPOINT_SIGNATURE,
                      ("product-midpoint-split", "finite-component-removal", "matched-residual-norm"),
                      ("finite-replay", f"selected:{receipt['selected_part']}",
                       f"destination-block:{receipt['destination']}"), f"{path}#finite_component_rms")


def _gated_model_transfer_records(root):
    path = GATED_MODEL_TRANSFER_RECEIPT
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-local-gated-model-transfer-v1":
        raise ValueError(f"{path}: unsupported receipt format")
    for row in receipt["models"]:
        if not row["live_first_batch_match"] or len(row["rms_finite_parts"]) != len(receipt["parts"]):
            raise ValueError(f"{path}: missing full-model or component check")
        for batch in row["batches"]:
            if (len(batch["stage_change"]) != len(batch["finite_parts"])
                    or batch["wrapped_reconstruction_relative_error"] >= .003
                    or any(len(parts) != len(receipt["parts"]) for parts in batch["finite_parts"])):
                raise ValueError(f"{path}: inconsistent finite product allocation")
        post_norm = row["batches"][0]["after_norm_present"]
        yield MotifRecord(f"local-gated-transfer:{row['model']}", "pretrained-gate-transfer",
                          GATED_MODEL_TRANSFER_SIGNATURE,
                          ("weighted-midpoint-product", "finite-component-removal"),
                          ("finite-replay", f"model:{row['model']}", f"post-rmsnorm:{str(post_norm).lower()}"),
                          f"{path}#models:{row['model']}")


def _qwen_edit_composition_records(root):
    path = QWEN_EDIT_COMPOSITION_RECEIPT
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-local-qwen-edit-composition-v1":
        raise ValueError(f"{path}: unsupported receipt format")
    if not receipt["full_hook_match"] or len(receipt["anchor_token_ids"]) != 16:
        raise ValueError(f"{path}: missing live validation or token audit")
    for run in receipt["scales"]:
        count = run["held_out_rows"]
        data = run["data"]
        if any(len(values) != count for values in data.values()):
            raise ValueError(f"{path}: inconsistent edit trajectories")
        for mixed, reroute, tail in zip(data["interaction"], data["gate_rerouting"],
                                        data["tail_interaction"], strict=True):
            if abs(mixed - (reroute + tail)) > 1e-12:
                raise ValueError(f"{path}: inconsistent interaction decomposition")
    a, b = receipt["blocks"]
    yield MotifRecord(f"local-qwen-edit-composition:{a}-{b}", "pretrained-gate-edit-composition",
                      QWEN_EDIT_COMPOSITION_SIGNATURE,
                      ("frozen-downstream-edit", "local-product-jvp", "gate-effect-compensation"),
                      ("finite-replay", "model:qwen", f"blocks:{a},{b}"), f"{path}#scales")


def _qwen_three_gate_records(root):
    path = QWEN_THREE_GATE_RECEIPT
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-local-qwen-three-gate-v1" or not receipt["full_hook_match"]:
        raise ValueError(f"{path}: unsupported or unverified receipt")
    for run in receipt["scales"]:
        count = run["rows"]
        data = run["data"]
        if (any(len(values) != count for values in data.values())
                or any(len(est["scores"]) != count for est in run["estimates"].values())):
            raise ValueError(f"{path}: incomplete score cube")
        for triple, tail, gate in zip(data["triple"], data["tail"], data["gate_context"], strict=True):
            if abs(triple-tail-gate) > 1e-12:
                raise ValueError(f"{path}: inconsistent third-order decomposition")
    blocks = ",".join(map(str, receipt["blocks"]))
    yield MotifRecord("local-qwen-three-gate", "pretrained-gate-edit-composition",
                      QWEN_THREE_GATE_SIGNATURE,
                      ("third-finite-difference", "mixed-product-hessian", "local-three-edit-prediction"),
                      ("finite-replay", "model:qwen", f"blocks:{blocks}"), f"{path}#scales")


def _qwen_gate_quadrature_records(root):
    path = QWEN_GATE_QUADRATURE_RECEIPT
    receipt = _read(root, path)
    if (receipt.get("format") != "visuaml-local-qwen-gate-quadrature-v1"
            or not receipt["full_hook_strong_match"] or not receipt["known_scales_replayed"]):
        raise ValueError(f"{path}: unsupported or unverified quadrature receipt")
    for row in receipt["trials"]:
        count = row["rows"]
        if (len(row["target"]) != count or row["pairwise_error_rms"] <= 0
                or any(len(method["scores"]) != count for method in row["methods"].values())):
            raise ValueError(f"{path}: incomplete quadrature score comparison")
    layers = ",".join(map(str, receipt["blocks"]))
    yield MotifRecord("local-qwen-gate-quadrature", "pretrained-gate-edit-composition",
                      QWEN_GATE_QUADRATURE_SIGNATURE,
                      ("midpoint-path-integration", "gauss-path-integration", "selected-forward-control"),
                      ("finite-replay", "model:qwen", f"blocks:{layers}"), f"{path}#trials")


def _qwen_token_relays_records(root):
    path = QWEN_TOKEN_RELAYS_RECEIPT
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-local-qwen-token-relays-v1" or not receipt["full_model_match"]:
        raise ValueError(f"{path}: unverified token relay receipt")
    rows = len(receipt["distances"])
    arms = receipt["arms"]
    if any(arm["rows"] != rows or len(arm["triple_name_effect"]) != rows for arm in arms.values()):
        raise ValueError(f"{path}: incomplete relay measurement")
    if arms["future"]["max_all_a_effect"] or arms["clamp_both"]["max_all_a_effect"]:
        raise ValueError(f"{path}: nonzero negative control")
    yield MotifRecord("local-qwen-token-relays", "pretrained-gate-edit-composition",
                      QWEN_TOKEN_RELAYS_SIGNATURE,
                      ("position-conditioned-attention-cut", "causal-future-check", "three-gate-relay"),
                      ("finite-replay", "model:qwen", "readout-local-clamp"), f"{path}#arms")


def _qwen_head_relay_records(root):
    path = QWEN_HEAD_RELAY_RECEIPT
    receipt = _read(root, path)
    if (receipt.get("format") != "visuaml-local-qwen-head-relay-v1"
            or not receipt["all_heads_match_prior"] or not receipt["independent_key_value_hooks"]):
        raise ValueError(f"{path}: unsupported or unverified head relay")
    count = receipt["test_rows"]
    if (any(len(row["triple_scores"]) != count or len(row["single_scores"]) != count
            for row in receipt["methods"].values())
            or any(len(set(heads)) != 3 for heads in receipt["selected"].values())):
        raise ValueError(f"{path}: incomplete head relay scores")
    yield MotifRecord("local-qwen-head-relay", "pretrained-gate-edit-composition",
                      QWEN_HEAD_RELAY_SIGNATURE,
                      ("attention-weight-value-split", "source-port-restore", "held-out-head-subset"),
                      ("finite-replay", "model:qwen", f"block:{receipt['target_block']}"), f"{path}#methods")


def _qwen_one_token_attention_records(root):
    path = QWEN_ONE_TOKEN_ATTENTION_RECEIPT
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-local-qwen-one-token-attention-v1":
        raise ValueError(f"{path}: unsupported single-token attention replay")
    count = receipt["rows"]
    trials = receipt["trials"]
    if ([trial["scale"] for trial in trials] != [0.25, 0.5, 0.75, 0.9]
            or count <= 0 or any(
                set(trial["methods"]) != {"analytic", "linear"}
                or len(trial["actual_joint"]) != count
                or len(trial["actual_conditional_triple"]) != count
                or any(len(method["joint_scores"]) != count for method in trial["methods"].values())
                for trial in trials)):
        raise ValueError(f"{path}: incomplete single-token attention scores")
    yield MotifRecord("local-qwen-one-token-attention", "pretrained-gate-edit-composition",
                      QWEN_ONE_TOKEN_ATTENTION_SIGNATURE,
                      ("single-source-odds-update", "compiled-rms-trajectory", "conditional-score-replay"),
                      ("finite-replay", "model:qwen", "block:22"), f"{path}#trials")


def _qwen_attention_composition_records(root):
    path = QWEN_ATTENTION_COMPOSITION_RECEIPT
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-local-qwen-attention-composition-v1":
        raise ValueError(f"{path}: unsupported attention composition")
    trials = receipt["trials"]
    count = receipt["rows"]
    if (count <= 0 or len(trials) != 10
            or set(receipt["head_interactions"]) != {"1+2", "1+3", "2+3", "1+2+3"}
            or any(len(trial["strengths"]) != 3 or not {"compact", "additive"} <= trial.keys()
                   for trial in trials)
            or any(len(trial.get("actual_name_margins", ())) != count
                   for trial in trials if all(trial["strengths"]))):
        raise ValueError(f"{path}: incomplete attention composition trials")
    yield MotifRecord("local-qwen-attention-composition", "pretrained-gate-edit-composition",
                      ATTENTION_COMPOSITION_SIGNATURE,
                      ("shared-softmax-normalization", "finite-source-interactions"),
                      ("finite-replay", "model:qwen", "block:22"), f"{path}#head_interactions")


def _gpt2_attention_composition_records(root):
    path = GPT2_ATTENTION_COMPOSITION_RECEIPT
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-local-gpt2-attention-composition-v1":
        raise ValueError(f"{path}: unsupported GPT-2 attention composition")
    count = receipt["rows"]
    blocks = receipt["blocks"]
    if count <= 0 or set(blocks) != {"7", "11"}:
        raise ValueError(f"{path}: incomplete GPT-2 block coverage")
    for block, row in blocks.items():
        trials = row["trials"]
        if (len(trials) != 10 or len(set(row["channels"])) != 64
                or set(row["head_interactions"]) != {"1+2", "1+3", "2+3", "1+2+3"}
                or any(len(trial["strengths"]) != 3 or not {"compact", "additive"} <= trial.keys()
                       for trial in trials)
                or any(len(trial.get("actual_name_margins", ())) != count
                       for trial in trials if all(trial["strengths"]))):
            raise ValueError(f"{path}: incomplete GPT-2 block {block} trials")
        yield MotifRecord(f"local-gpt2-attention-composition:{block}", "pretrained-gate-edit-composition",
                          ATTENTION_COMPOSITION_SIGNATURE,
                          ("shared-softmax-normalization", "finite-source-interactions"),
                          ("finite-replay", "model:gpt2", f"block:{block}"), f"{path}#blocks/{block}")


def _gpt2_query_moment_records(root):
    path = GPT2_QUERY_MOMENTS_RECEIPT
    receipt = _read(root, path)
    blocks = receipt["blocks"]
    if (receipt.get("format") != "visuaml-local-gpt2-query-moments-v1"
            or receipt["rows"] <= 0 or set(blocks) != {"7", "11"}):
        raise ValueError(f"{path}: unsupported query moment experiment")
    for block, trials in blocks.items():
        if ([trial["strength"] for trial in trials] != [0.25, 0.5, 1., 2., 4.]
                or any(set(trial["orders"]) != {"0", "1", "2", "4", "6", "8"}
                       for trial in trials)):
            raise ValueError(f"{path}: incomplete query moment trials")
        yield MotifRecord(f"local-gpt2-query-moments:{block}", "pretrained-attention-sensitivity",
                          QUERY_MOMENTS_SIGNATURE,
                          ("query-value-covariance", "directional-moment-replay"),
                          ("finite-replay", "model:gpt2", f"block:{block}"), f"{path}#blocks/{block}")


def _gpt2_query_learning_records(root):
    path = GPT2_QUERY_LEARNING_RECEIPT
    receipt = _read(root, path)
    budgets = receipt["budgets"]
    if (receipt.get("format") != "visuaml-local-gpt2-query-learning-v1"
            or set(budgets) != {"2.0", "8.0", "24.0"} or receipt["rank"] != 8
            or set(receipt["rows"]) != {"train", "test"} or min(receipt["rows"].values()) <= 0
            or any(set(arms) != {"margin", "tangent", "full", "random-42", "random-71", "random-99"}
                   for arms in budgets.values())):
        raise ValueError(f"{path}: incomplete GPT-2 query learning experiment")
    if any(len(arm["loss_trace"]) != receipt["steps"] or not {"train", "test"} <= arm.keys()
           for arms in budgets.values() for arm in arms.values()):
        raise ValueError(f"{path}: incomplete GPT-2 query learning traces")
    yield MotifRecord("local-gpt2-query-learning", "pretrained-attention-sensitivity",
                      QUERY_LEARNING_SIGNATURE,
                      ("task-margin-jacobian", "norm-bounded-query-fitting", "held-out-query-transfer"),
                      ("finite-replay", "model:gpt2", "block:11"), f"{path}#budgets")


def _gpt2_query_protection_records(root):
    path = GPT2_QUERY_PROTECTION_RECEIPT
    receipt = _read(root, path)
    budgets = receipt["budgets"]
    if (receipt.get("format") != "visuaml-local-gpt2-query-protection-v1"
            or set(budgets) != {"2.0", "8.0"} or receipt["target_test_rows"] <= 0
            or not 0 < receipt["forbidden_rank"] <= len(receipt["calibration_prompts"]) * (receipt["top"] - 1)
            or any(set(arms) != {"free", "fisher", "finite", "null", "random-null"}
                   for arms in budgets.values())):
        raise ValueError(f"{path}: incomplete GPT-2 query protection experiment")
    for arms in budgets.values():
        for arm in arms.values():
            if (len(arm["train_loss_trace"]) != receipt["steps"] or any(
                    len(arm[key]["per_prompt_full_vocab_kl"]) != len(receipt[key + "_prompts"])
                    for key in ("calibration", "held_out"))):
                raise ValueError(f"{path}: incomplete query protection traces")
    yield MotifRecord("local-gpt2-query-protection", "pretrained-attention-sensitivity",
                      QUERY_PROTECTION_SIGNATURE,
                      ("calibrated-fisher-nullspace", "conditional-kl-penalty", "full-vocabulary-preservation"),
                      ("finite-replay", "model:gpt2", "block:11"), f"{path}#budgets")


def _query_sequence_records(root, path, model, block):
    receipt = _read(root, path)
    orders = receipt["orders"]
    tasks = set(receipt["rows"])
    if (receipt.get("format") != f"visuaml-local-{model}-query-sequence-v1"
            or set(orders) != {"names/capitals/opposites", "opposites/capitals/names"}
            or tasks != {"names", "capitals", "opposites"}):
        raise ValueError(f"{path}: incomplete sequential query experiment")
    expected_arms = {"free", "generic", "refreshed"}
    if model == "gpt2":
        expected_arms.add("frozen")
    for order, arms in orders.items():
        if set(arms) != expected_arms:
            raise ValueError(f"{path}: missing sequential fit comparison")
        for stages in arms.values():
            if ([stage["trained"] for stage in stages] != order.split("/")
                    or any(set(stage["held_out_tasks"]) != tasks
                           or len(stage["unrelated"]["per_prompt_full_vocab_kl"]) != len(receipt["unrelated_prompts"])
                           for stage in stages)):
                raise ValueError(f"{path}: incomplete sequential measurements")
    yield MotifRecord(f"local-{model}-query-sequence", "pretrained-attention-sensitivity",
                      QUERY_SEQUENCE_SIGNATURE,
                      ("sequential-query-fitting", "refreshed-margin-protection", "held-out-task-retention"),
                      ("finite-replay", f"model:{model}", f"block:{block}"), f"{path}#orders")


def _gpt2_query_correction_records(root):
    path = GPT2_QUERY_CORRECTION_RECEIPT
    receipt = _read(root, path)
    orders = receipt["orders"]
    if (receipt.get("format") != "visuaml-local-gpt2-query-correction-v1"
            or set(orders) != {"names/capitals/opposites", "opposites/capitals/names"}
            or receipt["chunks"] <= 0):
        raise ValueError(f"{path}: incomplete GPT-2 correction experiment")
    for order, policies in orders.items():
        if set(policies) != {"refresh-within-task", "correct-within-task"}:
            raise ValueError(f"{path}: missing finite correction comparison")
        for policy, stages in policies.items():
            if [stage["trained"] for stage in stages] != order.split("/"):
                raise ValueError(f"{path}: incomplete sequential correction measurements")
            for position, stage in enumerate(stages):
                expected = receipt["chunks"] if position and policy == "correct-within-task" else 0
                if (len(stage["repairs"]) != expected
                        or any(r["after_rms"] > r["before_rms"] for r in stage["repairs"])):
                    raise ValueError(f"{path}: incomplete or invalid repair traces")
    yield MotifRecord("local-gpt2-query-correction", "pretrained-attention-sensitivity",
                      QUERY_CORRECTION_SIGNATURE,
                      ("within-task-jacobian-refresh", "finite-margin-repair", "held-out-task-retention"),
                      ("finite-replay", "model:gpt2", "block:11"), f"{path}#orders")


def _gpt2_query_coverage_records(root):
    path = GPT2_QUERY_COVERAGE_RECEIPT
    receipt = _read(root, path)
    orders = receipt["orders"]
    if (receipt.get("format") != "visuaml-local-gpt2-query-coverage-v1"
            or set(orders) != {"names/capitals/opposites", "opposites/capitals/names"}
            or receipt["selected_per_previous_task"] <= 0):
        raise ValueError(f"{path}: unsupported query coverage experiment")
    count = receipt["selected_per_previous_task"]
    for order, arms in orders.items():
        tasks = order.split("/")
        if set(arms) != {"original", "random-23", "random-47", "diverse"}:
            raise ValueError(f"{path}: missing coverage comparison")
        for stages in arms.values():
            if [stage["trained"] for stage in stages] != tasks:
                raise ValueError(f"{path}: incomplete coverage stages")
            for i, stage in enumerate(stages):
                prior = set(tasks[:i])
                if (stage["protected_rank"] != receipt["generic_rank"] + count * i
                        or any(set(stage[key]) != prior for key in (
                            "selected_rows", "held_out_slope_energy_covered", "held_out_margin_movement_rms"))
                        or any(len(set(rows)) != count for rows in stage["selected_rows"].values())):
                    raise ValueError(f"{path}: incomplete equal-rank coverage measurements")
    yield MotifRecord("local-gpt2-query-coverage", "pretrained-attention-sensitivity",
                      QUERY_COVERAGE_SIGNATURE,
                      ("equal-rank-protection", "calibration-prompt-selection", "held-out-gradient-coverage"),
                      ("finite-replay", "model:gpt2", "block:11"), f"{path}#orders")


def _gpt2_query_alignment_records(root):
    path = GPT2_QUERY_ALIGNMENT_RECEIPT
    receipt = _read(root, path)
    orders = receipt["orders"]
    if (receipt.get("format") != "visuaml-local-gpt2-query-alignment-v1"
            or set(orders) != {"names/capitals/opposites", "opposites/capitals/names"}
            or receipt["selected_per_previous_task"] != 8):
        raise ValueError(f"{path}: unsupported GPT-2 update alignment")
    for order, arms in orders.items():
        tasks = order.split("/")
        if set(arms) != {"original", "diverse", "initial-step", "pilot-step"}:
            raise ValueError(f"{path}: incomplete update alignment comparison")
        for arm, stages in arms.items():
            if [stage["trained"] for stage in stages] != tasks:
                raise ValueError(f"{path}: incomplete update alignment stages")
            for i, stage in enumerate(stages):
                if (stage["protected_rank"] != receipt["generic_rank"] + 8 * i
                        or set(stage["held_out_linear_margin_movement_rms"]) != set(tasks[:i])
                        or (i and arm in {"initial-step", "pilot-step"}
                            and not 0 <= stage["proposal_squared_norm_removed"] <= 1)):
                    raise ValueError(f"{path}: invalid directional calibration evidence")
    yield MotifRecord("local-gpt2-query-alignment", "pretrained-attention-sensitivity",
                      QUERY_ALIGNMENT_SIGNATURE,
                      ("update-aligned-calibration", "first-order-margin-forecast", "held-out-task-retention"),
                      ("finite-replay", "model:gpt2", "block:11"), f"{path}#orders")


def _query_routing_records(root):
    path = QUERY_ROUTING_RECEIPT
    receipt = _read(root, path)
    models = receipt["models"]
    if receipt.get("format") != "visuaml-local-query-routing-v1" or set(models) != {"gpt2", "qwen"}:
        raise ValueError(f"{path}: unsupported task-routing evidence")
    for model, row in models.items():
        if (set(row["tasks"]) != {"names", "capitals", "opposites"}
                or set(row["audits"]) != {"standard", "keyword"}):
            raise ValueError(f"{path}: incomplete routing outcomes")
        if any(sum(route["route_counts"].values()) != measured["rows"]
               for measured in (*row["tasks"].values(), *row["audits"].values())
               for route in measured["routing"].values()):
            raise ValueError(f"{path}: incomplete routing counts")
        yield MotifRecord(f"local-query-routing:{model}", "pretrained-attention-sensitivity",
                          QUERY_ROUTING_SIGNATURE,
                          ("residual-conditioned-query-routing", "selective-query-update", "false-activation-audit"),
                          ("finite-replay", f"model:{model}"), f"{path}#models/{model}")


def _incremental_query_routing_records(root):
    path = INCREMENTAL_QUERY_ROUTING_RECEIPT
    receipt = _read(root, path)
    models = receipt["models"]
    if (receipt.get("format") != "visuaml-local-query-routing-incremental-v1"
            or set(models) != {"gpt2", "qwen"}):
        raise ValueError(f"{path}: unsupported incremental task routing")
    for model, row in models.items():
        if (set(row["orders"]) != {"names/capitals/opposites", "opposites/capitals/names"}
                or not 0 <= row["max_difference_from_batch_fit"] <= 3e-12
                or set(row["final_live"]) != {"statistics", "independent"}):
            raise ValueError(f"{path}: incomplete incremental checks")
        for order, stages in row["orders"].items():
            if ([stage["installed"] for stage in stages] != order.split("/")
                    or any(set(stage) != {"installed", "statistics", "independent"} for stage in stages)):
                raise ValueError(f"{path}: incomplete task installation trace")
        yield MotifRecord(f"local-query-routing-incremental:{model}", "pretrained-attention-sensitivity",
                          INCREMENTAL_QUERY_ROUTING_SIGNATURE,
                          ("ridge-sufficient-statistics", "sequential-route-installation", "route-retention"),
                          ("finite-replay", f"model:{model}"), f"{path}#models/{model}")


def _query_routing_support_records(root):
    path = QUERY_ROUTING_SUPPORT_RECEIPT
    receipt = _read(root, path)
    models = receipt["models"]
    if (receipt.get("format") != "visuaml-local-query-routing-support-v1"
            or set(models) != {"gpt2", "qwen"} or receipt["audited_policy"] != "support:0:0.2"):
        raise ValueError(f"{path}: unsupported task support evidence")
    for model, row in models.items():
        if (set(row["orders"]) != {"names/capitals/opposites", "opposites/capitals/names"}
                or set(row["live"]) != {"opposites-only", "final"}):
            raise ValueError(f"{path}: incomplete open-set routing runs")
        for order, stages in row["orders"].items():
            if ([s["installed"] for s in stages] != order.split("/")
                    or any(set(s["arms"]) != {"ridge-gap", *(
                        f"support:{fold}:{level}" for fold in range(3) for level in (0.2, 0.4))}
                           for s in stages)):
                raise ValueError(f"{path}: missing threshold or calibration-split comparison")
        yield MotifRecord(f"local-query-routing-support:{model}", "pretrained-attention-sensitivity",
                          QUERY_ROUTING_SUPPORT_SIGNATURE,
                          ("class-conditional-support", "open-set-veto", "live-false-activation-audit"),
                          ("finite-replay", f"model:{model}"), f"{path}#models/{model}")


def _query_paraphrase_support_records(root):
    path = QUERY_PARAPHRASE_SUPPORT_RECEIPT
    receipt = _read(root, path)
    models = receipt["models"]
    if (receipt.get("format") != "visuaml-local-query-paraphrase-support-v1"
            or set(models) != {"gpt2", "qwen"}):
        raise ValueError(f"{path}: unsupported paraphrase support evidence")
    modes = {"expanded", "projected", "projected-relative"}
    arms = {"ridge-gap", *(f"{mode}:{i}" for mode in modes for i in range(3))}
    for model, row in models.items():
        if (set(row["orders"]) != {"names/capitals/opposites", "opposites/capitals/names"}
                or set(row["live"]) != {"opposites-only", "final"}
                or any(set(a) != modes for a in row["live"].values())
                or len(row["template_ranks"]) != 3
                or any(not 0 < rank <= 9 for rank in row["template_ranks"])):
            raise ValueError(f"{path}: incomplete paraphrase-aware audits")
        for order, stages in row["orders"].items():
            if ([s["installed"] for s in stages] != order.split("/")
                    or any(set(s["arms"]) != arms for s in stages)):
                raise ValueError(f"{path}: incomplete paraphrase calibration comparisons")
        yield MotifRecord(f"local-query-paraphrase-support:{model}", "pretrained-attention-sensitivity",
                          QUERY_PARAPHRASE_SUPPORT_SIGNATURE,
                          ("template-subspace-projection", "background-relative-support", "open-set-veto"),
                          ("finite-replay", f"model:{model}"), f"{path}#models/{model}")


def _query_relative_ablation_records(root):
    path = QUERY_RELATIVE_ABLATION_RECEIPT
    receipt = _read(root, path)
    models = receipt["models"]
    if (receipt.get("format") != "visuaml-local-query-relative-ablation-v1"
            or set(models) != {"gpt2", "qwen"}):
        raise ValueError(f"{path}: unsupported matched-suffix evidence")
    for model, row in models.items():
        if (len(row["quoted_prompts"]) != 12
                or set(row["paired_rows"]) != {"names", "capitals", "opposites"}
                or any(len(set(y)) != 4 for y in row["paired_rows"].values())
                or set(row["orders"]) != {"names/capitals/opposites", "opposites/capitals/names"}):
            raise ValueError(f"{path}: incomplete matched-suffix audit")
        for stages in row["orders"].values():
            final = stages[-1]
            if (len(stages) != 3 or len(final["arms"]) != 13
                    or set(final["paired_correct"]) != set(final["arms"])
                    or any(not 0 <= n <= 12 for n in final["paired_correct"].values())):
                raise ValueError(f"{path}: incomplete pairwise ablation")
        yield MotifRecord(f"local-query-relative-ablation:{model}", "pretrained-attention-sensitivity",
                          QUERY_RELATIVE_ABLATION_SIGNATURE,
                          ("background-relative-support", "template-projection-ablation", "matched-suffix-audit"),
                          ("finite-replay", f"model:{model}"), f"{path}#models/{model}")


def _natural_stories_records(root):
    path = NATURAL_STORIES_RECEIPT
    if not (root / path).is_file():
        return
    receipt = _read(root, path)
    if receipt.get("format") != "visuaml-natural-stories-v1" or set(receipt["models"]) != {"gpt2", "qwen"}:
        raise ValueError(f"{path}: unsupported reading-time evidence")
    for model, row in receipt["models"].items():
        if len(row["native_by_story"]) != 10 or len(row["human"]["primary"]["stories"]) != 10:
            raise ValueError(f"{path}: incomplete story folds")
        yield MotifRecord(f"local-natural-stories-reading:{model}", "pretrained-output-adaptation",
                          NATURAL_STORIES_SIGNATURE, ("teacher-forced-word-surprisal", "held-out-log-rt"),
                          ("finite-replay", f"model:{model}"), f"{path}#models/{model}")


def _functional_motif_records(root):
    path = FUNCTIONAL_GEOMETRY_RECEIPT
    if (root / path).is_file():
        data = _read(root, path)
        models = data["models"]
        if data.get("format") != "visuaml-functional-geometry-v1" or set(models) != {"gpt2", "qwen"}:
            raise ValueError(f"{path}: unsupported functional geometry evidence")
        for model, row in models.items():
            if len(row["responses"]["archived"]) != 2 or len(row["compiler"]["fixtures"]) != 216:
                raise ValueError(f"{path}: incomplete native response and scope coverage")
            yield MotifRecord(f"local-functional-geometry:{model}", "pretrained-output-adaptation",
                              FUNCTIONAL_GEOMETRY_SIGNATURE,
                              ("affine-response-interval", "rank-one-geometry-control", "scoped-execution"),
                              ("finite-replay", f"model:{model}"), f"{path}#models/{model}")
    studies = (
        (ALIGNMENT_REPLICATION_RECEIPT, "visuaml-alignment-replication-v1",
         ALIGNMENT_REPLICATION_SIGNATURE, "matched-spectrum-replication"),
        (VERIFIED_PROPOSALS_RECEIPT, "visuaml-verified-proposals-v1",
         VERIFIED_PROPOSALS_SIGNATURE, "independent-witness-verification"),
        (DEPENDENCY_REPAIR_RECEIPT, "visuaml-certificate-dependency-repair-v1",
         DEPENDENCY_REPAIR_SIGNATURE, "bounded-dependent-recomputation"),
        (CATALOGUE_ACQUISITION_RECEIPT, "visuaml-catalogue-acquisition-v1",
         CATALOGUE_ACQUISITION_SIGNATURE, "acquisition-budget-ablation"),
    )
    for path, format_name, signature, operation in studies:
        if not (root / path).is_file():
            continue
        data = _read(root, path)
        if data.get("format") != format_name:
            raise ValueError(f"{path}: unsupported functional motif study")
        yield MotifRecord(path.removesuffix(".json"), "functional-motif-validation",
                          signature, (operation,), ("controlled-study",), path)


def _semantic_refinement_records(root):
    studies = (
        (SEMANTIC_COMPILATION_RECEIPT, "visuaml-semantic-compilation-v1", SEMANTIC_COMPILATION_SIGNATURE,
         ("scope-tree-decoding", "selective-authorization", "native-intervention-controls")),
        (CROSSED_EDIT_DIAGNOSIS_RECEIPT, "visuaml-crossed-edit-diagnosis-v1", CROSSED_EDIT_DIAGNOSIS_SIGNATURE,
         ("historical-forced-failure-replay", "gain-perturbation", "off-target-vocabulary-control")),
        (REFINEMENT_REPAIR_RECEIPT, "visuaml-refinement-repair-v1", REFINEMENT_REPAIR_SIGNATURE,
         ("semantic-postcondition", "typed-fault-injection", "selective-repair")),
    )
    for path, format_name, signature, operations in studies:
        if not (root / path).is_file():
            continue
        receipt = _read(root, path)
        models = receipt["models"]
        if receipt.get("format") != format_name or set(models) != {"gpt2", "qwen"}:
            raise ValueError(f"{path}: unsupported semantic execution evidence")
        for model, row in models.items():
            if path == SEMANTIC_COMPILATION_RECEIPT:
                if len(row["fixtures"]) != 216 or len(row["diagnosis"]["targets"]) != 54:
                    raise ValueError(f"{path}: incomplete semantic fixture")
            elif path == CROSSED_EDIT_DIAGNOSIS_RECEIPT:
                if len(row["banks"]) != 2 or not receipt.get("sha256"):
                    raise ValueError(f"{path}: incomplete frozen failure audit")
            elif len(row["cases"]) != 54 or any(
                    set(entry["arms"]) != {
                        "type-only", "contract-stop", "selective-repair", "full-restart"}
                    for entry in row["cases"]):
                raise ValueError(f"{path}: incomplete repair controls")
            yield MotifRecord(f"{path.removesuffix('.json')}:{model}", "pretrained-output-adaptation",
                              signature, operations, ("finite-replay", f"model:{model}"),
                              f"{path}#models/{model}")
    path = ROUTING_ALIGNMENT_RECEIPT
    if (root / path).is_file():
        receipt = _read(root, path)
        if receipt.get("format") != "visuaml-routing-alignment-v1" or [
                x["classes"] for x in receipt["results"]] != [2, 6, 12, 18]:
            raise ValueError(f"{path}: incomplete Gaussian alignment study")
        yield MotifRecord("local-routing-alignment:gaussian", "routing-geometry",
                          ROUTING_ALIGNMENT_SIGNATURE, ("matched-spectra", "causal-noise-alignment"),
                          ("controlled-simulation",), path)


def _continual_roadmap_records(root):
    studies = (
        (COMPUTATIONAL_ADDRESSING_RECEIPT, "visuaml-computational-addressing-v1",
         COMPUTATIONAL_ADDRESSING_SIGNATURE,
         ("oracle-addressing", "selective-abstention", "out-of-bank-spectral-prediction")),
        (TYPED_WORKFLOW_RECEIPT, "visuaml-continual-typed-workflow-v1",
         TYPED_WORKFLOW_SIGNATURE,
         ("typed-schedule-search", "native-three-step-workflow", "learned-goal-binding")),
        (CONTINUAL_SCALE_RECEIPT, "visuaml-continual-enrollment-scale-v1", CONTINUAL_SCALE_SIGNATURE,
         ("sequential-enrollment", "same-budget-action-fit", "native-first-token-retention")),
        (CONTINUAL_COMPOSITION_RECEIPT, "visuaml-local-continual-edit-composition-v1",
         CONTINUAL_COMPOSITION_SIGNATURE,
         ("serial-native-token-composition", "readout-rank-sweep", "independent-edit-control")),
        (CONTINUAL_ORDER_RECEIPT, "visuaml-continual-routing-word-order-v1", CONTINUAL_ORDER_SIGNATURE,
         ("token-multiset-collision", "development-depth-selection", "held-out-action-pairs")),
    )
    for path, format_name, signature, operations in studies:
        if not (root / path).is_file():
            continue
        receipt = _read(root, path)
        models = receipt["models"]
        if receipt.get("format") != format_name or set(models) != {"gpt2", "qwen"}:
            raise ValueError(f"{path}: unsupported continual-learning study")
        if path == CONTINUAL_SCALE_RECEIPT:
            if receipt["milestones"] != [2, 5, 10, 25, 100] or any(
                    [s["enrolled"] for s in row["stages"]] != list(range(1, 101))
                    for row in models.values()):
                raise ValueError(f"{path}: incomplete sequential audit")
        elif path == CONTINUAL_COMPOSITION_RECEIPT:
            if any(set(row["sweep"]) != {"1", "2"} or set(row["composition"]) != {
                    "clean", "first-only", "second-only", "both", "oracle-intermediate"}
                   for row in models.values()):
                raise ValueError(f"{path}: incomplete composition controls")
        elif path == COMPUTATIONAL_ADDRESSING_RECEIPT:
            if receipt.get("confirmation") != "crossed-new-action-wording" or any(
                    len(row["banks"]) != 2 or any(
                        len(bank["policies"]) != 18 or bank["oracle"]["genuine"] != 162
                        or set(bank["integrated"]) != {
                            "lexical", "learned", "hybrid", "hybrid-reuse", "registered-reuse"}
                        for bank in row["banks"]) for row in models.values()):
                raise ValueError(f"{path}: incomplete independent addressing study")
        elif path == TYPED_WORKFLOW_RECEIPT:
            if len(receipt["contracts"]) != 3 or any(
                    len(row["workflows"]) != 10 or row["controls"]["ambiguous"] != "ambiguous"
                    or row["controls"]["invalid_intermediate"]["completed"] != 0
                    for row in models.values()):
                raise ValueError(f"{path}: incomplete typed workflow audit")
        elif any(row["selected_depth"] not in {layer["depth"] for layer in row["layers"]}
                 for row in models.values()):
            raise ValueError(f"{path}: missing development-selected depth")
        for model in models:
            yield MotifRecord(f"{path.removesuffix('.json')}:{model}", "pretrained-output-adaptation",
                              signature, operations, ("finite-replay", f"model:{model}"),
                              f"{path}#models/{model}")


def _factor_continual_records(root):
    path = FACTOR_CONTINUAL_RECEIPT
    receipt = _read(root, path)
    models = receipt["models"]
    families = ("Harbor support", "Summit release")
    if receipt.get("format") != "visuaml-factorized-continual-v1" or set(models) != {"gpt2", "qwen"}:
        raise ValueError(f"{path}: unsupported action and policy evidence")
    for model, row in models.items():
        if row["intent_trained_on"] != families[0] or tuple(stage["enrolled"] for stage in row["stages"]) != families:
            raise ValueError(f"{path}: missing frozen action and policy trace")
        for stage in row["stages"]:
            if set(stage["generation"]) != {"structured", "natural"}:
                raise ValueError(f"{path}: missing confirmation prompts")
            for style in stage["generation"].values():
                if set(style) != set(families) or any(
                        len(r["prompts"]) != 9 or len(r["routes"]) != 9 or len(r["quote_routes"]) != 9
                        for r in style.values()):
                    raise ValueError(f"{path}: incomplete routing outcomes")
        yield MotifRecord(f"local-factorized-continual:{model}", "pretrained-output-adaptation",
                          FACTOR_CONTINUAL_SIGNATURE,
                          ("frozen-intent-transfer", "policy-matching", "prospective-generation-audit"),
                          ("finite-replay", f"model:{model}"), f"{path}#models/{model}")


def _output_aware_continual_records(root):
    path = OUTPUT_AWARE_CONTINUAL_RECEIPT
    receipt = _read(root, path)
    models = receipt["models"]
    families = {"Harbor support", "Summit release"}
    styles = {"structured", "natural"}
    if receipt.get("format") != "visuaml-output-aware-continual-v1" or set(models) != {"gpt2", "qwen"}:
        raise ValueError(f"{path}: unsupported output-aware enrollment evidence")
    for model, row in models.items():
        if set(row["forced"]) != families:
            raise ValueError(f"{path}: incomplete forced edit outcomes")
        for family in row["forced"].values():
            for style in styles:
                runs = family[style]
                if len(runs["prompts"]) != 12 or len(runs["target_ids"]) != 12 or any(
                        len(runs[arm]["token_ids"]) != 12 or any(len(x) != 3 for x in runs[arm]["token_ids"])
                        for arm in ("clean", "forced")):
                    raise ValueError(f"{path}: incomplete generation trace")
        tags = ("finite-replay", f"model:{model}")
        operations = ("final-state-code-edit", "forced-generation-audit")
        if row["gate_status"] == "evaluated":
            if [stage["enrolled"] for stage in row["stages"]] != ["Harbor support", "Summit release"] or any(
                    set(stage["new"]) != styles or any(set(x) != families for x in stage["new"].values())
                    for stage in row["stages"]):
                raise ValueError(f"{path}: incomplete sequential routing audit")
            operations += ("held-out-selective-enrollment",)
        yield MotifRecord(f"local-output-aware-continual:{model}", "pretrained-output-adaptation",
                          OUTPUT_AWARE_CONTINUAL_SIGNATURE, operations, tags, f"{path}#models/{model}")


def _motif_continual_records(root):
    path = MOTIF_CONTINUAL_RECEIPT
    receipt = _read(root, path)
    models = receipt["models"]
    steps = receipt["generated_tokens"]
    tasks = ("addition", "successor")
    if (receipt.get("format") != "visuaml-local-motif-continual-v1"
            or steps != 3 or set(models) != {"gpt2", "qwen"}):
        raise ValueError(f"{path}: unsupported continual-learning evidence")
    for model, row in models.items():
        if (len(row["motifs"]) != 3 or tuple(stage["enrolled"] for stage in row["stages"]) != tasks
                or set(row["generation"]) != set(tasks)):
            raise ValueError(f"{path}: incomplete enrollment trace")
        if any(set(stage["policies"]) != {"topic-only", "motif"} for stage in row["stages"]):
            raise ValueError(f"{path}: missing routing control")
        for task in tasks:
            variants = row["generation"][task]
            if set(variants) != {"clean", "motif", "oracle"} or any(
                    len(v["completions"]) != 12 or len(v["token_ids"]) != 12
                    or any(len(tokens) != steps for tokens in v["token_ids"]) for v in variants.values()):
                raise ValueError(f"{path}: incomplete native generation trace")
        yield MotifRecord(f"local-motif-continual:{model}", "pretrained-attention-sensitivity",
                          MOTIF_CONTINUAL_SIGNATURE,
                          ("append-task-edit", "held-out-operation-routing", "native-greedy-generation"),
                          ("finite-replay", f"model:{model}"), f"{path}#models/{model}")


def _query_instruction_probe_records(root):
    path = QUERY_INSTRUCTION_PROBE_RECEIPT
    receipt = _read(root, path)
    models = receipt["models"]
    if (receipt.get("format") != "visuaml-local-query-instruction-probe-v1"
            or set(models) != {"gpt2", "qwen"}):
        raise ValueError(f"{path}: unsupported instruction routing evidence")
    labels = {"names", "capitals", "opposites"}
    for model, row in models.items():
        if set(row["tasks"]) != labels or set(row["held_out_pairs"]) != labels:
            raise ValueError(f"{path}: incomplete task-family holdouts")
        for name, item in row["tasks"].items():
            if (item["pairs"] != 12 or len(row["held_out_pairs"][name]) != item["pairs"]
                    or not {"task_only", "latent_operation", "lexical_operation", "live_quoted"} <= item.keys()):
                raise ValueError(f"{path}: incomplete instruction-pair evidence")
        yield MotifRecord(f"local-query-instruction-probe:{model}", "pretrained-attention-sensitivity",
                          QUERY_INSTRUCTION_PROBE_SIGNATURE,
                          ("paired-instruction-probe", "held-out-task-family", "quoted-query-veto"),
                          ("finite-replay", f"model:{model}"), f"{path}#models/{model}")


def _query_instruction_depth_records(root):
    path = QUERY_INSTRUCTION_DEPTH_RECEIPT
    receipt = _read(root, path)
    models = receipt["models"]
    if (receipt.get("format") != "visuaml-local-query-instruction-depth-v1"
            or set(models) != {"gpt2", "qwen"}):
        raise ValueError(f"{path}: unsupported instruction-depth evidence")
    for model, row in models.items():
        expected = {"0", "3", "6", "9", "11"} if model == "gpt2" else {"0", "6", "12", "18", "23"}
        if set(row["layers"]) != expected or row["delimiter_token_id"] < 0:
            raise ValueError(f"{path}: incomplete sampled layers or delimiter")
        for layers in row["layers"].values():
            if (set(layers) != {"instruction-end", "fragment-end"}
                    or any(set(p) != {"names", "capitals", "opposites"} for p in layers.values())
                    or any(not 0 <= t["correct_pairs"] <= t["ordered_pairs"] <= 12
                           for p in layers.values() for t in p.values())):
                raise ValueError(f"{path}: incomplete instruction readout metrics")
        yield MotifRecord(f"local-query-instruction-depth:{model}", "pretrained-attention-sensitivity",
                          QUERY_INSTRUCTION_DEPTH_SIGNATURE,
                          ("position-specific-probe", "depth-resolved-readout", "threshold-free-pair-order"),
                          ("finite-replay", f"model:{model}"), f"{path}#models/{model}")


def _query_instruction_position_records(root):
    path = QUERY_INSTRUCTION_POSITION_RECEIPT
    receipt = _read(root, path)
    if (receipt.get("format") != "visuaml-local-query-instruction-position-v1"
            or set(receipt["models"]) != {"gpt2", "qwen"} or receipt["position"] != 48):
        raise ValueError(f"{path}: unsupported position-alignment evidence")
    for model, row in receipt["models"].items():
        if (set(row["aligned"]) != set(row["native"]) or len(row["aligned"]) != 5
                or set(row["aligned"]["0"]) != {"instruction-end", "fragment-end"}
                or any(scores["ordered_pairs"] != 0
                       for p in row["aligned"]["0"].values() for scores in p.values())):
            raise ValueError(f"{path}: incomplete position control or untied layer-zero readout")
        yield MotifRecord(f"local-query-instruction-position:{model}", "pretrained-attention-sensitivity",
                          QUERY_INSTRUCTION_POSITION_SIGNATURE,
                          ("aligned-position-ids", "embedding-layer-confound", "rotary-shift-comparison"),
                          ("finite-replay", f"model:{model}"), f"{path}#models/{model}")


def _query_instruction_interchange_records(root):
    path = QUERY_INSTRUCTION_INTERCHANGE_RECEIPT
    receipt = _read(root, path)
    if (receipt.get("format") != "visuaml-local-query-instruction-interchange-v1"
            or set(receipt["models"]) != {"gpt2", "qwen"}):
        raise ValueError(f"{path}: unsupported instruction interchange evidence")
    for model, row in receipt["models"].items():
        if set(row["sites"]) != {"instruction-end", "fragment-end"}:
            raise ValueError(f"{path}: missing intervention sites")
        for site, tasks in row["sites"].items():
            if set(tasks) != {"names", "capitals", "opposites"}:
                raise ValueError(f"{path}: missing held-out task family")
            expected = {"0", "3", "9"} if model == "gpt2" else {"0", "6", "18"}
            for blocks in tasks.values():
                if (set(blocks) != expected or blocks["0"]["swap"]["movement_rms"] != 0
                        or any(set(arms) != ({"swap", "random"} if depth != "0"
                                            and site == "instruction-end" else {"swap"})
                               for depth, arms in blocks.items())):
                    raise ValueError(f"{path}: incomplete swap or sham controls")
        yield MotifRecord(f"local-query-instruction-interchange:{model}", "pretrained-attention-sensitivity",
                          QUERY_INSTRUCTION_INTERCHANGE_SIGNATURE,
                          ("activation-interchange", "equal-norm-random-control", "instruction-readout-causality"),
                          ("finite-replay", f"model:{model}"), f"{path}#models/{model}")


def _query_instruction_output_records(root):
    path = QUERY_INSTRUCTION_OUTPUT_RECEIPT
    receipt = _read(root, path)
    if (receipt.get("format") != "visuaml-local-query-instruction-output-v1"
            or set(receipt["models"]) != {"gpt2", "qwen"}):
        raise ValueError(f"{path}: unsupported native instruction output evidence")
    for model, row in receipt["models"].items():
        if set(row["tasks"]) != {"names", "capitals", "opposites"}:
            raise ValueError(f"{path}: missing held-out native output task")
        for task in row["tasks"].values():
            if (task["pairs"] != 12 or not task["embedding_swap_exact"]
                    or set(task["treatments"]) != {"early-swap", "late-swap", "late-random"}):
                raise ValueError(f"{path}: missing native output treatment or sham")
            if any(len(tokens) != 2 * task["pairs"]
                   for audit in task["treatments"].values() for tokens in audit["greedy_tokens"].values()):
                raise ValueError(f"{path}: missing native greedy tokens")
        yield MotifRecord(f"local-query-instruction-output:{model}", "pretrained-attention-sensitivity",
                          QUERY_INSTRUCTION_OUTPUT_SIGNATURE,
                          ("native-output-interchange", "full-vocabulary-donor-kl", "greedy-next-token-change"),
                          ("finite-replay", f"model:{model}"), f"{path}#models/{model}")


def _query_instruction_subspace_records(root):
    path = QUERY_INSTRUCTION_SUBSPACE_RECEIPT
    receipt = _read(root, path)
    if (receipt.get("format") != "visuaml-local-query-instruction-subspace-v1"
            or set(receipt["models"]) != {"gpt2", "qwen"}):
        raise ValueError(f"{path}: unsupported instruction subspace evidence")
    for model, row in receipt["models"].items():
        if set(row["tasks"]) != {"names", "capitals", "opposites"}:
            raise ValueError(f"{path}: incomplete held-out families")
        for task in row["tasks"].values():
            if (task["pairs"] != 12 or set(task["arms"]) != {
                    "full", "rank-one", "rank-four", "remainder", "rank-four-random"}
                    or not 0 <= task["rank_one_energy_fraction"] <= task["rank_four_energy_fraction"] <= 1):
                raise ValueError(f"{path}: incomplete projection or control evidence")
        yield MotifRecord(f"local-query-instruction-subspace:{model}", "pretrained-attention-sensitivity",
                          QUERY_INSTRUCTION_SUBSPACE_SIGNATURE,
                          ("held-out-donor-subspace", "orthogonal-remainder-control", "finite-output-interaction"),
                          ("finite-replay", f"model:{model}"), f"{path}#models/{model}")


def _query_output_subspace_records(root):
    path = QUERY_OUTPUT_SUBSPACE_RECEIPT
    receipt = _read(root, path)
    if (receipt.get("format") != "visuaml-local-query-output-aware-subspace-v1"
            or set(receipt["models"]) != {"gpt2", "qwen"}):
        raise ValueError(f"{path}: unsupported output-aware subspace evidence")
    for model, row in receipt["models"].items():
        if set(row["tasks"]) != {"names", "capitals", "opposites"}:
            raise ValueError(f"{path}: incomplete held-out families")
        for task in row["tasks"].values():
            if (set(task["arms"]) != {"activation", "output", "output-matched"}
                    or set(task["held_out_first_order"]) != {"activation", "output"}
                    or task["training_optimal_predicted_decrease"] + 1e-10
                       < task["training_activation_predicted_decrease"]):
                raise ValueError(f"{path}: incomplete comparison or invalid training objective")
        yield MotifRecord(f"local-query-output-subspace:{model}", "pretrained-attention-sensitivity",
                          QUERY_OUTPUT_SUBSPACE_SIGNATURE,
                          ("output-gradient-projector", "matched-norm-control", "held-out-native-output-transfer"),
                          ("finite-replay", f"model:{model}"), f"{path}#models/{model}")


def load_catalog(evidence_root=None):
    """Harvest checked records with a pointer to the underlying evidence.

    Built-in receipts are required. A supplied architecture receipt is optional.
    """
    root = EVIDENCE if evidence_root is None else Path(evidence_root)
    found = []

    switched = "switched-programs/results.json"
    for row in _read(root, switched)["library"]:
        if row["certificate"]["accepted"]:
            label = row["source"]
            found.append(_switch_record(f"switch:{label}", row["template"], f"{switched}#library:{label}",
                                        "authored-program"))

    networks = "network-motif-harvest.json"
    for row in _read(root, networks)["networks"]:
        if _accepted(row["arms"]["symbolic_shared"]["events"]):
            label = row["network"]
            found.append(_switch_record(f"network:{label}", row["template"], f"{networks}#networks:{label}",
                                        "authored-network", f"realization:{row['realization']}"))

    trained = "trained-motif-transfer/results.json"
    trained_rows = _read(root, trained)
    checked = [row for row in trained_rows["training"]
               if row.get("rounding_bound", 1) < .5 and row.get("matches_target") is True
               and _accepted(row["discovery"]["events"])]
    counts = {motif: sum(row["motif"] == motif for row in checked)
              for motif in sorted({row["motif"] for row in checked})}
    templates = {}
    for (motif, count), catalog_row in zip(counts.items(), trained_rows["catalog"], strict=True):
        if count != catalog_row["sources"]:
            raise ValueError(f"{trained}: source count for motif {motif} does not match the catalog")
        templates[motif] = catalog_row["template"]
    for row in checked:
        motif, seed = row["motif"], row["seed"]
        found.append(_switch_record(f"trained:{motif}:{seed}", templates[motif],
                                    f"{trained}#training:{motif}:{seed}", "trained-network"))

    for name in ("adaptive-abstractions", "compositional-probe-memory"):
        path = f"{name}/results.json"
        for case in _read(root, path)["cases"]:
            seen = set()
            for arm, row in case["arms"].items():
                trace = row["trace"]
                if not _accepted(trace):
                    continue
                step = trace[-1]
                family = step["kind"]
                rule = (family, tuple(step["parameters"]))
                if rule in seen:
                    continue
                seen.add(rule)
                width = step["certificate"]["basis_vectors"]
                subtype = f"state:vector[{width}]"
                suffix = sha256(json.dumps(rule, separators=(",", ":")).encode("ascii")).hexdigest()[:16]
                dimension = "order" if family == "recurrence" else "parameters"
                found.append(MotifRecord(f"{name}:{case['system']}:{family}:{suffix}", "exact-dynamics",
                                         (subtype, "time:integer", "->", subtype),
                                         ("modular-linear-map", family),
                                         ("exact", f"{dimension}:{len(step['parameters'])}"),
                                         f"{path}#cases:{case['system']}:arms:{arm}"))

    recurrence = "discovered-dynamics/results.json"
    receipt = _read(root, recurrence)
    for system, row in receipt["transfer"].items():
        if row["certificate"]["accepted"]:
            subtype = f"state:vector[{row['states']}]"
            found.append(MotifRecord(f"recurrence:{system}", "exact-dynamics",
                                     (subtype, "time:integer", "->", subtype),
                                     ("modular-linear-map", "recurrence", "fast-power"),
                                     ("exact", f"order:{len(receipt['rule'])}", f"modulus:{receipt['modulus']}"),
                                     f"{recurrence}#transfer:{system}"))

    attention = "synthesized-attention/replay.json"
    replay = _read(root, attention)
    if replay["frozen_sha256"] and replay["cases"] and replay["i32_boundary_cases"]:
        found.append(MotifRecord("recurrent-hard-attention:i32-executor", "attention-executor",
                                 ("program:i32", "memory:i32", "->", "trace:i32"),
                                 ("attention", "hardmax", "affine-update", "relu", "recurrent-state"),
                                 ("checked-replay", "finite-state"), attention))

    numeric = "observable-intervention-transfer.json"
    if (root / numeric).is_file():
        found.extend(_numeric_transfer(root, numeric))
    if (root / PERIODIC_RECEIPT).is_file():
        found.extend(_exact_transfer(root))

    if (root / TRAINED_OBSERVABLE_RECEIPT).is_file():
        found.extend(_trained_observable_forms(root))

    if (root / PLANAR_RECEIPT).is_file():
        found.extend(_planar_rejections(root))

    if (root / SPECTRAL_RECEIPT).is_file():
        found.extend(_jacobian_fingerprints(root))

    if (root / LEARNING_RECEIPT).is_file():
        found.extend(_learning_transport_records(root))

    if (root / OPTIMIZER_RECEIPT).is_file():
        found.extend(_optimizer_transport_records(root))

    if (root / RING_LEARNING_RECEIPT).is_file():
        found.extend(_ring_learning_records(root))

    if (root / DEMONSTRATION_ROUTING_RECEIPT).is_file():
        found.extend(_demonstration_routing_records(root))

    if (root / RING_SCOPE_RECEIPT).is_file():
        found.extend(_ring_scope_records(root))

    if (root / INTERACTION_RECEIPT).is_file():
        found.extend(_interaction_records(root))

    if (root / TENSOR_FACTOR_RECEIPT).is_file():
        found.extend(_tensor_factor_records(root))

    if (root / FACTOR_LEARNING_RECEIPT).is_file():
        found.extend(_factor_learning_records(root))

    if (root / RECURRENT_POLAR_RECEIPT).is_file():
        found.extend(_recurrent_polar_records(root))

    if (root / RECURRENT_ROLLBACK_RECEIPT).is_file():
        found.extend(_recurrent_rollback_records(root, guarded=False))

    if (root / GUARDED_ROLLBACK_RECEIPT).is_file():
        found.extend(_recurrent_rollback_records(root, guarded=True))

    for model, path in NATIVE_ROLLBACK_RECEIPTS.items():
        if (root / path).is_file():
            found.append(_native_rollback_record(root, model, path))

    if (root / PIECEWISE_TRANSITION_RECEIPT).is_file():
        found.extend(_piecewise_transition_records(root))

    if (root / RECURRENT_LINE_RECEIPT).is_file():
        found.extend(_recurrent_line_records(root))

    if (root / RECURRENT_LINE_READOUT_RECEIPT).is_file():
        found.extend(_recurrent_line_readout_records(root))

    if (root / CLOSED_RECURRENT_BLOCK_RECEIPT).is_file():
        found.extend(_closed_recurrent_block_records(root))

    if (root / CLOSED_RECURRENT_BASELINE_RECEIPT).is_file():
        found.extend(_closed_recurrent_baseline_records(root))

    if (root / RECURRENT_ATTRACTOR_RECEIPT).is_file():
        found.extend(_recurrent_attractor_records(root))

    if (root / RECURRENT_ATTRACTOR_SENSITIVITY_RECEIPT).is_file():
        found.extend(_recurrent_attractor_sensitivity_records(root))

    if (root / ATTRACTOR_DISPATCH_RECEIPT).is_file():
        found.extend(_attractor_dispatch_records(root))

    for path in QWEN_DELTA_READ_PROGRAM_RECEIPTS:
        if (root / path).is_file():
            found.extend(_qwen_delta_read_program_records(root, path))

    for path in QWEN_DELTA_DOWNSTREAM_RECEIPTS:
        if (root / path).is_file():
            found.extend(_qwen_delta_downstream_records(root, path))

    for path in QWEN_GUARD_REFINEMENT_RECEIPTS:
        if (root / path).is_file():
            found.extend(_qwen_guard_refinement_records(root, path))

    for path in QWEN_GUARD_BANK_RECEIPTS:
        if (root / path).is_file():
            found.extend(_qwen_guard_bank_records(root, path))

    for path in QWEN_ONE_PASS_RECEIPTS:
        if (root / path).is_file():
            found.extend(_qwen_one_pass_records(root, path))

    for path in QWEN_GUARD_CASCADE_RECEIPTS:
        if (root / path).is_file():
            found.extend(_qwen_guard_cascade_records(root, path))

    for path in QWEN_CACHE_FORK_RECEIPTS:
        if (root / path).is_file():
            found.extend(_qwen_cache_fork_records(root, path))

    for path in QWEN_BATCHED_CACHE_FORK_RECEIPTS:
        if (root / path).is_file():
            found.extend(_qwen_batched_cache_fork_records(root, path))

    for path in QWEN_SEGMENTED_ATTENTION_RECEIPTS:
        if (root / path).is_file():
            found.extend(_qwen_segmented_attention_records(root, path))

    for path in QWEN_SHARED_TRUNK_RECEIPTS:
        if (root / path).is_file():
            found.extend(_qwen_shared_trunk_records(root, path))

    for path in QWEN_GROUPED_TRUNK_RECEIPTS:
        if (root / path).is_file():
            found.extend(_qwen_grouped_trunk_records(root, path))

    if (root / RECURRENT_GATE_LEARNING_RECEIPT).is_file():
        found.extend(_recurrent_gate_learning_records(root))

    if (root / RECURRENT_FEATURE_SOLVE_RECEIPT).is_file():
        found.extend(_recurrent_feature_solve_records(root))

    if (root / RECURRENT_BOUNDARY_TRANSFER_RECEIPT).is_file():
        found.extend(_boundary_transfer_records(root, RECURRENT_BOUNDARY_TRANSFER_RECEIPT, "fixed-bank"))

    if (root / ADAPTIVE_BOUNDARY_TRANSFER_RECEIPT).is_file():
        found.extend(_boundary_transfer_records(root, ADAPTIVE_BOUNDARY_TRANSFER_RECEIPT, "spectral-router"))

    if (root / BOUNDARY_TRANSFER_TRIAGE_RECEIPT).is_file():
        found.extend(_boundary_transfer_records(root, BOUNDARY_TRANSFER_TRIAGE_RECEIPT, "triage"))

    if (root / BOUNDARY_ANCHOR_RECEIPT).is_file():
        found.extend(_boundary_anchor_records(root, BOUNDARY_ANCHOR_RECEIPT, active=False))

    if (root / ACTIVE_BOUNDARY_ANCHOR_RECEIPT).is_file():
        found.extend(_boundary_anchor_records(root, ACTIVE_BOUNDARY_ANCHOR_RECEIPT, active=True))

    if (root / NONLINEAR_BOUNDARY_ANCHOR_RECEIPT).is_file():
        found.extend(_curved_anchor_records(root, NONLINEAR_BOUNDARY_ANCHOR_RECEIPT, active=False))

    if (root / ACTIVE_CURVATURE_ANCHOR_RECEIPT).is_file():
        found.extend(_curved_anchor_records(root, ACTIVE_CURVATURE_ANCHOR_RECEIPT, active=True))

    if (root / CALIBRATED_GATE_RECEIPT).is_file():
        found.extend(_calibrated_gate_records(root, CALIBRATED_GATE_RECEIPT, repair=False))

    if (root / GATE_REVISION_REPAIR_RECEIPT).is_file():
        found.extend(_calibrated_gate_records(root, GATE_REVISION_REPAIR_RECEIPT, repair=True))

    if (root / LATENT_GEOMETRY_RECEIPT).is_file():
        found.extend(_latent_geometry_records(root))

    if (root / BINDING_INTERACTION_RECEIPT).is_file():
        found.extend(_binding_interaction_records(root))

    if (root / BINDING_GRADIENT_RECEIPT).is_file():
        found.extend(_binding_gradient_records(root))

    if (root / BINDING_ADJOINT_RECEIPT).is_file():
        found.extend(_binding_adjoint_records(root))
    if (root / BINDING_FORWARD_RECEIPT).is_file():
        found.extend(_binding_forward_records(root))

    if (root / CONTEXT_EDIT_RECEIPT).is_file():
        found.extend(_context_edit_records(root))

    if (root / QWEN_HEAD_RELAY_RECEIPT).is_file():
        found.extend(_qwen_head_relay_records(root))
    if (root / QWEN_ONE_TOKEN_ATTENTION_RECEIPT).is_file():
        found.extend(_qwen_one_token_attention_records(root))
    if (root / QWEN_ATTENTION_COMPOSITION_RECEIPT).is_file():
        found.extend(_qwen_attention_composition_records(root))
    if (root / GPT2_ATTENTION_COMPOSITION_RECEIPT).is_file():
        found.extend(_gpt2_attention_composition_records(root))
    if (root / GPT2_QUERY_MOMENTS_RECEIPT).is_file():
        found.extend(_gpt2_query_moment_records(root))
    if (root / GPT2_QUERY_LEARNING_RECEIPT).is_file():
        found.extend(_gpt2_query_learning_records(root))
    if (root / GPT2_QUERY_PROTECTION_RECEIPT).is_file():
        found.extend(_gpt2_query_protection_records(root))
    if (root / GPT2_QUERY_SEQUENCE_RECEIPT).is_file():
        found.extend(_query_sequence_records(root, GPT2_QUERY_SEQUENCE_RECEIPT, "gpt2", 11))
    if (root / QWEN_QUERY_SEQUENCE_RECEIPT).is_file():
        found.extend(_query_sequence_records(root, QWEN_QUERY_SEQUENCE_RECEIPT, "qwen", 23))
    if (root / QUERY_ROUTING_RECEIPT).is_file():
        found.extend(_query_routing_records(root))
    if (root / INCREMENTAL_QUERY_ROUTING_RECEIPT).is_file():
        found.extend(_incremental_query_routing_records(root))
    if (root / QUERY_ROUTING_SUPPORT_RECEIPT).is_file():
        found.extend(_query_routing_support_records(root))
    if (root / QUERY_PARAPHRASE_SUPPORT_RECEIPT).is_file():
        found.extend(_query_paraphrase_support_records(root))
    if (root / QUERY_RELATIVE_ABLATION_RECEIPT).is_file():
        found.extend(_query_relative_ablation_records(root))
    found.extend(_natural_stories_records(root))
    found.extend(_functional_motif_records(root))
    found.extend(_semantic_refinement_records(root))
    found.extend(_continual_roadmap_records(root))
    if (root / FACTOR_CONTINUAL_RECEIPT).is_file():
        found.extend(_factor_continual_records(root))
    if (root / OUTPUT_AWARE_CONTINUAL_RECEIPT).is_file():
        found.extend(_output_aware_continual_records(root))
    if (root / MOTIF_CONTINUAL_RECEIPT).is_file():
        found.extend(_motif_continual_records(root))
    if (root / QUERY_INSTRUCTION_PROBE_RECEIPT).is_file():
        found.extend(_query_instruction_probe_records(root))
    if (root / QUERY_INSTRUCTION_DEPTH_RECEIPT).is_file():
        found.extend(_query_instruction_depth_records(root))
    if (root / QUERY_INSTRUCTION_POSITION_RECEIPT).is_file():
        found.extend(_query_instruction_position_records(root))
    if (root / QUERY_INSTRUCTION_INTERCHANGE_RECEIPT).is_file():
        found.extend(_query_instruction_interchange_records(root))
    if (root / QUERY_INSTRUCTION_OUTPUT_RECEIPT).is_file():
        found.extend(_query_instruction_output_records(root))
    if (root / QUERY_INSTRUCTION_SUBSPACE_RECEIPT).is_file():
        found.extend(_query_instruction_subspace_records(root))
    if (root / QUERY_OUTPUT_SUBSPACE_RECEIPT).is_file():
        found.extend(_query_output_subspace_records(root))
    if (root / GPT2_QUERY_CORRECTION_RECEIPT).is_file():
        found.extend(_gpt2_query_correction_records(root))
    if (root / GPT2_QUERY_COVERAGE_RECEIPT).is_file():
        found.extend(_gpt2_query_coverage_records(root))
    if (root / GPT2_QUERY_ALIGNMENT_RECEIPT).is_file():
        found.extend(_gpt2_query_alignment_records(root))

    if (root / QWEN_TOKEN_RELAYS_RECEIPT).is_file():
        found.extend(_qwen_token_relays_records(root))

    if (root / QWEN_GATE_QUADRATURE_RECEIPT).is_file():
        found.extend(_qwen_gate_quadrature_records(root))

    if (root / QWEN_THREE_GATE_RECEIPT).is_file():
        found.extend(_qwen_three_gate_records(root))

    if (root / QWEN_EDIT_COMPOSITION_RECEIPT).is_file():
        found.extend(_qwen_edit_composition_records(root))

    if (root / GATED_MODEL_TRANSFER_RECEIPT).is_file():
        found.extend(_gated_model_transfer_records(root))

    if (root / QWEN_MLP_MIDPOINT_RECEIPT).is_file():
        found.extend(_qwen_mlp_midpoint_records(root))

    if (root / QWEN_CURVATURE_RECEIPT).is_file():
        found.extend(_qwen_curvature_records(root))

    if (root / QWEN_GATE_TRANSPORT_RECEIPT).is_file():
        found.extend(_qwen_gate_transport_records(root))

    if (root / GATE_LEARNING_RECEIPT).is_file():
        found.extend(_gate_learning_records(root))

    if (root / COUPLED_GRAMMAR_RECEIPT).is_file():
        found.extend(_coupled_grammar_records(root))

    if (root / EXPANDED_GRAMMAR_RECEIPT).is_file():
        found.extend(_expanded_grammar_records(root))

    if (root / ADAPTIVE_PROBE_RECEIPT).is_file():
        found.extend(_adaptive_probe_records(root))

    if (root / MOTIF_PROBE_RECEIPT).is_file():
        found.extend(_motif_probe_records(root))

    architecture = root / "motif-architecture-search.json"
    if architecture.is_file():
        for row in _read(root, architecture.name)["motif_catalog"]:
            found.append(MotifRecord(row["key"], row["family"], row["signature"], row["operations"],
                                     row.get("tags", ()), row.get("source", architecture.name)))
    return tuple(found)
