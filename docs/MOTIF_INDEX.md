# Indexed motif lookup

The motif catalogue combines records from the switched program and neural network harvests, exact dynamical recurrences, and the checked recurrent hard-attention executor. When present, the architecture-search receipt adds its own records. The catalogue retains each distinct reviewed rule and its source separately so repeated evidence from different systems can be inspected.

The index looks up a record by key or finds records that match an exact ordered signature, a family, an operation, and all requested tags. It indexes those fields separately and starts from the smallest posting list. Queries return records in ingestion order with an optional limit. Exact label matching does not infer a type conversion or guarantee that an explanation applies to a new system.

```python
from motif_index import MotifIndex, SWITCH_SIGNATURE, load_catalog

catalogue = MotifIndex(load_catalog())
records = catalogue.find(
    signature=SWITCH_SIGNATURE,
    operation="affine-update",
    tags=("trained-network",),
    limit=4,
)
```

## Evidence scope and versioning

Each indexed row has an evidence path and, when available, a locator inside its receipt. The snapshot fingerprint hashes the ordered IDs, selectors, and source locators under a versioned format marker. It identifies the catalogue view. The receipt's artifact checksums and original verifier results carry the stronger evidence for a specific model or run.

A search result gives a candidate for review or reuse. Transfer depends on the conditions of its proof or experiment. An exact switched-program recurrence, a match on public outputs, and a witness that rules out a particular intervention have different meanings. The lookup separates the observer, allowed intervention port, arithmetic, evidence kind, and outcome. It preserves the horizon, tolerance, witness radius, and source and target identities. A prior built from source tasks must be frozen before querying against the held-out tasks themselves.

## Transfer queries

```python
numerical = catalogue.find_transfer(
    observer="two-public", port="public", arithmetic="f64",
    evidence="finite-numeric", outcome="match", minimum_steps=96,
)
certified = catalogue.find_transfer(
    observer="periodic-linear:1", port="paired-initial-span", arithmetic="gf17",
    evidence="exact-invariant", outcome="match", minimum_steps=1_000_000,
)
```

The numeric query returns matches of the two public channels across a replay with 96 observations. The accompanying evidence may show that a third, private channel is impossible to reproduce. A restricted-port obstruction applies to its bounded port and fitted observation window. The periodic query requires an independently checked invariant for the specified phase pair and span of paired starting states. The exact negative fixture carries a checked counterexample at step 2. A negative result cannot answer a minimum-coverage query or stand for the absence of a candidate in a broader edit space.

## Local comparison

The benchmark compares every indexed result with an independent scan, including result materialization and stable ordering. It checks duplicate-key rejection, missing selectors, limits, direct key retrieval, equal snapshot hashes for equal inputs, and the behavior of reordered snapshots. Timings are local single-process CPython medians. It reports source-catalogue retrieval separately from a generated 32,768-row fixture that measures lookup scaling, and reports index build time separately. Lookup measurements exclude parsing the source files, training or executing a motif, applying its proof, and retrieving any external data.

```powershell
python visuaml-client/voxel-replay/tools/bench_motif_index.py --write
```

[Benchmark receipt](../visuaml-client/voxel-replay/evidence/motif-index-benchmark.json) Â· [Lookup implementation](../visuaml-client/voxel-replay/tools/motif_index.py)

[Numeric transfer receipts](../visuaml-client/voxel-replay/evidence/observable-intervention-transfer.json) · [Verified periodic fixtures](../visuaml-client/voxel-replay/evidence/motif-index-periodic-evidence.json)

The measured snapshot contains 708 rows. The attention lookup returned four rows in 12.12 µs median versus 85.54 µs for the scan. The planar lookup returned three proof receipts in 5.75 µs versus 76.63 µs for the scan. On the generated fixture, the typed four-selector query took 0.079 ms versus 4.471 ms, and building that index took 64.1 ms. The limited broad query was 2.68× faster than a scan with early stopping.

Query `OBSERVABLE_SIGNATURE` with tag `key:<digest>` for a candidate in the trained periodic catalogue. Follow its evidence locator to compare the full canonical payload. The three grouped receipts specify the readout, initial directions, phase anchor, and arithmetic. Finding an already indexed digest took 4.99 µs versus 67.55 µs for a scan. This metadata timing excludes forming the signature. [Canonical observable signatures](PERIODIC_OBSERVABLE_SIGNATURE.md)

Query `RING_LEARNING_SIGNATURE` and operation `frozen-even-stream` for the protected adaptation experiment. Filtering by `weights:softmax` retrieved two task families in 4.91 µs versus 61.29 µs for the scan. These links refer to measured preservation of an explicitly selected shared stream. [Reflection-separated attention study](RING_LEARNING_COMPONENTS.md)

Query `DEMONSTRATION_ROUTING_SIGNATURE` and operation `pointwise-direction-witness` for the bounded-noise fixture and the empirical routing policies. Selecting `finite-replay` retrieves the two policy records in 5.91 µs versus 71.95 µs for the scan. The empirical circuit matches are scoped to the tested learned bank. [Demonstration routing study](RING_CONTEXT_ROUTING.md)

Query `RING_SCOPE_SIGNATURE` and operation `receptive-field-exclusion` for single-token intervention witnesses. With the tag `distances:2,4`, the sparse-routing entry took 3.94 µs to find versus 63.88 µs for the scan. The receipt links the observed dependencies and the fitted correction trials. [Dependency discovery study](RING_SCOPE_DISCOVERY.md)

Query `INTERACTION_SIGNATURE` and operation `mixed-contrast` for the 31 pair and higher-order interaction records. The `source:analytic` and `order:3` filters found the two analytic three-port witnesses in 10.18 µs versus 85.83 µs for the scan. Named ports and observed seed counts appear in the record tags. [Mixed-interaction study](INTERACTION_MOTIF_DISCOVERY.md)

Query `TENSOR_FACTOR_SIGNATURE` and operation `fit-new-core` for the twelve restored factor payloads. The `rank:2` query found six records in 6.60 µs versus 58.13 µs for the scan. Each record points to frozen port functions that passed a held-out gating test within their input interval. [Factor transfer study](TENSOR_FACTOR_TRANSFER.md)

Query `FACTOR_LEARNING_SIGNATURE` and operation `anchored-spectral-probe` for the four matched training comparisons. With `choice:factor-rotated`, the query found two families in 4.42 µs versus 64.68 µs for the scan. The evidence includes the probe's choice and the actual optimizer outcomes. [Coordinate study](FACTOR_LEARNING_BIAS.md)

Query `RECURRENT_POLAR_SIGNATURE` and operation `rotation-probe` for the symmetric and anisotropic rollout studies. The `refuted:true` filter found the anisotropic study in 2.83 µs versus 38.65 µs for the scan. The separate perturbation record covers the radius bound and phase accumulation. [Recurrent motion study](RECURRENT_POLAR_MOTIFS.md)

Query `LATENT_GEOMETRY_SIGNATURE` for the three chart-validation outcomes. The `chart:quadratic` filter found the validated single-shear family in 2.85 µs versus 39.84 µs for the scan. The records also expose the unresolved two-shear case. [Hidden geometry study](LATENT_POLAR_GEOMETRY.md)

Query `BINDING_INTERACTION_SIGNATURE` for the matched GPT-2 and Qwen activation replays. The `mixed-contrast` query found both records in 2.73 µs versus 36.70 µs for the scan. Each record specifies its model and projection rank. [Pretrained name-cue study](LOCAL_BINDING_INTERACTIONS.md)

Query `BINDING_GRADIENT_SIGNATURE` and operation `cached-suffix` for the prompt-specific comparisons. The two records took 2.81 µs to retrieve versus 40.65 µs for the scan. Their receipts link full-hook equivalence checks and norm-matched intervention scores. [Gradient replay study](LOCAL_BINDING_GRADIENTS.md)

Query `BINDING_ADJOINT_SIGNATURE` and operation `low-rank-correction` for the donor-free comparisons. The two records took 5.20 µs to retrieve versus 76.32 µs for the scan. Their evidence includes edit-budget and anchor-score controls. [Donor-free edit study](LOCAL_BINDING_ADJOINT.md)

Query `BINDING_FORWARD_SIGNATURE` and operation `protected-score-nullspace` for the forward-probe study. The two model records took 5.05 µs to retrieve versus 156.09 µs for the scan. Each receipt includes the guarded scores, a separate audit, and the live-hook check. [Forward intervention study](LOCAL_BINDING_FORWARD_PROBES.md)

Query `MOTIF_PROBE_SIGNATURE` and operation `bounded-probe-noise` for the shared-readout and fixed-observer screens. The search returned two evidence records in 3.02 µs versus 49.93 µs for the scan. [Three-input architecture search](ATTENTION_PROBE_SEARCH.md)

Query `ADAPTIVE_PROBE_SIGNATURE` and operation `bayesian-probe-selection` for the information and shortlist policies. The two records took 2.73 µs versus 37.02 µs for the scan. [Adaptive attention probes](ADAPTIVE_ATTENTION_PROBES.md)

Query `EXPANDED_GRAMMAR_SIGNATURE` and operation `shared-state-plus-weighted-branches` for 40 verified two-branch graphs. The `branch:cube` filter returned four graphs in 4.15 µs versus 49.94 µs for the scan. [Grammar expansion study](MOTIF_GRAMMAR_EXPANSION.md)

Query `COUPLED_GRAMMAR_SIGNATURE` for additive triples and multiplicative motifs. The `factor-real-affine` operation returned 20 graphs in 10.47 µs versus 49.42 µs for the scan. [Coupled motif study](COUPLED_MOTIF_GRAMMAR.md)

Query `GATE_LEARNING_SIGNATURE` for the invariant trajectory, checkpoint conversion, and independent-input learning evidence. The `affine-gate-product` query returned 3 records in 2.84 µs versus 35.64 µs for the scan. [Gate learning study](MULTIPLICATIVE_GATE_LEARNING.md)

Query `QWEN_GATE_TRANSPORT_SIGNATURE` for opposing scale edits and reciprocal controls on the local Qwen checkpoint. The `opposing-port-rescale` query returned 2 records in 3.03 µs versus 39.32 µs for the scan. [Local Qwen gate study](LOCAL_QWEN_GATE_TRANSPORT.md)

Query `QWEN_CURVATURE_SIGNATURE` for the projected midpoint contribution of each downstream stage. The `finite-midpoint-replay` query returned 2 records in 2.30 µs versus 35.53 µs for the scan. [Qwen curvature study](LOCAL_QWEN_CURVATURE_TRANSPORT.md)

Query `QWEN_MLP_MIDPOINT_SIGNATURE` for the finite decomposition of block 22’s gated MLP. The `finite-component-removal` query returned one record in 1.93 µs versus 36.00 µs for the scan. [Qwen block 22 study](LOCAL_QWEN_MLP_MIDPOINT.md)

Query `GATED_MODEL_TRANSFER_SIGNATURE` for the cross-architecture midpoint results from Qwen and Gemma. The `finite-component-removal` query returned two records in 2.31 µs versus 35.47 µs for the scan. [Gated model transfer study](LOCAL_GATED_MODEL_TRANSFER.md)

Query `QWEN_EDIT_COMPOSITION_SIGNATURE` for frozen-edit and derivative-corrected gate composition. The `gate-effect-compensation` query returned one record in 2.13 µs versus 34.95 µs for the scan. [Qwen edit composition study](LOCAL_QWEN_EDIT_COMPOSITION.md)

The planar receipts are checked when loaded. Query `PLANAR_SIGNATURE` with the tag `necessary-obstruction` to retrieve the three examples. The type signature names a product of placed binary wires, a planar shared label, and a proof of obstruction to local restriction. The namespace keeps this result distinct from an execution trace or a compatible attention architecture. [Planar tensor-price filter](PLANAR_TENSOR_PRICE.md)

The local Jacobian records are measured float64 fingerprints at the origin. Their type signature keeps them separate from geometric price obstructions and all-time transfer certificates. A query by that signature, width 96, and orthogonal directions returned six rows in 14.29 µs versus 123.58 µs for the scan. [Spectral composition experiment](SPECTRAL_COMPOSITION.md)

Query `LEARNING_SIGNATURE` and operation `softmax-attention` to retrieve the matched training replay. The record is scoped to finite measurements under full-batch gradient descent, with its parameter transform and optimizer correction in the evidence. [Learning transport study](LEARNING_MOTIF_TRANSPORT.md)

Query `OPTIMIZER_SIGNATURE` and operation `adam` to retrieve both stateful Adam records. The tags distinguish a source checkpoint after a dense change of basis from direct moment migration under a signed permutation and scaling. The query returned two rows in 4.63 µs versus 68.77 µs for the scan. [Stateful optimizer study](OPTIMIZER_BASIS_TRANSPORT.md)

Query `CONTEXT_EDIT_SIGNATURE` for the two frozen Qwen routing experiments. Both records link to live-hook validation and the measured false activations, including the trade-off from margin calibration. The lookup returned two rows in 4.21 µs versus 64.10 µs for the scan. [Context-gated editing study](LOCAL_CONTEXT_GATED_EDITS.md)
