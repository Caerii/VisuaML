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

In the 712-row snapshot, the attention lookup returned four rows in 9.94 µs median versus 71.35 µs for the scan. The planar lookup returned three proof receipts in 5.60 µs versus 69.44 µs for the scan. On the generated fixture, the typed four-selector query took 0.080 ms versus 5.415 ms, and building that index took 102.0 ms. The limited broad query was 2.51× faster than a scan with early stopping.

Query `OBSERVABLE_SIGNATURE` with tag `key:<digest>` for a candidate in the trained periodic catalogue. Follow its evidence locator to compare the full canonical payload. The three grouped receipts specify the readout, initial directions, phase anchor, and arithmetic. Finding an already indexed digest took 3.78 µs versus 62.21 µs for a scan. This metadata timing excludes forming the signature. [Canonical observable signatures](PERIODIC_OBSERVABLE_SIGNATURE.md)

Query `RING_LEARNING_SIGNATURE` and operation `frozen-even-stream` for the protected adaptation experiment. Filtering by `weights:softmax` retrieved two task families in 4.84 µs versus 65.13 µs for the scan. These links refer to measured preservation of an explicitly selected shared stream. [Reflection-separated attention study](RING_LEARNING_COMPONENTS.md)

Query `DEMONSTRATION_ROUTING_SIGNATURE` and operation `pointwise-direction-witness` for the bounded-noise fixture and the empirical routing policies. Selecting `finite-replay` retrieves the two policy records in 5.45 µs versus 66.78 µs for the scan. The empirical circuit matches are scoped to the tested learned bank. [Demonstration routing study](RING_CONTEXT_ROUTING.md)

Query `RING_SCOPE_SIGNATURE` and operation `receptive-field-exclusion` for single-token intervention witnesses. With the tag `distances:2,4`, the sparse-routing entry took 4.81 µs to find versus 72.33 µs for the scan. The receipt links the observed dependencies and the fitted correction trials. [Dependency discovery study](RING_SCOPE_DISCOVERY.md)

Query `INTERACTION_SIGNATURE` and operation `mixed-contrast` for the 31 pair and higher-order interaction records. The `source:analytic` and `order:3` filters found the two analytic three-port witnesses in 9.95 µs versus 84.82 µs for the scan. Named ports and observed seed counts appear in the record tags. [Mixed-interaction study](INTERACTION_MOTIF_DISCOVERY.md)

Query `TENSOR_FACTOR_SIGNATURE` and operation `fit-new-core` for the twelve restored factor payloads. The `rank:2` query found six records in 8.15 µs versus 70.11 µs for the scan. Each record points to frozen port functions that passed a held-out gating test within their input interval. [Factor transfer study](TENSOR_FACTOR_TRANSFER.md)

Query `FACTOR_LEARNING_SIGNATURE` and operation `anchored-spectral-probe` for the four matched training comparisons. With `choice:factor-rotated`, the query found two families in 4.74 µs versus 73.80 µs for the scan. The evidence includes the probe's choice and the actual optimizer outcomes. [Coordinate study](FACTOR_LEARNING_BIAS.md)

Query `RECURRENT_POLAR_SIGNATURE` and operation `rotation-probe` for the symmetric and anisotropic rollout studies. The `refuted:true` filter found the anisotropic study in 4.53 µs versus 65.70 µs for the scan. The separate perturbation record covers the radius bound and phase accumulation. [Recurrent motion study](RECURRENT_POLAR_MOTIFS.md)

Query `LATENT_GEOMETRY_SIGNATURE` for the three chart-validation outcomes. The `chart:quadratic` filter found the validated single-shear family in 4.47 µs versus 75.68 µs for the scan. The records also expose the unresolved two-shear case. [Hidden geometry study](LATENT_POLAR_GEOMETRY.md)

Query `BINDING_INTERACTION_SIGNATURE` for the matched GPT-2 and Qwen activation replays. The `mixed-contrast` query found both records in 4.69 µs versus 70.92 µs for the scan. Each record specifies its model and projection rank. [Pretrained name-cue study](LOCAL_BINDING_INTERACTIONS.md)

Query `BINDING_GRADIENT_SIGNATURE` and operation `cached-suffix` for the prompt-specific comparisons. The two records took 4.07 µs to retrieve versus 65.48 µs for the scan. Their receipts link full-hook equivalence checks and norm-matched intervention scores. [Gradient replay study](LOCAL_BINDING_GRADIENTS.md)

Query `BINDING_ADJOINT_SIGNATURE` and operation `low-rank-correction` for the donor-free comparisons. The two records took 4.99 µs to retrieve versus 68.11 µs for the scan. Their evidence includes edit-budget and anchor-score controls. [Donor-free edit study](LOCAL_BINDING_ADJOINT.md)

Query `BINDING_FORWARD_SIGNATURE` and operation `protected-score-nullspace` for the forward-probe study. The two model records took 4.95 µs to retrieve versus 68.50 µs for the scan. Each receipt includes the guarded scores, a separate audit, and the live-hook check. [Forward intervention study](LOCAL_BINDING_FORWARD_PROBES.md)

Query `MOTIF_PROBE_SIGNATURE` and operation `bounded-probe-noise` for the shared-readout and fixed-observer screens. The search returned two evidence records in 5.17 µs versus 67.83 µs for the scan. [Three-input architecture search](ATTENTION_PROBE_SEARCH.md)

Query `ADAPTIVE_PROBE_SIGNATURE` and operation `bayesian-probe-selection` for the information and shortlist policies. The two records took 4.55 µs versus 65.60 µs for the scan. [Adaptive attention probes](ADAPTIVE_ATTENTION_PROBES.md)

Query `EXPANDED_GRAMMAR_SIGNATURE` and operation `shared-state-plus-weighted-branches` for 40 verified two-branch graphs. The `branch:cube` filter returned four graphs in 7.05 µs versus 86.63 µs for the scan. [Grammar expansion study](MOTIF_GRAMMAR_EXPANSION.md)

Query `COUPLED_GRAMMAR_SIGNATURE` for additive triples and multiplicative motifs. The `factor-real-affine` operation returned 20 graphs in 16.93 µs versus 76.25 µs for the scan. [Coupled motif study](COUPLED_MOTIF_GRAMMAR.md)

Query `GATE_LEARNING_SIGNATURE` for the invariant trajectory, checkpoint conversion, and independent-input learning evidence. The `affine-gate-product` query returned 3 records in 4.80 µs versus 67.22 µs for the scan. [Gate learning study](MULTIPLICATIVE_GATE_LEARNING.md)

Query `QWEN_GATE_TRANSPORT_SIGNATURE` for opposing scale edits and reciprocal controls on the local Qwen checkpoint. The `opposing-port-rescale` query returned 2 records in 4.97 µs versus 67.14 µs for the scan. [Local Qwen gate study](LOCAL_QWEN_GATE_TRANSPORT.md)

Query `QWEN_CURVATURE_SIGNATURE` for the projected midpoint contribution of each downstream stage. The `finite-midpoint-replay` query returned 2 records in 4.84 µs versus 67.61 µs for the scan. [Qwen curvature study](LOCAL_QWEN_CURVATURE_TRANSPORT.md)

Query `QWEN_MLP_MIDPOINT_SIGNATURE` for the finite decomposition of block 22’s gated MLP. The `finite-component-removal` query returned one record in 4.32 µs versus 67.08 µs for the scan. [Qwen block 22 study](LOCAL_QWEN_MLP_MIDPOINT.md)

Query `GATED_MODEL_TRANSFER_SIGNATURE` for the cross-architecture midpoint results from Qwen and Gemma. The `finite-component-removal` query returned two records in 4.72 µs versus 70.50 µs for the scan. [Gated model transfer study](LOCAL_GATED_MODEL_TRANSFER.md)

Query `QWEN_EDIT_COMPOSITION_SIGNATURE` for frozen-edit and derivative-corrected gate composition. The `gate-effect-compensation` query returned one record in 3.92 µs versus 67.66 µs for the scan. [Qwen edit composition study](LOCAL_QWEN_EDIT_COMPOSITION.md)

Query `QWEN_THREE_GATE_SIGNATURE` for the local derivative prediction of the three-gate response. The `local-three-edit-prediction` query returned one record in 4.34 µs versus 65.22 µs for the scan. [Three-gate study](LOCAL_QWEN_THREE_GATE.md)

Query `QWEN_GATE_QUADRATURE_SIGNATURE` for derivative integration along the finite three-gate displacement. The `midpoint-path-integration` query returned one record in 4.37 µs versus 68.37 µs for the scan. [Centered derivative study](LOCAL_QWEN_GATE_QUADRATURE.md)

Query `QWEN_TOKEN_RELAYS_SIGNATURE` for the earlier-token, future-token, and attention-clamp comparisons. The `position-conditioned-attention-cut` query returned one record in 3.88 µs versus 68.57 µs for the scan. [Token relay study](LOCAL_QWEN_TOKEN_RELAYS.md)

Query `QWEN_HEAD_RELAY_SIGNATURE` for the routing and value interventions and the held-out three-head subsets. The `attention-weight-value-split` query returned one record in 3.68 µs versus 70.00 µs for the scan. [Attention head relay study](LOCAL_QWEN_HEAD_RELAY.md)

Query `QWEN_ONE_TOKEN_ATTENTION_SIGNATURE` and operation `single-source-odds-update` for the finite replay of one source token's effect on a fixed attention query. In the 713-row snapshot, the index retrieved this record in 3.30 µs versus 69.96 µs for the scan. [Single-token attention replay](LOCAL_QWEN_ONE_TOKEN_ATTENTION.md)

Query `ATTENTION_COMPOSITION_SIGNATURE` and operation `shared-softmax-normalization` for the joint replay of three earlier tokens. The same signature retrieves one Qwen result and two GPT-2 results. Each record points to pair and triple finite contrasts and the additive control. Use `model:gpt2` or `model:qwen` to filter the results. [Qwen study](LOCAL_QWEN_ATTENTION_COMPOSITION.md) · [GPT-2 replication](LOCAL_GPT2_ATTENTION_COMPOSITION.md)

Query `QUERY_MOMENTS_SIGNATURE` and operation `query-value-covariance` for the two GPT-2 blocks where the query changes and keys and values stay fixed. The records link the measured errors by polynomial degree and the check against dense attention. [Moving-query study](LOCAL_GPT2_QUERY_MOMENTS.md)

Query `QUERY_LEARNING_SIGNATURE` and operation `held-out-query-transfer` for the GPT-2 comparison of task-sensitive, random, and unrestricted query updates. The evidence includes the norm budgets, held-out name margins, and collateral movement on separate readout tokens. [Query learning study](LOCAL_GPT2_QUERY_LEARNING.md)

Query `QUERY_PROTECTION_SIGNATURE` and operation `full-vocabulary-preservation` for the comparison of projected query steps and KL penalties. The evidence includes per-prompt drift on calibration and held-out prompts. [Query protection study](LOCAL_GPT2_QUERY_PROTECTION.md)

Query `QUERY_SEQUENCE_SIGNATURE` and operation `held-out-task-retention` for sequential updates in GPT-2 and Qwen. The records include both task orders with unrestricted, generic, and refreshed protection. Filter with `model:gpt2` or `model:qwen`. [GPT-2 study](LOCAL_GPT2_QUERY_SEQUENCE.md) · [Qwen replication](LOCAL_QWEN_QUERY_SEQUENCE.md)

Query `QUERY_ROUTING_SIGNATURE` and operation `false-activation-audit` for the task-specific query bank in both pretrained models. The evidence includes routing errors, comparisons to oracle and global updates, and full-vocabulary drift on unrelated prompts. [Query routing study](LOCAL_QUERY_ROUTING.md)

Query `INCREMENTAL_QUERY_ROUTING_SIGNATURE` and operation `ridge-sufficient-statistics` to retrieve both sequential routing runs. The records compare the accumulated fit against batch ridge and track false activation at every installation stage. [Incremental routing study](LOCAL_QUERY_ROUTING_INCREMENTAL.md)

Query `QUERY_ROUTING_SUPPORT_SIGNATURE` and operation `open-set-veto` for the trade-off between avoiding wrong edits and retaining correct routes under a class support gate. [Support-veto study](LOCAL_QUERY_ROUTING_SUPPORT.md)

Query `QUERY_PARAPHRASE_SUPPORT_SIGNATURE` and operation `template-subspace-projection` for the larger paraphrase bank, template projection, and background-relative support checks. [Paraphrase-aware support](LOCAL_QUERY_PARAPHRASE_SUPPORT.md)

Query `QUERY_RELATIVE_ABLATION_SIGNATURE` and operation `matched-suffix-audit` for the complete projection and background comparison and the quoted prompt pairs. [Relative-support ablation](LOCAL_QUERY_RELATIVE_ABLATION.md)

Query `NATURAL_STORIES_SIGNATURE` for the corrected-corpus, whole-word context intervention and the held-out human prediction result. The official packaged compatibility score is reported separately. [Natural Stories results](NATURAL_STORIES_RESULTS.md)

Query `FUNCTIONAL_GEOMETRY_SIGNATURE` for the native response curves, matched perturbations and fresh scope tests. The companion records cover the Gaussian replication, independent proposal verification, bounded certificate repair and frozen-catalogue acquisition. [Functional motif results](FUNCTIONAL_MOTIF_PHASES_RESULTS.md)

Query `SEMANTIC_COMPILATION_SIGNATURE` and operation `scope-tree-decoding` for the nested-scope parser comparison and fresh forced-edit controls. [Semantic compilation results](SEMANTIC_COMPILATION_RESULTS.md)

Query `CROSSED_EDIT_DIAGNOSIS_SIGNATURE` and operation `historical-forced-failure-replay` for the archived native failures, gain changes, oracle code signal and output-only control. [Historical diagnosis](SEMANTIC_COMPILATION_RESULTS.md#diagnosis-of-the-archived-crossed-bank-failures)

Query `REFINEMENT_REPAIR_SIGNATURE` and operation `selective-repair` for wrong-value and wrong-type fault traces. [Repair and verification](SEMANTIC_COMPILATION_RESULTS.md#refinement-and-selective-repair)

Query `ROUTING_ALIGNMENT_SIGNATURE` and operation `causal-noise-alignment` for the fixed-spectrum Gaussian geometry control. [Alignment experiment](SEMANTIC_COMPILATION_RESULTS.md#controlled-spectral-alignment)

Query `COMPUTATIONAL_ADDRESSING_SIGNATURE` and operation `oracle-addressing` for the separate action, applicability and identity tests, the crossed confirmation and forecasts across policy banks. [Computational addressing results](COMPUTATIONAL_ADDRESSING_RESULTS.md)

Query `TYPED_WORKFLOW_SIGNATURE` and operation `typed-schedule-search` for bounded automatic chaining, learned goal binding, and the intermediate-token checks. [Typed workflow results](COMPUTATIONAL_ADDRESSING_RESULTS.md#typed-workflow-planning)

Query `CONTINUAL_SCALE_SIGNATURE` and operation `sequential-enrollment` for the 100-policy comparison of a frozen action motif, scratch, an irrelevant motif, and a lexical rule. [Scale and retention results](CONTINUAL_ENROLLMENT_RESULTS.md#sequential-enrollment-and-motif-reuse)

Query `CONTINUAL_COMPOSITION_SIGNATURE` and operation `serial-native-token-composition` for two independently enrolled modules linked by a generated token and the rank sweep. [Composition results](CONTINUAL_ENROLLMENT_RESULTS.md#serial-composition-and-rank)

Query `CONTINUAL_ORDER_SIGNATURE` and operation `token-multiset-collision` for token-matched action inversions and contextual readouts across model depth. [Word-order results](CONTINUAL_ENROLLMENT_RESULTS.md#routing-when-word-order-changes-the-task)

Query `FACTOR_CONTINUAL_SIGNATURE` and operation `prospective-generation-audit` for the separate learned action and policy checks, including transfer of the frozen action detector to the second policy. [Confirmation study](LOCAL_OUTPUT_AWARE_CONTINUAL.md)

Query `OUTPUT_AWARE_CONTINUAL_SIGNATURE` and operation `forced-generation-audit` for the stronger final-state response-code edit. Its evidence contains forced generation, learned routing, and retention results on both local checkpoints. [Output-aware enrollment study](LOCAL_OUTPUT_AWARE_CONTINUAL.md)

Query `MOTIF_CONTINUAL_SIGNATURE` and operation `native-greedy-generation` for the held-out task enrollment and retention audit in GPT-2 and Qwen. The records include the topic-only control and the oracle edit check. [Continual learning study](LOCAL_MOTIF_CONTINUAL_LEARNING.md)

Query `QUERY_INSTRUCTION_PROBE_SIGNATURE` and operation `held-out-task-family` for the paired operation probe and lexical control in GPT-2 and Qwen. [Instruction probe](LOCAL_QUERY_INSTRUCTION_PROBE.md)

Query `QUERY_INSTRUCTION_DEPTH_SIGNATURE` and operation `threshold-free-pair-order` to find the layer and position traces, including the embedding-layer control. [Instruction depth trace](LOCAL_QUERY_INSTRUCTION_DEPTH.md)

Query `QUERY_INSTRUCTION_POSITION_SIGNATURE` and operation `aligned-position-ids` for the native versus aligned readout comparison in GPT-2 and Qwen. [Absolute-position control](LOCAL_QUERY_INSTRUCTION_POSITION.md)

Query `QUERY_INSTRUCTION_INTERCHANGE_SIGNATURE` and operation `activation-interchange` for the matched activation swaps, embedding shams, and equal-norm perturbation controls. [Instruction interchange](LOCAL_QUERY_INSTRUCTION_INTERCHANGE.md)

Query `QUERY_INSTRUCTION_OUTPUT_SIGNATURE` and operation `native-output-interchange` for the full-vocabulary and greedy next-token audit of the early and late swaps. [Native-output audit](LOCAL_QUERY_INSTRUCTION_OUTPUT.md)

Query `QUERY_INSTRUCTION_SUBSPACE_SIGNATURE` and operation `held-out-donor-subspace` for one- and four-direction activation swaps and the orthogonal remainder control. [Instruction subspace experiment](LOCAL_QUERY_INSTRUCTION_SUBSPACE.md)

Query `QUERY_OUTPUT_SUBSPACE_SIGNATURE` and operation `output-gradient-projector` for the comparison of activation-only and output-aware four-direction interventions on held-out task families. [Output-aware subspace](LOCAL_QUERY_OUTPUT_SUBSPACE.md)

Query `QUERY_CORRECTION_SIGNATURE` and operation `finite-margin-repair` for the within-task correction and refresh comparison. The evidence includes the error before and after each repair and the held-out results. [Margin correction study](LOCAL_GPT2_QUERY_CORRECTION.md)

Query `QUERY_COVERAGE_SIGNATURE` and operation `held-out-gradient-coverage` for the comparison of original calibration prompts, random paraphrases, and prompts selected for gradient diversity. [Calibration coverage study](LOCAL_GPT2_QUERY_COVERAGE.md)

Query `QUERY_ALIGNMENT_SIGNATURE` and operation `update-aligned-calibration` for protection selected using a tentative query update. The records compare local movement forecasts with measured finite movement. [Update-alignment study](LOCAL_GPT2_QUERY_ALIGNMENT.md)

The planar receipts are checked when loaded. Query `PLANAR_SIGNATURE` with the tag `necessary-obstruction` to retrieve the three examples. The type signature names a product of placed binary wires, a planar shared label, and a proof of obstruction to local restriction. The namespace keeps this result distinct from an execution trace or a compatible attention architecture. [Planar tensor-price filter](PLANAR_TENSOR_PRICE.md)

The local Jacobian records are measured float64 fingerprints at the origin. Their type signature keeps them separate from geometric price obstructions and all-time transfer certificates. A query by that signature, width 96, and orthogonal directions returned six rows in 13.15 µs versus 90.47 µs for the scan. [Spectral composition experiment](SPECTRAL_COMPOSITION.md)

Query `LEARNING_SIGNATURE` and operation `softmax-attention` to retrieve the matched training replay. The record is scoped to finite measurements under full-batch gradient descent, with its parameter transform and optimizer correction in the evidence. [Learning transport study](LEARNING_MOTIF_TRANSPORT.md)

Query `OPTIMIZER_SIGNATURE` and operation `adam` to retrieve both stateful Adam records. The tags distinguish a source checkpoint after a dense change of basis from direct moment migration under a signed permutation and scaling. The query returned two rows in 4.24 µs versus 67.28 µs for the scan. [Stateful optimizer study](OPTIMIZER_BASIS_TRANSPORT.md)

Query `CONTEXT_EDIT_SIGNATURE` for the two frozen Qwen routing experiments. Both records link to live-hook validation and the measured false activations, including the trade-off from margin calibration. The lookup returned two rows in 4.75 µs versus 64.03 µs for the scan. [Context-gated editing study](LOCAL_CONTEXT_GATED_EDITS.md)
