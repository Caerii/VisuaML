# Dependency-aware verification and repair of compositional neural programs

## Abstract

The total cost of maintaining a cached computation depends on how changes propagate through its dependencies and what evidence must be rebuilt. We separate semantic correctness, arithmetic recomputation, invalidation, authentication and storage. On repeated point updates, reverse dependencies precisely identify the potentially affected subgraph of a pure DAG. The measured benefit of verified repair depends on update location and fan-out. Small models trained with scope and binding supervision complement this systems experiment by testing whether a learned proposer can produce acceptable compositions before a deterministic validator checks them.

## Correctness model

Every node has ordered dependencies, an input and a deterministic evaluator. Edges follow a topological order. Starting from a named mutated input, marking reverse-reachable nodes gives the least dependency-closed set containing it. Outside that set, no changed input is an ancestor. An induction in topological order therefore preserves the old result of every unaffected node. Inside the set, recomputing in topological order yields the same state as an independent full pass over the same input updates. A node in the set may coincidentally retain its value, so reachability identifies what must be examined without a separate semantic equality proof. [Lean proof for unchanged nodes](../../visuaml-client/voxel-replay/proofs/UnaffectedDagRepair.lean)

The verified algorithm hashes each node's identity, input, dependency list, evaluation work and cached result into a Merkle tree. Before each update it verifies the affected entries and every direct cached prerequisite consumed by the new computation. It then refreshes each changed leaf and the union of its internal paths. The trusted root starts at the correct initial state and is advanced by the verifier. The experiment authenticates cached data against that root. A production use would need a persistence and trust model for storing it and a protocol for validating edits to the graph itself. Undeclared cache corruption may go unnoticed until a damaged dependency is read or a full audit is requested.

## Repeated-update study

Compare full recomputation, a conventional dirty scan over the topological order, reverse-index invalidation and reverse-index invalidation with authentication. All four run on identical graph instances and update streams within each comparison. The stress grid crosses three graph sizes, three dependency layouts, three update distributions and two independent confirmation seeds. Each confirmation workload applies 40 updates. Record initial construction time, per-update wall time, recomputation, invalidation, verification and root maintenance time, evaluated nodes, edge reads, hashes and an upper estimate of live Python storage. Verify the entire vector after every update, independently of timers. Check rejection of a deliberately corrupted cache entry after the workload.

For layout selection, compare early, uniform and late mutations on a separate training seed. Select a layout based on verified end-to-end cost and evaluate it on the confirmation seeds. These layouts change the synthetic computation, so the result estimates repair tendencies. An architecture synthesis claim would need semantics-preserving layouts or a common independently verified task and equal capabilities. Single-process Python timings do not estimate distributed I/O, crash recovery or hardware portability.

## Semantic control and competent proposals

We train matched small networks over nested scope wrappers, randomized symbol tables and explicit reference queries. All arms share embeddings, projections, heads, updates and examples. The variants differ in auxiliary supervision and how scope interacts with the binding readout. Longitudinal snapshots record geometry, addressability, exact execution and intervention sensitivity. A symbolic interpreter gives exact answers in the declared grammar. A learned parser can be useful when raw input requires inference, whereas explicit tokens in this experiment give the symbolic algorithm a direct path.

A second fixture proposes two coupled modular-arithmetic values. Compare a 64-class joint classifier, factorized predictors and matched irrelevant/relevant features. Each proposal is independently verified via two modular equations. Budget-to-criterion counts distinct training examples at fixed optimizer updates. Verification visits and elapsed times include unsuccessful candidates up to the declared cap. The direct symbolic solver is the strong baseline. The retrieved feature encodes one partial sum and is hand-specified from a frozen structural motif. It exposes information about one component of the correct answer, so its effect describes a structured inductive bias and provides no evidence of autonomous motif selection.

## Results

Across 54 workloads, the three incremental modes reproduced the full graph state after all 2,160 declared updates. Each verified workload rejected an injected corrupt cache value. Median initial-plus-update speed relative to full computation was 12.4× for the conventional scan, 21.8× for reverse invalidation and 2.31× with verification. The verified version won 38 workloads and took up to 9.68 times as long as full recomputation on the worst fixture. A policy that chooses dependency layout from training costs found the held-out fastest layout in 11 of 18 cases. This experiment favors local updates with limited boundary verification and quantifies when validation can erase the arithmetic savings.

For the learner, direct scope supervision had the strongest average held-out composition score, 95.5% exact versus 90.8% dense. The symbolic baseline solved every example. Factorization reduced the proposal problem enough to clear the preset 10% validity level at 256 distinct training examples. Both relevant and irrelevant extra features passed at the same first tested budget. The relevant feature raised validity from 2.6% to 7.8% at 64 examples and reduced it from 91.4% to 67.2% at 256. Retrieval changed the learning curve without lowering the tested sample budget. Direct symbolic solve and verification took less time than learned inference plus verification in the full held-out batch.

## Claims and tests

| Claim | Evidence and comparator | Boundary |
| --- | --- | --- |
| Point-update reverse closure reuses valid work | All values compared to repeated full recomputation, also compare to a conventional memoized dirty scan | Fixed DAG, pure evaluators, trusted changed input. |
| Verification can offset its own cost in some workloads | Initial-plus-update timing against full and unverified modes, stage costs, corruption rejection | Authentication overhead grows with impact and cached input fan-in. Single machine and fixture cost distribution. |
| Scope supervision improves some compositional errors | Three seeds, held wrapper combinations, deeper nesting, altered reference distribution, symbolic baseline | Small typed language and explicit training labels. Natural-language scope remains open. |
| Factorization makes this proposal fixture learnable | Joint versus factored models, independent exact checker, architecture-free symbolic comparator | Held-out triples reuse some constituent pairs. Generalization to new arithmetic, unknown syntax or proposal families remains open. |

The [H-phase report](H_RESULTS.md) links longitudinal and workload receipts. Run `python tools/evaluate_dynamic_repairs.py RESULT.json` and `python tools/evaluate_scope_development.py RESULT.json CHECKPOINT_DIRECTORY` from the replay directory. Earlier formally checked composition and certificate premises are documented in [G1–G7](../PREDICTIVE_LAW_RESULTS.md).
