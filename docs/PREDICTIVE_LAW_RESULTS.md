# Predictive law follow-on results

The following are local experiments after the Natural Stories science run. Each result is scoped to the stated intervention, fixture, and comparator. [Protocols](PREDICTIVE_LAW_PROTOCOL.md)

## G1 — Affine reachability and certificates

Exact rational gain intervals with first-token-index tie breaking matched **7,857** independently scored points and breakpoints. The archived rows split into **74 direction-incompatible and 143 below their feasible interval** at the original gain. The **78 wrong code bindings** overlap those categories. The bounded minimum-norm solver produced **24** feasible synthetic solutions with checked stationarity and **8** independently verified Farkas certificates. At a new DistilGPT2 checkpoint it found full-vocabulary-verified answers in the fixed coefficient box for **4/6** prefixes, including any zero-edit solutions. The other two had infeasible constraint subsets certified by positive separation. The target was supplied. The Lean pairwise proofs establish the weak and strict affine inequalities over integer operands. [Solver data](../visuaml-client/voxel-replay/evidence/local-predictive-reachability.json) · [Lean](../visuaml-client/voxel-replay/proofs/AffineTokenReachability.lean)

## G2 — Functional geometry

Across new addressing paraphrases, the geometry-augmented error predictor reduced held-out Brier loss from **0.2010 to 0.1902** on Qwen and **0.2540 to 0.2141** on GPT‑2. The comparator included layer, top confidence, and margin. On six prepared contexts per checkpoint, the quadratic approximation also beat the local linear expansion for a fixed target-versus-competitor comparison. Mean absolute error at the three finite doses fell from **0.140 to 0.039** on Qwen and **0.115 to 0.065** on GPT‑2. The cubic term worsened Qwen error to **0.043** and left GPT‑2 near **0.065**. Port stratification and the fixed rival limit these claims. [Real-model traces](../visuaml-client/voxel-replay/evidence/local-predictive-model.json.gz)

## G3 — Structured authorization and complete responses

On 216 new requests per model, the independent scope validator accepted **17 genuine** and **zero protected or ambiguous** requests. Agreement with the learned proposal preserved that operating point. The learned proposal alone authorized 43 genuine and 40 protected on Qwen, and 51 genuine and 86 protected on GPT‑2, despite its zero-false development cutoff. The validator covers an explicitly declared syntax.

A separate six-pair exact-response assay scored the complete first delimited line, capped at 22 tokens, and native sequence log odds for the declared answer and quote strings. Qwen produced **3/6** exact clean answers on answer instructions and **0/6** exact quotes on quote instructions. Full late interchange produced **2/6** exact answers and still **0/6** exact quotes in the nominal directions. GPT‑2 produced zero exact answers and zero exact quotes in those directions. Sequence odds and both counter-directions are saved. The clean capabilities are too weak to treat this assay as demonstrated answer-to-quote transfer. [Scope and generation traces](../visuaml-client/voxel-replay/evidence/local-predictive-model.json.gz)

## G4 — Verified search cost

On 24 held-out planted three-coloring instances across three graph distributions, conventional DSATUR, the learned ranking, and the catalogue-inspired component planner each returned **24 independently verified witnesses**. DSATUR visited **1,021** nodes. The learned ranker visited **1,018** but took longer before its fit cost. The component planner visited **1,021**. Its one-time source check erased the small observed solve-only timing difference. Straight lexicographic search did not finish five instances within its 25,000-visit limit. The fixture demonstrates no end-to-end learned or catalogue acceleration. Timings are single traced local samples and Python peaks exclude native allocations. [Exact witnesses and search counts](../visuaml-client/voxel-replay/evidence/local-predictive-systems.json) · [Profile](../visuaml-client/voxel-replay/evidence/local-predictive-systems-profile.json)

## G5 — Incremental verification

Reverse reachability predicted the affected set and weighted recomputation cost exactly in **36** declared-input perturbations on sparse and shared-dependency DAGs of 128 or 512 nodes. The recomputation fraction ranged from **0.06% to 82.11%**, depending on the affected node and topology. Each affected entry was authenticated against the trusted frozen Merkle root. The recorded proof hashes and reverse-edge reads are separate from recomputation. A test mutation of the claimed input's cached value failed authentication. Arbitrary unannounced damage still needs a full audit. [Authenticated DAG receipts](../visuaml-client/voxel-replay/evidence/local-predictive-systems.json)

## G6 and G7 — Development and cumulative knowledge

Saved and verified **60** weight archives across three seeds, four matched training arms and five checkpoints. The arms used the same parameter shapes and update budgets. They compare empty catalogue, retrieved structural scope, irrelevant scope and conventional source pretraining followed by fine-tuning. On the two independently generated confirmation distributions, final valid proposal totals were **24 / 19** for retrieved scope, **11 / 10** for empty catalogue, **2 / 0** for irrelevant scope, and **16 / 10** for conventional transfer. The proposed 10% validity plus authorization criterion was not reached in any arm. No budget-to-criterion claim follows.

Using the first two seeds to predict the third, early geometry and intervention features reduced final proposal-rate forecast error from **0.716 to 0.560 percentage points**. This small pilot reuses a typed/repair structural adapter from a frozen source subset. It does not show broader motif transfer across unrelated problem families or checkpoint architectures. [Developmental evidence](../visuaml-client/voxel-replay/evidence/local-predictive-development.json) · [Measured timing and Python allocations](../visuaml-client/voxel-replay/evidence/local-predictive-development-profile.json)

## Reproduction

Run the CPU tools with `--reload` after their initial `--write`. The developmental tool also needs `--weights PATH`. From `visuaml-client/voxel-replay` with the Natural Stories research environment, set `PYTHONPATH` to the absolute `tools` path and run `python -m natural_stories.predictive_model DATA/run`. Use `python tools/audit_predictive_laws.py --weights PATH` to independently check the QP/Farkas certificates, graph witnesses, closures and weight archives.
