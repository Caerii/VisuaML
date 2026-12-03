# Functional tensor factorization and prospective discovery

This protocol incorporates the two scientist reviews of the
[X-phase audit](TENSOR_SPECTRAL_NAS_PROVIDER_REPORT.md) and
[evaluation throughput](RECALL_EVALUATION_THROUGHPUT.md). The objective is to
discover a mechanism in one system, use it to make a correct frozen
prediction in another, and reduce the fully charged cost of obtaining
verified behavior. The reusable object is a typed operator with a
read/write interface, geometry, applicability conditions, verification,
evidence and counterexamples, and an estimated reuse value. Use the existing
motif index and receipts to describe that object.

The [first shortlist comparison](QWEN_RECALL_SHORTLIST_RESULTS.md) changes the
immediate priority. The fixed first group found all three solvable cases in
the audited pool. Screening prepared every group and lost one of those
cases. Halving matched fixed coverage at higher cost. The next screen
should test a response approximation that can **avoid preparing** candidates,
and compare it against the fixed robust default. Optimizing lookup speed
alone cannot recover the preparation cost.

## P0 · Response-aware factorization and hidden semantics

Separate storage geometry (state reconstruction error), propagation geometry
(effect on later states), and functional geometry (changes in target and
guard margins). Use the same write port, evaluation rank, and norm cap
when comparing global cache-difference SVD, shared positional and feature
bases, response-aware fitting, and a protected-response variant. Charge
basis fitting and measurement of native derivatives as well as readout and
fallback. Keep unmodified, corrected-text reconstruction, external retrieval,
and a versioned symbolic resolver as accuracy and cost controls.

The initial [response-weighted solver](../../visuaml-client/backend/visuaml/fast_weights/constraints.py)
handles a fixed positional basis. If its columns are orthonormal, write
the cache change as $UX$. The flattened coefficient vector $x$ has
the same Euclidean norm as the Frobenius norm of $UX$, and the resulting
matrix rank is at most the number of basis columns. Given local derivatives
$J_t$ and $J_p$ with respect to $x$, it minimizes

$$
\|J_t x-b\|_2^2 + \lambda\|J_p x\|_2^2 + \mu\|x\|_2^2,
\quad \|x\|_2\leq r.
$$

For fixed $U$, stack $J_t$ and $\sqrt{\lambda}J_p$ into $B$, and stack
$b$ and zeros into $y$. The ridge and radius optimum obeys

$$
x=B^\mathsf{T}(BB^\mathsf{T}+(\mu+\nu)I)^{-1}y,
\qquad \nu\geq0,
$$

with an active multiplier only when the unconstrained radius is exceeded.
The norm is monotone in the multiplier. This lets us compute the spectrum
once in the space of probe responses, and search a scalar multiplier while
retaining one high-dimensional reconstruction. The Gram matrix dimension
scales with the number of probes, not the edit width. A dense-reference
test checks the unconstrained result, and an independent stationarity
check covers the active-radius case. This solves the bounded coefficient
problem for a supplied orthonormal basis. It does not optimize the basis
itself. The guard term is a soft penalty. Native finite-edit verification
is still required.

The [rank-two native comparison](QWEN_RESPONSE_RANK_RESULTS.md) measures a
donor-derived four-coordinate subspace and an equal-norm reconstruction
control. The [linear guard limit](LINEAR_GUARD_RESPONSE.md) measures how
much target gain is available before that local model changes the fitted
guard. The [archive-identity and reader experiments](QWEN_ARCHIVE_IDENTITY.md)
vary whether the archive and old notebook share a code and whether the
two margins share a token pair. Separate answers improved reconstruction
on the smaller checkpoint. The fitted first-token edits still failed
joint recall. The [crossed-basis study](QWEN_CROSSED_ANSWER.md)
qualifies each transcript first and then compares direct transfer,
recipient reconstruction, and local complete-answer fitting. It also
measures geometric overlap and repairs a tokenizer-boundary assumption
for a separate full-attention model.

The [prospective selector study](QWEN_TRANSFER_SELECTION.md) charges
geometry and half-dose response probes against a fixed recipient
route with equal verified coverage. Neither diagnostic earned back
its cost. Chunking the cue cut verification time on the tested
full-attention route. The same intervention changed the pinned
hybrid recurrent path, so recovering that speed there requires a
state-preserving chunk implementation and an independent native
readback comparison.

The [warm hybrid study](QWEN_WARM_CHUNK.md) implemented that replay
and checked it on recall and fresh text. The recurrent matrix
accounts for most of the observed recall recovery. Preserving the
convolution tail improves numerical fidelity, and a small-margin
serial restart recovered the one direct acceptance that BF16 warm
replay lost. The next comparison can hold these replay semantics
fixed while exchanging or selectively restoring boundary memory
in individual layers and measuring which interactions are portable.

The [boundary-band study](QWEN_BOUNDARY_BANDS.md) exchanges three
recurrent-layer groups after the distractor, with distinct archive
answers and a norm-matched foil. It finds a cross-checkpoint
late-band identity signal. The network's exact answer also depends
on the currently strongest competing token, so the catalogue records
absolute guard-verified outcomes alongside logit contrasts.

The [warm hybrid experiments](QWEN_WARM_CHUNK.md) carry the convolution
tail and recurrent matrix through the cached multi-token cue and
check the result on both existing recall and fresh text partitions.
The state-drop ablation distinguishes the two boundary inputs.
Numerical margins still govern whether a warm read can replace a
serial read on a particular task.

The [sequential edit trial](QWEN_SEQUENTIAL_BOUNDARY.md) adds a second
operation and compares histories with exactly the same final values at
the write locations. Log both behavioral rollback and restoration of
the unaddressed cache. For faster evaluation, compare chunked distractor
replay with serial replay at the same batch geometry and check the
downstream readouts. The [local throughput benchmark](QWEN_LOCAL_THROUGHPUT.md)
separately charges input processing, decoding, and the complete queued
workload. When screening execution routes, measure verified answers per
charged second alongside the latency for a single request.

The [recurrent rollback study](RECURRENT_ROLLBACK_MOTIFS.md) formalizes
whole-state reset and probes a weaker observable criterion on trained
tanh RNNs, GRUs, and LSTMs. Hold immediate gain fixed and measure hidden
residue, future output residue, and guard disturbance independently.
An unseen interlude weakens the single-path result. Protecting an
immediate guard leaves less edit freedom, and planning over more futures
improves held-out residue modestly at measurable proposal cost. For a
learned mechanism, test whether it improves the target's access to the
low-leakage subspace on fresh models before measuring search savings.

The [native rollback fit](QWEN_ROLLBACK_DIRECTIONS.md) uses a fixed donor
basis with a same-length orthogonal control. The planned-path gains
did not establish a held-out advantage on either Qwen checkpoint.
The next geometry measurement must distinguish a response that changes
with the interlude from limited room in the port and from the precision
of the native readout. Keep the full live-answer check even when the
first-token matching constraint passes.

The [piecewise discovery test](PIECEWISE_MOTIF_DISCOVERY.md) adds a
condition for when to split a motif into regimes. Measure local model
order and boundary position separately. Require a boundary-crossing
intervention and distinguish a sharp derivative change from a smooth
transition. A coarse dictionary missed moved surfaces that targeted
refinement recovered. On an equal-query cohort, continuous refinement
from random samples matched detection and incurred higher fitting cost.
The one-plane, noiseless-intervention scope is recorded alongside the
results. A composition study should measure how the preimages of those
boundaries change with the rollout horizon and the available state probes.

The [recurrent line study](RECURRENT_LINE_REGIONS.md) computes those
preimages exactly for piecewise-affine cells on a fixed state line and
control schedule. It distinguishes internal gate subdivisions, actual
state regions, and agreement with a teacher's switching geometry.
Default learners can collapse to one region and a bias intervention can
restore switches at the wrong locations. When testing architecture or
optimizer changes, measure matched boundaries and unmatched learned
boundaries, guard future behavior with rollout error, and use a
fixed-feature solve to distinguish feature discovery from coefficient
optimization. A multi-dimensional or nonlinear recurrence requires
separate evidence and a stronger representation budget.

The [boundary transfer study](RECURRENT_BOUNDARY_TRANSFER.md) treats a
learned direction and its coordinate interface as reusable, with the
threshold, local order, and coefficients fitted in the receiver. An
equal-budget test shows benefit for related receivers and harm when a
stored direction is irrelevant. The two-way spectral router avoids
most wrong reuse decisions. The three-way rule adds receiver-only
feature discovery and improves median loss, while increasing the
severe-error count relative to the conservative rule. Test unknown
charts, multiple switching directions, and finite recurrent stability
independently before promoting an admission rule beyond this scope.

A confirmatory native trial should separate these five probe sets in its
manifest. Only the first two may enter the editor or acceptance decision.

| Set | Use |
| --- | --- |
| Optimization | Obtain target/guard derivatives and propose or refine a write. |
| Admission | Decide whether to publish the candidate under pinned native decoding. |
| Hidden semantic | Test complete answers to alternate phrasing, indirect references, composition, and multi-token targets. |
| Longitudinal | Test recall after additional processing, distractors, and later updates. |
| Independent guards | Audit collateral effects on protected answers and unrelated tasks that the editor did not see. |

Use fresh facts and independently chosen distractors, then test a materially
different architecture with compatible functional ports. Report target and
guard margins, generated answers, linear approximation errors, and all
eligibility failures. Include the unconditional and eligible denominators.
A grouped screen may rank candidates; native acceptance uses the pinned
batch geometry and precision. Empirical observed numerical error is not a
certified bound. Ambiguous margins may trigger native replay rather than
automatic rejection.

## P0 · Fully charged amortization

Collect verified trajectories across families and hold out entire families
for confirmation. Compare a learnt coefficient or subspace proposal,
warm start plus refinement, scratch optimization, fixed alternatives and
reconstruction. Compute time to first success, cost per verified success,
missed valid candidates, and cumulative break-even at matched behavior.
Charge setup, teacher generation, fitting, retrieval, feature extraction,
warmup, invalid proposals, verification and fallback. Use prior
`G2` [functional geometry](../PREDICTIVE_LAW_RESULTS.md) as a simple
margin-and-confidence comparison. A useful proposal can also abstain
when expected cost is greater than reconstruction.

## P1 · Prospective discovery and architecture

- Run **engineering selection** for verified success per charged second.
  Compare fixed, random, successive halving, cheap margin/norm controls,
  learned response geometry, and motif-conditioned or uncertainty-aware
  policies. Keep a small exhaustive native oracle separate from selection
  to measure lost discoveries directly.
- Run **scientific probe selection** for expected information per second
  about competing mechanisms. Start with known alternatives in controlled
  systems. Compare information gain, uncertainty sampling, random probes,
  and fixed factorial designs. An intervention can be a valuable test
  of a hypothesis even when it fails to restore recall.
- Test cumulative learning of the research system using the same
  evaluator with empty, frozen, growing, shuffled, and irrelevant
  motif memories, plus conventional predictors with the same observations.
  Use sequential held-out families and checkpoints, charge maintenance,
  and preserve failed predictions. Promote motifs only after prospective
  evidence of better decisions or lower cost at matched coverage.
- Separate semantic operation, reader behavior, position basis, feature
  basis, physical footprint, and joint behavior in portability claims.
  Transfer functional roles and context-conditioned coefficients rather
  than assuming raw tensor alignment across architectures.
- Feed only validated predictors back into architecture learning. Train
  matched recall-only, local-edit, and cross-context-edit models and
  test whether early response spectra predict later verified editing
  cost. Manipulate the candidate geometric property before attributing
  the effect to geometry itself.

The protocol distinguishes exact algebra, numerical solutions, native
behavioral acceptance, independent semantic generalization, and economics.
Local experiments stay on integration. Exact receipts, probes, rejections,
and counterexamples are retained.
