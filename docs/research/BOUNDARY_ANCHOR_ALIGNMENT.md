# Recovering a switch direction from shared activation probes

The [boundary transfer study](RECURRENT_BOUNDARY_TRANSFER.md) supplied a
coordinate map. Here paired observations expose the source response and
receiver state for the same stimulus, while the affine map itself is
hidden. The receiver has three coordinates. The source's learned score
is embedded in 12 observed coordinates, with nine nuisance dimensions
that the stored score ignores.

Fit the scalar source score directly from receiver states. For any
fixed linear least-squares solve in the observations, fitting one score
is equivalent to fitting the whole source response and then projecting
it onto the stored score. The two fits agreed within $10^{-11}$ on every
fixture. This reduces the response carried by the fit from 12 numbers
to one per anchor. The receiver still fits its own threshold, hinge
order and coefficients using its own response labels.

The Lean check proves that weighted combinations of observations
commute with the scalar projection. It also constructs two gate scores
that agree on every anchor confined to a line and disagree off the
line. A separate bound certifies a gate side if a deterministic score
error envelope is smaller than the score's margin. Empirical validation
error in this experiment gives no such deterministic envelope.
[Lean checks](../../visuaml-client/voxel-replay/proofs/GateAnchorIdentifiability.lean)

## Transfer checks

Require a centered design singular-value ratio of at least 0.12 and
relative score RMSE of at most 0.30 across 16 held-out broad pairs.
Check motif compatibility separately using the receiver's existing 24
fit labels. The synthetic fixture generates full paired states for
the audit. A deployed scalar-score interface would need to capture the
same paired stimuli and audit coverage.

| Pairing condition | Median broad / on-support score error at 6 pairs | Coordinate fit admitted over both budgets | Joint fit admitted over both budgets |
| --- | ---: | ---: | ---: |
| Broad, related receiver | 0.067 / 0.061 | 24/24 | 24/24 |
| Thin, related receiver | 0.678 / 0.051 | 0/24 | 0/24 |
| Shuffled correspondence | 1.644 / 1.563 | 0/24 | 0/24 |
| Broad, unrelated receiver | 0.067 / 0.061 | 24/24 | 0/24 |

At six calibration pairs, the inferred direction beat scratch on
12/12 related receiver fits at a median paired rollout error ratio
of 0.108. The supplied-map control reached 0.058. At 24 pairs the
inferred median was 0.091. The corresponding median with an unrelated
receiver was 4.46 at six pairs even though the coordinate fit passed.
A correct chart transports the source feature. Whether the receiver
uses that feature is a further empirical question. The two budgets
repeat the same teacher families and seeds.

## Recovering a missing direction

Start with six anchors in a plane. From a publicly visible pool of
96 possible receiver states, buy the paired source score only for the
selected queries. The active arm greedily maximizes the smallest
eigenvalue of centered scatter after each choice, as in the E-optimal
criterion. The passive arm draws from the same randomly ordered pool
with the same number of purchases. The centered scatter update for a
new point $v$ adds $n/(n+1)(v-\bar x)(v-\bar x)^\mathsf{T}$ to the old
scatter. Lean checks the scalar identity after clearing denominators.
[Pukelsheim](https://epubs.siam.org/doi/10.1137/1.9780898719109.ch9)

| Candidate pool | Charts admitted after one more pair, active / passive | After two, active / passive | After four, active / passive |
| --- | ---: | ---: | ---: |
| Broad | 16/16 · 10/16 | 16/16 · 14/16 | 16/16 · 16/16 |
| Six broad candidates, 90 in-plane | 16/16 · 2/16 | 16/16 · 2/16 | 16/16 · 4/16 |
| All candidates in-plane | 0/16 · 0/16 | 0/16 · 0/16 | 0/16 · 0/16 |

With two extra purchases in the sparse pool, the active policy beat
scratch on 15/16 receiver fits, with median rollout error 0.078 of
scratch. The passive policy beat scratch on 2/16 and fell back on the
rest. Selecting two active queries took 0.42 ms median on this host.
Those timings exclude real activation capture. The test measures
synthetic acquisition with known paired stimuli, accessible receiver
candidate states and controlled affine charts. The confined control
shows where better search cannot compensate for missing intervention
access.

The [nonlinear follow-up](NONLINEAR_BOUNDARY_ALIGNMENT.md) tests where
the source score requires interactions in receiver coordinates. A
full-rank state design can still miss the relevant products. Selecting
anchors in the lifted feature space recovered curves missed by the
raw-coordinate design at the same pair budget.

## Reproduction

Run from `visuaml-client/voxel-replay` with the backend on `PYTHONPATH`
and the existing NumPy and Torch research environment.

```powershell
$env:PYTHONPATH=(Resolve-Path ../backend).Path
$env:OPENBLAS_NUM_THREADS='1'
python tools/evaluate_boundary_anchor_alignment.py evidence/recurrent-boundary-transfer.json evidence/boundary-anchor-alignment.json
python tools/evaluate_active_boundary_anchors.py evidence/recurrent-boundary-transfer.json evidence/active-boundary-anchors.json
lean proofs/GateAnchorIdentifiability.lean
```

[Paired calibration receipt](../../visuaml-client/voxel-replay/evidence/boundary-anchor-alignment.json) ·
[Active acquisition receipt](../../visuaml-client/voxel-replay/evidence/active-boundary-anchors.json)
