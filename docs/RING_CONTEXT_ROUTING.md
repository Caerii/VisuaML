# Choosing a preserved circuit from demonstrations

The [separate-stream experiment](RING_LEARNING_COMPONENTS.md) kept a shared computation intact while learning what changes when a ring reverses. A model still needs to know when to turn on the directional output. This study tests whether examples provide that information when the model receives no task label.

## What the router observes

We train eight circuit banks, crossing two attention rules with four seeds. Each has a frozen shared stream and two separately adapted directional streams. The three available routes use the shared stream alone, add the gated-difference stream, or add the signed-routing stream. A two-distance task is held out from the bank and from calibration.

For each demonstration the router sees the outputs on a ring and its reflection. After aligning the second output, the half-difference cancels the shared signal. That leaves an observation to compare with each directional stream, including zero for the shared-only route. We simulate bounded additive noise of magnitude at most 0.08 on this half-difference. The models train at lengths 7 and 11, empirical thresholds are calibrated on independent length-11 data, and the test uses worked examples at length 13 and query predictions at length 24.

Two test policies request one, two, or four examples from a pool of 12. One uses a fixed seeded random order. The other chooses an example that increases the smallest accumulated separation between the candidate responses. Its entire ordering uses just the inputs and candidate predictions. It has no access to the actual outputs when deciding which examples to request.

## What the evidence can establish

An observation outside the pointwise noise bound proves that a zero directional response cannot explain it. This excludes a shared-only answer to that demonstration. Which learned directional circuit explains it is a separate decision. For each route and probe policy the empirical fit threshold is the upper 90th-percentile RMS residual of 16 calibration episodes from the represented task. This residual includes model error. It carries no new-task coverage guarantee. The guarded router applies a directional stream only when there is a nonzero witness and exactly one directional stream fits. Otherwise the prediction uses the shared stream and the route remains unresolved.

The [Lean check](../visuaml-client/voxel-replay/proofs/DemonstrationRouting.lean) checks interval exclusion, disjoint response intervals, and the noise bound for an aligned difference in integer arithmetic. The corresponding real statements use the same inequalities. An exact dyadic fixture distinguishes three closed-catalogue routes with one informative probe, leaves all three compatible with a silent probe, and rejects a response outside all supported intervals. The learned thresholds and their empirical errors are measured separately.

## Local results

| Four worked examples | Random probes | Probes chosen by disagreement |
| --- | ---: | ---: |
| Correct guarded route on the 160 known directional episodes | 88 | 93 |
| Wrong guarded route on those episodes | 0 | 1 |
| Incorrect directional activation on 80 shared-only episodes | 0 | 0 |
| Unresolved on 240 deliberately indistinguishable episodes | 240 | 240 |
| Directional activation on 80 episodes from the unsupported task | 37 | 28 |

The learned residual thresholds alone wrongly activated directional streams on one shared-only episode with random probes and three with disagreement. The bounded-noise witness prevented all four. It also left all the silent counterfactuals unresolved. In those cases we zeroed the channel needed to reveal a directional response, and the three tasks returned identical worked examples. The 240 cases reuse the same 80 probe pools under three possible task identities.

Disagreement-based probes helped at four examples by a modest amount. They found fewer correct guarded routes than random probes at one and two examples. For the held-out two-distance task, the witness correctly detected direction on all 80 four-probe episodes, and 28 passed the empirical identity test for a represented route after disagreement-based probing. A certificate that a computation is needed can survive missing knowledge about its identity. The current learned identity fit can still confidently select a circuit from an incomplete bank.

The [dependency discovery experiment](RING_SCOPE_DISCOVERY.md) uses single-token interventions to rule out that bank's shared locality assumption and train a correction with the witnessed inputs.

## Reproduction

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python visuaml-client/voxel-replay/tools/evaluate_ring_context_routing.py --write
python visuaml-client/voxel-replay/tools/evaluate_ring_context_routing.py --reload
lean +leanprover/lean4:v4.35.0 visuaml-client/voxel-replay/proofs/DemonstrationRouting.lean
```

The [full replay](../visuaml-client/voxel-replay/evidence/ring-context-routing.json) includes candidate sets, probe IDs, guarded decisions, query losses, and calibration limits. The [motif index](MOTIF_INDEX.md) exposes the bounded-error fixture and the two empirical policy records with distinct tags.
