# Which effects survive an intervention transfer?

[The previous experiment](TRAINED_MOTIF_TRANSFER.md) moved an edit between equal-width networks with invertible encoders. Here two independently trained networks have different hidden widths. We use an observation history to find the part of an edit that can be reproduced in the target.

## What the experiment tests

The benchmark reuses the 18 trained switching networks and their learned weights. Each circuit is placed in a wider, randomly mixed hidden state with extra coordinates. The wrapper adds a silent coordinate and, in the source, a private impulse that reaches a sensor after one step. The extra dynamics and measurement channels are controlled additions. The trained portion still supplies the switched tensor updates. This makes the hidden widths and wiring differ while giving us ground truth about the hidden effects.

An intervention port is the set of hidden directions we are allowed to edit in the target. We try each port direction on a calibration state and record the resulting output differences. Those traces give the columns of a matrix that maps a target edit to its observed effect. We fit a target edit to a source trace using a truncated singular-value decomposition, then run the actual target from a different base state. Fitting uses at most 32 observations. The replay runs for 96 steps. The same-index control is projected onto the allowed target port. The matching tolerance is 0.012 in output units.

The four families test edits on shared state, edits with an extra silent component, edits with a delayed private effect, and edits denied by the target port. For the last two cases we also open a wider port to separate missing instrumentation from a missing target behavior.

## Obstruction and finite-horizon law

If a source effect lies outside the span of the target responses, its residual is a candidate separating measurement. The runner normalizes it to unit length and tests it with another port edit at a different amplitude and base state. The dot product of that measurement with the desired source effect, less its maximum modeled leakage, bounds the Euclidean response error for edits with port norm at most four. Dividing by the sum of the witness’s absolute entries gives a bound in the same maximum-coordinate units used to decide matches. The floating-point estimate depends on the fitted affine response map. For the fixture's delayed private channel, the target also has a structural zero at that sensor for every hidden state.

The Lean proof shows that a measurement that vanishes on every allowed target response and is nonzero on the source response rules out exact transfer. It also proves a finite-prefix statement. If a zero-preserving recurrence is already established for the trace difference, a zero prefix of the recurrence's order forces all later differences to be zero. This experiment uses 96-step numerical evidence. The companion exact periodic study addresses when an all-time certificate can be established from finite computation.

## Results

| Intervention family | Cases | Full matches with 1 fitted observation | Full matches with 24 fitted observations | Obstructions found after 2 observations |
| --- | ---: | ---: | ---: | ---: |
| Shared | 54 | 0 | 54 | 0 |
| Extra silent component | 54 | 0 | 54 | 0 |
| Delayed private effect | 54 | 0 | 0 | 54 |
| Restricted target port | 54 | 0 | 0 | 54 |

All 54 shared cases matched the single observation they were fit to. In the full replay, eight fit observations worked for 10 cases and sixteen worked for 47. The silent extra component could be discarded without affecting the observable result. The delayed private effect remained impossible to reproduce even with full target access. The fit still recovered the public response on all 54 cases. Opening the blocked port restored full transfer in all 54 restricted-port cases.

These are three distinct outcomes for a motif library to retain. The response may transfer, part of it may transfer, or a specific measurement may show why it cannot. The result depends on the available edit directions and the observation window.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python visuaml-client/voxel-replay/tools/evaluate_observable_intervention_transfer.py --write
python visuaml-client/voxel-replay/tools/evaluate_observable_intervention_transfer.py --reload
lean +leanprover/lean4:v4.35.0 visuaml-client/voxel-replay/proofs/LatentTransport.lean
```

[Receipts and representative traces](../visuaml-client/voxel-replay/evidence/observable-intervention-transfer.json) · [Lean proofs](../visuaml-client/voxel-replay/proofs/LatentTransport.lean)
