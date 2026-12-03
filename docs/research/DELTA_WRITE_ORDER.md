# Predicting interference between two memory writes

A memory edit can change what a later edit has left to correct. We derived the difference between applying two updates in opposite orders and tested whether it could predict old answers and help choose an order before reading a new context.

## The two-write law

Let the memory be a matrix S. A query q reads qᵀS. A delta write with address a, desired value x, and strength α adds αa(x − aᵀS)ᵀ. Define rₐ = x − aᵀS and rᵦ = y − bᵀS, both evaluated before either update. For A then B minus B then A, the difference is

```text
α β (aᵀb) (a rᵦᵀ − b rₐᵀ)
```

Orthogonal addresses make the difference zero. Nonzero overlap permits interference, while the residuals determine its size and direction. A change in the matrix only reaches a query if the query can read that change. An old prediction stays ahead when its lead exceeds the difference between the largest and smallest predicted score shifts.

Norm clipping changes the write payload. With pₐ the clipped source residual for A and pᵦ the one for B, A changes B's residual by −(aᵀb)pₐ. Reapply the same clip to get the second payload. Do the symmetric calculation for A after B. The order difference is a times the change in A's payload plus b times the change in B's payload, using the corresponding signs. Orthogonality still suffices with clipping. These calculations fix the addresses, target values, and other readout parameters. The Lean file checks the scalar coordinate identities over integers, while the benchmark checks the complete floating-point calculation against executed writes.

For an attention-style slot map there is a complementary theorem. Two fixed replacements of disjoint slots commute. If a fitter recomputes each replacement from the current state, its two writes commute exactly when each proposed replacement would be the same before and after the other write. A physical footprint can be disjoint while the fitting objectives still couple the edits.

## Held-out charts

Nine already trained hybrid checkpoints saw 160 new episodes apiece. Each episode edited two of fourteen records. Both orders were evaluated on two independent query charts, at distortions 0.65 and 1.25. The affine arm used the checkpoint's recurrent write strength. The clipped arm called its trained editor at a fixed cap of 0.65. Each result below requires all fourteen answers to be correct.

The selector read the source chart for B then A once, projected the analytical order difference onto its scores, and chose the order with the stronger weakest target-or-guard margin. It saw neither held-out chart. The oracle chooses separately on each held-out chart and bounds how much any order selector can gain in this experiment.

| Training | Write rule | A then B | B then A | Source selector | Held-out oracle |
| --- | --- | ---: | ---: | ---: | ---: |
| Recall only | Affine | 0/960 | 0/960 | 0/960 | 0/960 |
| Recall only | Clipped | 0/960 | 0/960 | 0/960 | 0/960 |
| Local edit | Affine | 379/960 | 376/960 | 394/960 | 406/960 |
| Local edit | Clipped | 858/960 | 860/960 | 869/960 | 871/960 |
| Cross-context edit | Affine | 448/960 | 444/960 | 460/960 | 470/960 |
| Cross-context edit | Clipped | 875/960 | 877/960 | 883/960 | 883/960 |

For clipped cross-context writes, swapping order changed 16 of 13,440 individual predictions, including one of 11,520 protected predictions. The margin rule certified 11,511 protected predictions as unchanged. Across all six training-and-write-rule combinations, every certified prediction was unchanged. The maximum observed FP32 score-difference error across both write rules was 0.00000620. The largest orthogonal-control state discrepancy in the affine arm was approximately 0.000000149.

The selector recovers some order-sensitive failures. Learning an editor in the first place explains the much larger gap between the edit-supervised and recall-only checkpoints. The comparison uses a fixed dose and synthetic queries. It tests accuracy under order selection and leaves end-to-end planning cost, longer sequences, and language generation open. The certificate protects a prediction against reordering. Correctness of that prediction against an external label remains a separate check.

## Reproduce

From `visuaml-client/voxel-replay`, with the VisuaML backend and the hybrid environment on the Python path:

```powershell
python tools/bench_hybrid_delta_order.py evidence/local-x6-hybrid.pt delta-order.json
python -m unittest discover -s tools -p test_delta_order.py
lean proofs/DeltaWriteCommutator.lean
lean proofs/DisjointRecomputedWrites.lean
```

[Per-checkpoint receipt and indexed motif](../../visuaml-client/voxel-replay/evidence/local-hybrid-delta-order.json)
