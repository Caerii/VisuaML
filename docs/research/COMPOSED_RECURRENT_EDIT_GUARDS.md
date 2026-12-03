# Composing recurrent memory edits

Two writes can disturb the same answer in opposite directions. A planner that charges each write for its largest possible effect misses that cancellation. We tested whether VisuaML could calculate the net effect in advance and use it both to certify old reads and to design an edit.

## What composes

Freeze the sequence of keys, queries, gates and values. At step t, a gated DeltaNet update acts on a state difference through the linear map A_t = a_t (I - b_t k_t k_tᵀ). The ordinary value write cancels when subtracting the clean and edited states. If edit i adds u_i v_iᵀ just before step t_i, its contribution at read t is A_t ⋯ A_{t_i} u_i v_iᵀ. The read shift is the sum of these terms after multiplying by the query on the left. Each edit therefore contributes one scalar times its output vector.

A clean winner stays ahead of a rival if its original lead exceeds the rival's gain relative to the winner. We tested three checks with a numerical cushion. The first bounds each edit separately and adds the bounds. The second adds signed shifts before taking their largest possible effect on any pair of scores. The third checks the actual winner against each rival. The Lean file proves the integer score-margin implication and shared-drive cancellation. The NumPy implementation works in floating point, with a separately tested replay cushion.

## Can we certify more old reads?

We replayed 15 recorded Qwen head traces from three prompts, and 90 fresh traces from nine trained hybrid checkpoints. Each trace got random writes and an opposing-write control. The opposing pair used a known final query, so that arm measures cancellation under a constructed condition.

| Traces | Read sites | Actually preserved | Separate bounds | Signed composition | Winner versus each rival |
| --- | ---: | ---: | ---: | ---: | ---: |
| Recorded Qwen heads | 910 | 774 | 287 | 370 | 631 |
| Trained hybrid models | 2,520 | 1,255 | 280 | 516 | 1,255 |

Every certified winner was preserved in an independent FP32 recurrence run using the packaged Transformers kernel. The recorded Qwen results concern the largest component of a head read, while the hybrid results concern the trained memory readout. On the Qwen control, the final winner survived in 14 of 15 traces with the first write alone and in all 15 when both writes were applied. The maximum absolute error of the predicted Qwen FP32 edit effect was about 0.000013. The maximum absolute difference between the reconstructed clean Qwen output rounded to BF16 and the recorded clean output was 0.00055.

## Can we design an edit that changes one read and keeps two?

Each arm got the same dose cap per trace and the same three candidate write sites. The target was to make the final read's original runner-up win. The planners either targeted that read alone, tried to leave every score at two earlier reads fixed, or constrained just the two protected winners. Target states and protected reads were specified from the clean trace before replay.

| Traces | Target only | Exact protected scores | Protected winner constraints |
| --- | ---: | ---: | ---: |
| Recorded Qwen heads | 9/15 | 1/15 | 10/15 |
| Trained hybrids | 50/90 | 75/90 | 76/90 |

The entries count traces where the target changed as requested and both protected reads kept their winners. In Qwen, both joint planners found a feasible solution before the cap on 12 traces. The exact-score arm hit the cap on all 12. The winner-constraint arm hit it on two. Across the hybrids, the winner-constraint arm changed the target on 89 of 90 traces and preserved both guards on 77. The exact-score arm preserved both guards on all 90, but changed the target on 75. The comparison depends on which behavior needs to be protected. The winner planner can also change readouts outside its declared guard set.

The affine calculation assumes the original sequence of recurrence operands remains available and fixed. These runs establish compositional guard behavior on replayed head and hybrid traces. End-to-end generation, future inputs that change the recurrence, and lifetime acquisition cost require separate experiments.

## Reproduce

From the voxel replay directory, use the research Python environment with VisuaML's backend and the hybrid model dependencies on the import path. The Qwen operand archive is a local input outside Git. The receipt binds that archive and the tracked hybrid checkpoint by SHA-256 and contains 20 indexed motif records.

```powershell
python tools/bench_composed_edit_guards.py $qwenOperandArchive evidence/local-x6-hybrid.pt guards.json
python -m unittest discover -s tools -p test_edit_composition.py
lean proofs/EditCompositionGuard.lean
```

[Per-trace receipt](../../visuaml-client/voxel-replay/evidence/local-composed-edit-guards.json) · [Composition library](../../visuaml-client/backend/visuaml/fast_weights/edit_composition.py) · [Lean proof](../../visuaml-client/voxel-replay/proofs/EditCompositionGuard.lean)
