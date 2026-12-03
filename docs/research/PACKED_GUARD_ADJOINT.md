# Pack backward passes across independent recall branches

Skipping old-answer derivatives made native Qwen fitting cheaper but changed which edits survived held-out recall in the [selective-refresh experiment](SELECTIVE_GUARD_REFRESH.md). Here every target and guard derivative is refreshed. The shortcut changes how the gradients are computed.

## Why the packing is exact

Target, archive, and country reads replay from separate copies of the candidate cache. Let pᵢ be the edit coordinates for branch i, with all copies initialized to the same edit. The margin at depth t of branch i depends only on pᵢ. Different branches can have different answer lengths.

At one depth, differentiate the sum of the active margins with respect to the separate parameter copies. The gradient on pᵢ comes only from branch i. Reading the slices recovers every separate margin gradient at that depth. This replaces a reverse pass per answer token across all branches with a reverse pass per token depth in the longest branch. The forward paths and final optimization coordinates are unchanged. The separate copies are used only during differentiation, and inference still receives one shared edit. Lean proves the exact block-diagonal sum identity given branch independence. Native probes verify that an edit to just one batch row leaves the other branch margins unchanged.

## Native paired protocol

The two Qwen modes use the same solver and edit cap, including fresh target and guard derivatives at every round, the same smooth target backward rule, native line search, and exact greedy admission. They share four pre-existing factual cases and three answer-free held-out continuations per case. The shared-parameter version takes separate reverse passes. The packed version uses separate parameter slices and one reverse pass per active depth. Run order alternates across cases.

For every case, first audit equality of the untouched and packed initial margin Jacobians. The paired fit records the candidate margin trace, the number of backward calls, charged construction time, the final patch difference, and exact greedy results. Derivative timing includes the native forward used to create its graph. Independent serial decoding checks every direct admission and every joint held-out pass. GPT-2 and DistilGPT-2 supply additional native derivative checks on two prompts each.

### Native results

| Backward implementation | Backward calls | Derivative phase | Charged construction | Verified direct | Joint held-out |
| --- | ---: | ---: | ---: | ---: | ---: |
| Separate score rows | 85 | 62.0 s | 92.8 s | 4/4 | 6/12 |
| Packed independent rows | 34 | 31.0 s | 60.3 s | 4/4 | 6/12 |

Every Qwen case produced identical initialization margins, Jacobian rows, accepted margin traces, finished patch tensors, and held-out reports. Packed construction took 35% less time in this four-case paired run. The GPT-2 and DistilGPT-2 initial derivative checks were exact on both prompts for each checkpoint.

The untouched native branches kept identical margins in both isolation audits. A fixed key perturbation changed the probed branch's margin on all four GPT checks and on Norway. For the Qwen checks we also perturbed only the country branch, along its normalized first-score derivative, at doses 1.3, 3, and 6 until a change was visible. That second perturbation gave a measurable change on Portugal, Canada, and Italy. Together the audits exercised a measurable change in one isolated branch on all eight checks.

## Controlled scaling check

Nine trained hybrid checkpoints supply fixed memories. The same recurrent-memory edit is read by 1, 4, 16, or 32 independent query branches, with one to three score rows per branch. Both paths include graph construction and a backward pass for every needed result. Their derivatives must agree before timing. This isolates the packing mechanism from the rest of a language-model decoder.

### Hybrid scaling results

All 36 model/branch configurations produced exactly the same derivative rows. The medians below are over nine checkpoints, with eight repetitions per timed path.

| Independent query branches | Separate backward calls | Packed backward calls | Separate time | Packed time |
| --- | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | 0.44 ms | 0.53 ms |
| 4 | 7 | 3 | 2.41 ms | 2.45 ms |
| 16 | 31 | 3 | 11.07 ms | 8.67 ms |
| 32 | 63 | 3 | 22.48 ms | 16.77 ms |

Each backward call still processes the active branch computations. The number of calls is therefore a poor stand-in for execution time, especially for a small CPU readout. The measured saving appears as the number of branches grows.

## Reproduce

From the voxel replay directory, use the same local models and backend environment as the earlier acquisition runs.

```powershell
python tools/bench_packed_guard_adjoint.py $qwen $gpt2 $distilgpt2 evidence/local-s-attention-code-edit.json evidence/local-factual-acquisition.json packed.json
python tools/bench_hybrid_packed_adjoint.py evidence/local-x6-hybrid.pt hybrid-packed.json
python -m unittest discover -s tools -p test_packed_branch_adjoint.py
lean proofs/PackedBranchAdjoint.lean
```

[Native parity, timing, and indexed motif](../../visuaml-client/voxel-replay/evidence/local-packed-guard-adjoint.json) · [Hybrid scaling and derivative parity](../../visuaml-client/voxel-replay/evidence/local-hybrid-packed-adjoint.json)