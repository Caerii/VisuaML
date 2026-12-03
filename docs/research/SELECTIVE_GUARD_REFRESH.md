# Refreshing only the directions an edit needs

A local edit direction became stale quickly in the [earlier factual acquisition test](FACTUAL_ACQUISITION_DIRECTIONS.md). We investigated two ways to reduce the cost of treating all requirements equally at every step. The native Qwen solver can reuse previous guard derivatives while refreshing target derivatives. The trained hybrids permit exact deferral of guard constraints when the readout geometry is held fixed.

## Native selective refresh

Both Qwen modes use the same selected cache records, dose cap, answer targets, and line search. Their target backward pass uses a smooth competitor gradient while the forward condition uses the exact strongest rival. This distinction lets us compare backward work without changing the acceptance endpoint.

The full mode refreshes the target and every guard derivative on each step. The selective mode refreshes both initially, then differentiates only the target branches while the last observed guard margin stays at least 0.375. A candidate search that fails with reused guard derivatives triggers a full refresh. The proposed edit still has to improve the exact target constraint on native forward reads and clear the guard checks. A final serial greedy read decides admission. A failed edit leaves the clean cache active.

The four cases and three held-out continuations per case are the same as in the earlier acquisition comparison. Construction time includes prefill, fitting, and direct serial admission. Held-out decoding is excluded from construction time. These runs are paired and reverse their mode order across cases.

### Native acquisition results

| Backward policy | Verified direct | Joint held-out | Both held-out guards | Backward rows | Construction time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full refresh | 4/4 | 6/12 | 8/12 | 65 | 71.7 s |
| Selective refresh | 4/4 | 3/12 | 9/12 | 41 | 58.9 s |

Selective refresh used eight target-only passes, saved 24 backward rows and reduced charged construction time by 18%. Native checks preserved direct admission. The resulting edits produced fewer complete held-out replacements. The three lost joint passes came from Italy. In the full-refresh run, the relative change in the guard Jacobian after the first move ranged from 1.15 to 1.67 across cases. The reused rows can be quite stale. Exact candidate checks constrain the fitted reads even when those derivatives have moved, while later answer behavior remains sensitive to the selected edit.

### Check the complete pipeline

We replayed the prior selective-refinement study's sentinel and four held-out sentences with freshly acquired, selectively refreshed seeds. Norway and Portugal match two cases from that study. Italy is a diagnostic because selective refresh lost three of its joint passes in the acquisition test. The sentinel and holdout wording for this follow-up comes from the prior refinement study and differs from the acquisition test. No held-out response enters correction selection.

| Case | Selective seed only | Selective seed after gate | Earlier serial seed after gate | Selective pipeline time | Earlier pipeline time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Norway | 1/4 | 1/4 | 4/4 | 62.0 s | 54.3 s |
| Portugal | 3/4 | 4/4 | 4/4 | 48.8 s | 61.7 s |
| Italy | 1/4 | 3/4 | — | 59.1 s | — |

Norway failed its sentinel and none of the local corrections passed the native adoption checks, so the policy retained the original seed. Portugal and Italy each gained from refinement. For the two matched cases, the selective pipeline passed 5/8 reads and used 110.8 s of charged construction time, compared with 8/8 and 116.0 s for the earlier serial-seed pipeline. The timing comparison spans separately measured runs. The cheaper direct fit has yet to show a pipeline saving at matched held-out quality.

## Exact deferral in fixed hybrid charts

Fix a trained hybrid's memory state and realized queries. Restrict a write to rank one with a predetermined value contrast vector. For each read, an edit changes every rival margin by a constant times the same scalar dot product between the query address and the write direction. The intersection of all that read's rival conditions is therefore an interval. The two possible endpoints represent half-space constraints on the write direction.

There are two independent ways to avoid charging all guard constraints up front.

1. In a radius-R dose ball, the smallest value of the constraint's dot product is minus R times the row norm. A row whose lower bound already falls below that value cannot be violated.
2. Solve the remaining target constraints first. If its cheapest point passes every deferred guard, it is also cheapest in the full problem. If it violates a guard, add the strongest violated row and solve again. If even the cheapest relaxed point exceeds budget, the full problem is infeasible under that budget.

The second statement follows from containment. Every feasible point of the full problem is also feasible for the relaxation. The Lean proof formalizes both optimality and over-budget rejection. The numerical experiment compares these two strategies to solving the full interval system and then checks the chosen patch in the native Torch readout. Holding query geometry fixed is necessary for this affine certificate. The Qwen reuse heuristic uses native checks rather than this certificate.

### Hybrid results

Nine trained hybrid checkpoints supplied 5,184 chart traces. The original answers were exact on 5,160. Both planners found a bounded repair on **3,416** of those traces, and returned the same minimum-norm solution in every feasible case. Every feasible repair produced the replacement and all three protected answers in the native readout.

| Operation | Count or solver time |
| --- | ---: |
| All available guard endpoints | 28,877 |
| Guard endpoints within reach of the dose cap | 4,488 |
| Guard endpoints added to a solve after a violation | 4 |
| Full active-subset solver | 31.9 s |
| Deferred active-subset solver | 0.69 s |

These timings compare two uses of the same enumerating small-system solver. They exclude model readout and initial interval construction. They establish a saving inside this guarded linear problem, with no direct prediction of native Qwen latency.

## Reproduce

From the voxel replay directory, use the same local checkpoint and backend as the prior factual-acquisition report.

```powershell
python tools/bench_selective_guard_refresh.py $qwen evidence/local-s-attention-code-edit.json evidence/local-factual-acquisition.json refresh.json
python tools/bench_selective_seed_pipeline.py $qwen evidence/local-s-attention-code-edit.json evidence/local-prospective-factual-refinement.json evidence/local-factual-acquisition.json seed-pipeline.json
python tools/bench_hybrid_deferred_guards.py evidence/local-x6-hybrid.pt deferred-guards.json
python -m unittest discover -s tools -p test_hybrid_deferred_guards.py
lean proofs/DeferredGuardOptimality.lean
```

[Native selective-refresh receipt](../../visuaml-client/voxel-replay/evidence/local-selective-guard-refresh.json) · [Selective-seed pipeline receipt](../../visuaml-client/voxel-replay/evidence/local-selective-seed-pipeline.json) · [Hybrid constraint queries and indexed motifs](../../visuaml-client/voxel-replay/evidence/local-hybrid-deferred-guards.json)
