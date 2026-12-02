# Paying for admission only when reuse can recover the cost

In the original K stream, growing memory evaluated a 96-label admission panel on every task. It improved accuracy and avoided some searches, and it still took more total time than frozen memory. This experiment changes both the label policy and the training stop rule. Earlier K receipts remain frozen. [K expansion](K_EXPANSION.md)

## Admission policy

1. Read the already available development panel. A confident match in the current catalogue needs no additional labels.
2. If the current catalogue is inconclusive, use the same development panel to nominate a single supported composition. Unexplained or ambiguous evidence without a candidate triggers no label request.
3. Buy 24 labels only when estimated savings from future reuse exceed their price plus a 3 ms allowance for confirmation. The estimate combines the median training-time saving on eight separate source calibration pairs with a declared recurrence prior of 0.15 expected reuses per remaining task, capped at two. This is a workload prior. The gate can see the remaining task count and cannot see future task identities.
4. Test the proposed rule and current catalogue against a separately generated panel. Admission requires perfect agreement and a lead of at least 12 points on that panel. A successful admission changes later decisions only. The current task's architecture and checkpoint are already chosen.

No acquisition call occurs on a skipped task. The benchmark logs each request and failed confirmation. The always-buy control instead asks for 96 labels on all tasks with a downstream opportunity. Frozen memory uses the base portfolio throughout. Successive halving searches that same base portfolio and gets the same available training and development examples.

## Cost and quality

All policies stop once the same development accuracy target of 95% is checked and met, or continue until their 100 ms online cap. The cap includes selection or screening. Training and development panel construction, verification, and incremental admission work are measured separately and included in the cost ledger. Candidate training uses a saved checkpoint that fits the deadline. Held-out accuracy uses independent examples, including length shifts. Development accuracy alone cannot establish payback.

The nominal price is **1 ms per additional label**, applied to both buying policies. Training and development labels are shared pre-existing inputs for the comparison. Synthetic generation is included once per policy. Label pricing represents an additional modeled acquisition charge. The audit reports a price sensitivity analysis on recorded decisions and outcomes. A different price in the live gate can yield a different acquisition policy.

For each paired stream prefix, calculate growing minus baseline cost and accuracy. A sustained point-estimate crossing requires lower cost and held-out accuracy within one point of the baseline or better through the rest of the observed stream. At the final horizon, a confirmed comparison separately requires the upper paired cost interval to be below zero and the lower accuracy interval to exceed the negative one-point margin. Bootstrap whole streams so recurring tasks within a seed remain grouped. Intervals are pointwise for the named final comparisons. Prefix crossings are descriptive.

**Prepaid** comparisons start after source calibration. **Cold** comparisons charge the full calibration cost to growing memory. The synthetic motif grammar and diagnostic were supplied as code. Historical engineering costs, real labeling labor, and task-mix estimates for deployment remain unmeasured.

## Frozen streams

The primary experiment uses 10 paired seeds and 24 tasks per stream. It tests recurring compositions and a sparse stream where distinct compositions rarely recur. The longer confirmation uses eight other seeds and 48 tasks, with a separate recurring schedule and the same archived calibration. It keeps the same cap, gate, quality margin, and label price. All policies are decided before the held-out labels are opened. A fresh, planned 72-task extension kept the rule fixed once the 48-task results were available.

## Results at the nominal label price

| Stream | Growing accuracy | Frozen accuracy | Halving accuracy | Selective / always-buy labels |
| --- | ---: | ---: | ---: | ---: |
| 24 recurring | 82.99% | 69.62% | 45.19% | 528 / 22,080 |
| 24 sparse | 76.90% | 77.09% | 44.56% | 888 / 22,080 |
| 48 recurring | 86.41% | 72.57% | 46.05% | 504 / 36,096 |
| 72 recurring | 87.69% | 72.49% | 48.16% | 384 / 40,896 |

| Stream | Baseline | Prepaid crossover | Cold crossover | Cold cost difference at end |
| --- | --- | ---: | ---: | ---: |
| 24 recurring | frozen | 6 | None observed | +0.589 s |
| 24 recurring | halving | 1 | None observed | +0.056 s |
| 24 sparse | frozen | None observed | None observed | +0.992 s |
| 24 sparse | halving | 1 | None observed | +0.144 s |
| 48 recurring | frozen | 13 | None observed | +0.240 s |
| 48 recurring | halving | 1 | 25 | -0.983 s |
| 72 recurring | frozen | 13 | 56 | -0.339 s |
| 72 recurring | halving | 1 | 24 | -2.216 s |

Crossovers are task numbers. A negative final cost difference favors growing memory. Cold comparisons charge calibration once per stream.

- The 24 recurring comparison with frozen gave a cold cost interval of [+0.547, +0.627] seconds and an accuracy interval of [+11.93, +14.24] points.
- The 24 recurring comparison with halving gave a cold cost interval of [+0.012, +0.105] seconds and an accuracy interval of [+36.22, +39.31] points.
- The 24 sparse comparison with frozen gave a cold cost interval of [+0.976, +1.008] seconds and an accuracy interval of [-0.64, +0.18] points.
- The 24 sparse comparison with halving gave a cold cost interval of [+0.118, +0.166] seconds and an accuracy interval of [+29.92, +34.73] points.
- The 48 recurring comparison with frozen gave a cold cost interval of [+0.208, +0.269] seconds and an accuracy interval of [+12.51, +15.04] points.
- The 48 recurring comparison with halving gave a cold cost interval of [-1.037, -0.922] seconds and an accuracy interval of [+37.91, +42.57] points.
- The 72 recurring comparison with frozen gave a cold cost interval of [-0.468, -0.191] seconds and an accuracy interval of [+14.78, +15.63] points.
- The 72 recurring comparison with halving gave a cold cost interval of [-2.388, -2.020] seconds and an accuracy interval of [+37.84, +41.29] points.

The nominal policy is sensitive to recurrence. On the recorded 24-task recurring decisions, the prepaid frozen-memory cost advantage reaches zero at an estimated **6.72 ms per purchased label**. That estimate rises to **11.34 ms** on the 48-task recurring stream. The sparse stream lost to frozen on cost even with free labels because discovered rules had little opportunity to recur. The result exposes the limitation of using remaining horizon as a proxy for recurrence.

Calibration consumed 0.891 seconds and estimated a median 64.25 ms per future task saved by direct reuse. The 72-task run was a post-result extension at a preregistered longer horizon, with fresh seeds and the same code and costs.

[Frozen plans, cumulative paired receipts, and raw hashes](../../visuaml-client/voxel-replay/evidence/local-l-admission.json)

## Local reproduction

Use the local research Python environment from `visuaml-client/voxel-replay`. Choose fresh paths for both runs.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
python tools/test_l_admission.py
python tools/evaluate_l_admission.py L/primary
python tools/evaluate_l_horizon.py L/horizon L/primary/calibration.json
python tools/audit_l_admission.py L/primary L/primary-audit.json
python tools/audit_l_admission.py L/horizon L/horizon-audit.json
python tools/evaluate_l_followthrough.py L/followthrough L/horizon
python tools/audit_l_admission.py L/followthrough L/followthrough-audit.json
```
