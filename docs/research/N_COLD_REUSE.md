# Learn reuse cost during normal work

The M-phase learned which proposed motifs might recur. Its cold comparison still charged 0.891 seconds for a separate time calibration. This experiment starts with an empty timing model and an empty recurrence history. It shares the same base motif catalogue, 100 ms task cap, 95% development stop and 1 ms modeled price per added confirmation label with the previous benchmark. There is no calibration run, pretrained timing estimate or timing archive. [Previous recurrence experiment](M_RECURRENCE.md)

## How a task informs the next one

- Keep the median of up to 16 previous search times for each nominated composition. Include searches that hit the deadline, since their elapsed cost was real.
- Keep up to 16 observed direct-reuse times across motifs, with at least three saved checkpoints that actually reached the shared development target. Estimate the cost of future direct reuse as the upper quartile of those times.
- Before recording the current task, subtract the reuse estimate from the candidate's observed search cost and multiply the positive difference by its expected number of returns. The existing recurrence model discounts stale nominations. Buy 24 labels only when the predicted gain covers their price plus the 3 ms confirmation allowance.
- An independent confirmation still needs perfect label agreement and a 12-point lead. Admission can change subsequent tasks. It cannot update the architecture or checkpoint already chosen for the current task.

A single task gives one observed timing outcome. These observations do not identify the causal training-time saving for every motif because the same task is not executed both ways by the live policy. The estimator borrows successful reuse times across motifs. The matched stream benchmark measures whether using that proxy helps in practice. It records failed and capped tasks, decision work, timing updates, acquired labels, and held-out accuracy.

## Frozen evaluation

Eight fresh seeds provide separate randomized 64-task schedules for each workload. Interleaved schedules mix recurring, isolated and unsupported rules. Late-burst schedules put one-off rules and known tasks before the recurring block. Sparse schedules separate the only repeated candidate by at least 28 tasks. Input length and key distributions shift independently of the rule. Schedules freeze before training. Each policy gets the same training and development data. All scored labels open after task decisions. A prefix replay audits every recurrence forecast and cost estimate from earlier receipts.

Frozen memory and halving use the same architecture portfolio and training stop rule. The cost ledger includes common panel creation, online training and selection, the learner's timing updates and initialization, admission costs, modeled label prices, and held-out verification. A one-time empty PyTorch initialization is common to all policies. Historical operator engineering and actual human acquisition costs are outside this fixture.

The first sustained crossover is the first observed task prefix after which the learned policy costs less and stays within one percentage point of the comparator's held-out accuracy or better. Final paired intervals resample full streams. Prefix positions are descriptive. There is no prepaid calibration to subtract from these results.

## Local results

| Stream | Online accuracy | Frozen accuracy | Halving accuracy | Labels purchased |
| --- | ---: | ---: | ---: | ---: |
| interleaved | 86.46% | 76.63% | 45.49% | 408 |
| late burst | 87.20% | 76.91% | 46.09% | 384 |
| sparse | 89.54% | 89.52% | 45.40% | 0 |

| Stream | Comparator | Sustained crossover | Final cost difference | Paired 95% cost interval |
| --- | --- | ---: | ---: | ---: |
| interleaved | frozen | 19 | -0.663 s | [-0.706, -0.620] s |
| interleaved | halving | 1 | -2.915 s | [-2.977, -2.857] s |
| late burst | frozen | 33 | -0.711 s | [-0.756, -0.670] s |
| late burst | halving | 1 | -2.878 s | [-2.944, -2.800] s |
| sparse | frozen | None observed | +0.022 s | [-0.009, +0.056] s |
| sparse | halving | 1 | -3.364 s | [-3.460, -3.249] s |

A negative difference favors online learning. Accuracy intervals use the online policy minus its comparator.

- interleaved versus frozen gave an accuracy interval of [+9.32, +10.28] percentage points.
- interleaved versus halving gave an accuracy interval of [+39.22, +42.60] percentage points.
- late burst versus frozen gave an accuracy interval of [+9.98, +10.67] percentage points.
- late burst versus halving gave an accuracy interval of [+38.76, +43.94] percentage points.
- sparse versus frozen gave an accuracy interval of [-0.06, +0.12] percentage points.
- sparse versus halving gave an accuracy interval of [+41.28, +47.30] percentage points.

The estimator was reconstructed from the logged prefix for 1,536 decisions. The ledger records zero extra training tasks for timing calibration. Fresh task streams and modeled acquisition prices give a bounded local comparison.
On interleaved, the admitted motifs were subsequently reused 93 times on matching tasks, with median fit time savings of 67.31 ms against frozen memory.
On late burst, the admitted motifs were subsequently reused 96 times on matching tasks, with median fit time savings of 67.43 ms against frozen memory.

[Frozen plans and full per-task evidence](../../visuaml-client/voxel-replay/evidence/local-n-cold-reuse.json)

## Reproduce locally

From `visuaml-client/voxel-replay`, use the local research Python environment and a fresh output path.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
python tools/test_motif_reuse_savings.py
python tools/test_motif_recurrence.py
python tools/test_l_admission.py
python tools/evaluate_n_cold_reuse.py N/primary
```
