# Learn which motifs recur before paying for labels

The previous admission policy estimated future savings from the stream's remaining length. That worked on recurring tasks and prompted unnecessary purchases on sparse streams. This follow-up estimates recurrence separately for each proposed motif. A long stream by itself supplies no evidence that a particular motif will return. [Previous admission experiment](L_ADMISSION.md)

## How the learner makes a purchase

1. Use the already available development labels to check the current catalogue. When it has a confident match, reuse it. When it cannot decide, the same labels may nominate an absent composition.
2. Before crediting the current nomination, estimate its recurrence rate from earlier nominations. Each previous task contributes decaying exposure, and each previous nomination contributes a decaying hit for that specific motif. A prior of 12 exposure units with zero hits shrinks the estimate toward zero. At decay 0.92 per task, a hit's weight halves after about eight tasks.
3. Multiply the estimated rate by the remaining number of tasks and cap the forecast at two future reuses. Buy 24 independent labels only if this forecast times the archived median time saving exceeds the label cost plus 3 ms for confirmation.
4. Require perfect agreement on the confirmation panel and a lead of 12 points over every current catalogue option. Record the current nomination only after the purchase decision. A new entry can affect later decisions.

This treats a nomination as evidence of recurrence, with independent confirmation for admission. It allows evidence to decay after a regime change. It does not forecast zero-shot recurrence for unseen motifs. There can be a missed reuse before the evidence is strong enough to buy. The recurrence fit runs online from an empty state for each independent stream. No held-out scores or future task identities train it.

## Benchmark and break-even definition

Compare learned recurrence, the previous horizon-only prior, frozen memory, and successive halving. The three fresh stream families each have eight randomized 64-task layouts. The mixed family interleaves recurrent and one-off compositions. The late-recurrence family starts with one-offs before recurrent motifs arrive. The sparse family has primarily isolated compositions and one widely separated repeat. All include known motifs, length shifts, and tasks outside the candidate repertoire. The exact layouts and seeds are frozen before search. These are fresh synthetic streams using the same task interface as the previous work.

Reuse the 100 ms online cap, shared 95% development stop, independent held-out scoring, and 1 ms assumed acquisition price for each extra label. Costs include common panel construction, training and selection, admission, and held-out verification. Prepaid comparisons omit archived time calibration. Cold comparisons charge the full calibration time to growing memory when comparing against frozen memory or halving. Both admission policies share the same calibration when compared against each other. Historical operator design and actual human labeling labor remain unpriced.

A sustained crossover is the first observed prefix where cost is lower and accuracy falls within one point of the comparator or better through the remaining stream. The final paired intervals resample whole streams. Prefixes describe the observed layouts. One-off labels are counted retrospectively from benchmark truth. The buyer has access only to its existing labels and past nominations.

## Results at 1 ms per purchased label

| Stream | Learned accuracy | Horizon prior | Frozen | Halving | Labels learned / prior |
| --- | ---: | ---: | ---: | ---: | ---: |
| mixed | 88.83% | 88.56% | 83.79% | 46.32% | 216 / 888 |
| late recurrence | 87.95% | 86.76% | 84.24% | 46.82% | 168 / 936 |
| sparse | 90.36% | 90.49% | 90.33% | 48.23% | 0 / 840 |

| Stream | Comparator | Prepaid crossover | Cold crossover | Cold final cost difference |
| --- | --- | ---: | ---: | ---: |
| mixed | prior | 36 | 36 | -0.008 s |
| mixed | frozen | 20 | None | +0.540 s |
| mixed | halving | 1 | 23 | -2.075 s |
| late recurrence | prior | 2 | 2 | -0.056 s |
| late recurrence | frozen | 36 | None | +0.647 s |
| late recurrence | halving | 1 | 20 | -2.242 s |
| sparse | prior | 1 | 1 | -0.082 s |
| sparse | frozen | 21 | None | +0.884 s |
| sparse | halving | 1 | 19 | -2.592 s |

Negative cost differences favor learned recurrence. Crossovers are sustained task-prefix point estimates. Final interval evidence is listed below.

- mixed versus prior gave a cold cost interval of [-0.053, +0.029] seconds and an accuracy interval of [-0.65, +1.29] points.
- mixed versus frozen gave a cold cost interval of [+0.515, +0.562] seconds and an accuracy interval of [+4.64, +5.39] points.
- mixed versus halving gave a cold cost interval of [-2.177, -1.963] seconds and an accuracy interval of [+39.68, +45.58] points.
- late recurrence versus prior gave a cold cost interval of [-0.121, +0.005] seconds and an accuracy interval of [-0.03, +2.46] points.
- late recurrence versus frozen gave a cold cost interval of [+0.571, +0.746] seconds and an accuracy interval of [+2.50, +4.57] points.
- late recurrence versus halving gave a cold cost interval of [-2.330, -2.164] seconds and an accuracy interval of [+37.91, +44.79] points.
- sparse versus prior gave a cold cost interval of [-0.117, -0.049] seconds and an accuracy interval of [-0.32, +0.04] points.
- sparse versus frozen gave a cold cost interval of [+0.851, +0.924] seconds and an accuracy interval of [-0.02, +0.08] points.
- sparse versus halving gave a cold cost interval of [-2.654, -2.537] seconds and an accuracy interval of [+39.09, +45.13] points.

- mixed used 0 labels on one-off compositions versus 528 for the horizon prior. 9 of 9 purchases had a later appearance of their nominated rule.
- late recurrence used 0 labels on one-off compositions versus 600 for the horizon prior. 7 of 7 purchases had a later appearance of their nominated rule.
- sparse used 0 labels on one-off compositions versus 600 for the horizon prior. 0 of 0 purchases had a later appearance of their nominated rule.

An independent pass recomputed all 1,536 forecasts from the recorded prefix of nominations and checked every purchase against the frozen price and budget rule. The archived time calibration cost 0.891 seconds. It estimated a median 64.25 ms saving from direct reuse. The label price is an assumption and the task orders are synthetic.

[Frozen plans and per-task receipts](../../visuaml-client/voxel-replay/evidence/local-m-recurrence.json)

## Reproduce locally

Use the research Python environment in `visuaml-client/voxel-replay`, with an empty output directory. `L` is the prior local admission run.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
python tools/test_motif_recurrence.py
python tools/test_l_admission.py
python tools/evaluate_m_recurrence.py M/primary L/primary/calibration.json
```
