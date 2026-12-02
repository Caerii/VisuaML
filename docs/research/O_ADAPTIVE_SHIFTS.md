# Adaptive motif memory under recurrence and price changes

The previous cold-start policy learned from tasks it already ran. This experiment gives it a moving target. Known compositions disappear, new ones recur, and the price of acquiring labels changes before falling again. It asks whether adapting decisions at these changes saves cost at comparable held-out quality. [Previous cold-start policy](N_COLD_REUSE.md)

## How the adaptive policy works

- **Limit the forecast.** Learn demand for the nominated motif from the last 20 observed tasks, with eight prior exposures and no prior hits. Forecast at most 24 tasks ahead and at most two future uses. If the motif has gone quiet past its idle threshold, set expected reuse to zero before recording the current sighting. The idle threshold is twice the median of its last four observed gaps, bounded to 8–20 tasks.
- **Keep the confirmation when a motif goes quiet.** Remove idle motifs from the active catalogue and preserve them in a dormant bank. If the active catalogue cannot explain the task, check a dormant candidate on two disjoint slices of the existing development panel. Successful reactivation uses the saved motif on the current task and requests no labels. It requires clear evidence that the task has the same operation.
- **Use the quote available now.** The estimated savings from normal task timings times the expected reuses must exceed the quoted cost of 24 labels plus a 3 ms allowance. The policy sees the current price and remaining task count. It sees neither future prices nor future task identities. Independent confirmation still gates genuinely new admissions.
- **Preserve the fallback.** If a plausible operation cannot earn its label cost, proceed with the existing training and search policy. Its quality and spend remain part of the result.

The previous online policy receives the same current quote and the same cheap existing labels. It keeps admitted motifs active and uses its original decaying recurrence model. This comparison tests the incremental effect of bounded forecasts and dormancy together. Frozen memory and successive halving use identical base portfolios and training limits.

## Frozen local evaluation

There are eight new paired seeds per 64-task stream family.

| Stream | What changes |
| --- | --- |
| Turnover | Early recurring motifs disappear. A different pair recurs after the switch. |
| Price shock | Recurring candidates arrive as the quote rises from 1 to 4 to 12 ms per label. At task 53 the price returns to 1 ms. |
| Return | A motif reappears after a long quiet interval. A different motif recurs during the expensive phase. |

All families include ordinary tasks, unknown or mixed rules, changing key distributions and held-out length shifts. Task orders and quote schedules freeze before training. Each policy shares a **100 ms** online cap and **95%** development stop. No calibration tasks are run. Count catalogue work, actual local model training, confirmation, measured feedback, verification, and the quoted price times the number of extra labels purchased. Quotes are modeled acquisition costs, and task families are synthetic.

Every held-out score is opened after that task has trained and updated its policy. The audit reconstructs dormancy, forecasts and purchases from earlier records. Sustained break-even is the first observed task prefix where cumulative cost is lower and accuracy is within one percentage point of the comparator or better through the remaining prefixes. Final intervals resample whole streams. Prefixes and phase values are descriptive.

## Results

| Stream | Adaptive accuracy | Previous online | Frozen | Halving | Labels, adaptive / previous |
| --- | ---: | ---: | ---: | ---: | ---: |
| turnover | 85.46% | 85.73% | 76.00% | 45.54% | 480 / 528 |
| price shock | 78.16% | 79.62% | 71.80% | 44.91% | 576 / 528 |
| return | 84.49% | 84.68% | 71.26% | 43.45% | 192 / 192 |

| Stream | Comparator | Sustained crossover | Final cost difference | Paired 95% cost interval |
| --- | --- | ---: | ---: | ---: |
| turnover | frozen | 14 | -0.574 s | [-0.705, -0.444] s |
| turnover | halving | 2 | -2.452 s | [-2.592, -2.308] s |
| turnover | online | 15 | -0.021 s | [-0.046, +0.006] s |
| price shock | frozen | 15 | -0.302 s | [-0.389, -0.235] s |
| price shock | halving | 2 | -1.734 s | [-1.885, -1.590] s |
| price shock | online | None observed | +0.112 s | [-0.033, +0.235] s |
| return | frozen | 12 | -0.785 s | [-0.850, -0.719] s |
| return | halving | 2 | -2.545 s | [-2.690, -2.384] s |
| return | online | None observed | +0.022 s | [-0.018, +0.065] s |

Negative cost differences favor the adaptive policy.

- turnover versus frozen had a final paired accuracy interval of [+7.83, +10.91] points.
- turnover versus halving had a final paired accuracy interval of [+37.57, +41.54] points.
- turnover versus online had a final paired accuracy interval of [-0.52, -0.03] points.
- price shock versus frozen had a final paired accuracy interval of [+5.23, +7.81] points.
- price shock versus halving had a final paired accuracy interval of [+29.91, +35.65] points.
- price shock versus online had a final paired accuracy interval of [-3.43, +0.89] points.
- return versus frozen had a final paired accuracy interval of [+12.26, +14.18] points.
- return versus halving had a final paired accuracy interval of [+38.37, +43.26] points.
- return versus online had a final paired accuracy interval of [-0.46, +0.04] points.

### Phase results

| Stream phase | Adaptive vs frozen accuracy | Adaptive vs previous accuracy | Adaptive vs previous cost | Labels, adaptive / previous |
| --- | ---: | ---: | ---: | ---: |
| turnover · Early recurring motifs | +5.61 pp | -0.08 pp | -0.010 s | 168 / 216 |
| turnover · Replacement motifs | +11.77 pp | -0.39 pp | -0.010 s | 312 / 312 |
| price shock · Initial price | +4.59 pp | +0.11 pp | +0.033 s | 240 / 240 |
| price shock · 4 ms quote | +0.96 pp | -1.71 pp | -0.010 s | 72 / 144 |
| price shock · 12 ms quote | +4.25 pp | -3.81 pp | +0.066 s | 0 / 0 |
| price shock · 1 ms again | +18.19 pp | -0.59 pp | +0.023 s | 264 / 144 |
| return · Early recurring motifs | +5.28 pp | +0.01 pp | -0.011 s | 192 / 192 |
| return · Quiet and expensive | +0.40 pp | +0.05 pp | +0.004 s | 0 / 0 |
| return · Return | +36.09 pp | -0.69 pp | +0.029 s | 0 / 0 |

Phase cost differences are per stream, averaged over seeds. No phase rows were used for tuning or admission.

- turnover recorded 12 dormancy events and 5/5 correct reactivations without buying labels. The current quote blocked 0 otherwise affordable acquisitions. 0 of 20 admissions had no later direct use. Label charges across all seeds were 0.480 seconds at the modeled prices for adaptive memory and 0.528 for the previous policy.
- price shock recorded 9 dormancy events and 0/0 correct reactivations without buying labels. The current quote blocked 60 otherwise affordable acquisitions. 2 of 21 admissions had no later direct use. Label charges across all seeds were 0.792 seconds at the modeled prices for adaptive memory and 0.960 for the previous policy.
- return recorded 8 dormancy events and 8/8 correct reactivations without buying labels. The current quote blocked 48 otherwise affordable acquisitions. 0 of 8 admissions had no later direct use. Label charges across all seeds were 0.192 seconds at the modeled prices for adaptive memory and 0.192 for the previous policy.

A price-blocked proposal is relative to the 1 ms quote on the same observed policy history. It gives no counterfactual accuracy estimate. A dormant rule can still need training on a later task, with time charged to that task.

[Frozen plan and task-level receipts](../../visuaml-client/voxel-replay/evidence/local-o-shifts.json)

### Decision-only forecast replay

The old and adaptive recurrence forecasts were replayed at the same quotes, timings and catalogue state from the adaptive run. These are eligibility differences on one realized history. They do not project costs or accuracy for a rerun.

| Phase | Eligible proposals | Only the old forecast would buy | Only the adaptive forecast would buy |
| --- | ---: | ---: | ---: |
| turnover/Early recurring motifs | 9 | 2 | 0 |
| turnover/Replacement motifs | 19 | 0 | 0 |
| price shock/Initial price | 10 | 0 | 0 |
| price shock/4 ms quote | 23 | 4 | 0 |
| price shock/12 ms quote | 45 | 0 | 0 |
| price shock/1 ms again | 20 | 0 | 3 |
| return/Early recurring motifs | 8 | 0 | 0 |
| return/Quiet and expensive | 48 | 0 | 0 |
| return/Return | 1 | 0 | 0 |


## Decision for the library

Keep the previous online policy as the default. The adaptive variant cleared the frozen and halving comparisons in every stream, but its advantage over the previous online policy remains unestablished. At the highest quote both policies made zero purchases. During the full price-shock stream the adaptive policy spent less on labels and finished with greater mean total cost and lower mean accuracy. The paired intervals leave uncertainty about both differences. Dormancy and reactivation are available for explicit evaluation as more varied catalogues become available.

## Reproduce locally

Run from `visuaml-client/voxel-replay` in the research Python environment, using a new output directory.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
python tools/test_adaptive_motif_memory.py
python tools/test_motif_reuse_savings.py
python tools/evaluate_o_shifts.py O/primary
```
