# When a compiled recurrence pays for itself

A recurrent cell normally runs one transition for each step. When the control
schedule is fixed and the initial state varies along a single line, the exact
compiler can collapse those transitions into a piecewise affine map of the
final state. The batched NumPy readout finds the interval for each input and
evaluates its affine map. The benchmark asks how many batches must reuse
that same line and schedule before this pays back the cost of compilation.

## Evidence on learned cells

The experiment used eight archived models and twelve centered-gate training
runs across three seeds, two target dynamics, and two gate widths.
Each cell was evaluated on two initial-state lines and three eight-step
control schedules. All 48 archived combinations reduced to a single region.
Among the 72 centered combinations, 51 from ten checkpoints produced
multiple final-state regions, ranging from 2 to 95.

| Learned readout cohort | Batch size | Median speedup after setup | Median batches to repay setup | Repays by 100 batches |
|---|---:|---:|---:|---:|
| Archived, one region (48) | 1 | 8.80× | 36 | 48/48 |
| Archived, one region (48) | 64 | 11.75× | 21 | 48/48 |
| Archived, one region (48) | 4,096 | 13.66× | 2 | 48/48 |
| Centered, multiple regions (51) | 1 | 5.59× | 361 | 4/51 |
| Centered, multiple regions (51) | 64 | 7.24× | 182 | 20/51 |
| Centered, multiple regions (51) | 4,096 | 5.22× | 17 | 49/51 |

At 100 batches of 4,096, the median speedup including construction was
3.27× in the learned multi-region cohort. The same 100 calls at batch size
1 were slower with compilation in 47 of those 51 cases. Median setup
was 3.30 ms for the archived cohort and 27.39 ms for the centered
multi-region cohort. Cases from the same checkpoint share model weights.

The exact folding control demonstrates the cost of increasingly complex
branching. At batch size 4,096, estimated break-even grew from 24 batches
for 64 regions to 157 for 1,024 regions. The 14-step run hit the 1,024-region
cap during step 11 after spending approximately 252 ms. That build produced
no readout, so a runtime admission policy would have to account for that
cost even if it subsequently fell back to direct replay.

## What was timed and checked

The sequential baseline used the same NumPy float64 interface, a fused
projection for skip and gate inputs at each step, and precomputed
schedule-dependent biases. Warm times are medians over eight paired blocks
with alternating execution order. Setup is the median of three runs of exact
partition construction and NumPy lowering. Break-even is the first batch
count where measured per-batch savings outweigh the median setup cost.
These are local Windows CPU measurements with one OpenBLAS thread and
resident data. The model is already trained in both arms. The benchmark
compares to the sequential NumPy baseline and uses only the final state
on each fixed line and schedule. GPU kernels, fused native recurrence,
mixed schedules, intermediate traces, and end-to-end language generation
are outside the timing scope.

Each readout was checked against exact rational evaluation of the compiled
partition, using fresh points, interval boundaries, and neighboring float64
values. The largest errors in the learned multi-region cohort were
`8.89e-15` for the compiled path and `1.34e-14` for the sequential path.
Rounding each cut up to its least representable float64 value keeps interval
selection exact for float64 parameters. The affine coefficients and final
arithmetic are floating-point, so these measurements are empirical value
checks. The Lean lemmas cover representable cut inclusion and the
break-even inequality under a fixed per-batch saving.

## Reproduce

Run from `visuaml-client/voxel-replay` in a Python environment with NumPy and Torch.

```powershell
$env:PYTHONPATH = (Resolve-Path ../backend).Path
$env:OPENBLAS_NUM_THREADS = '1'
uv run --no-project --python <research-python> python tools/bench_recurrent_line_readout.py evidence/recurrent-line-regions.json evidence/recurrent-line-readout.json
lean proofs/RecurrentLineRegions.lean
```

[Raw benchmark receipt](../../visuaml-client/voxel-replay/evidence/recurrent-line-readout.json) ·
[Exact recurrent line restriction](RECURRENT_LINE_REGIONS.md)
