# Entering an attractor during cold replay

A certified attractor only helps at a point where the state is already inside
its invariant box. Cold replay uses the original recurrent transition until a
checkpoint admits a row. It then computes that row's remaining periods by matrix
power, while the unadmitted rows continue through native replay. The output keeps
the original row order.

## Method

The benchmark rebuilt the certificates for the 40 learned-cell and schedule
cases in the attractor study. It measured replay on the 34 certified cases.
The other six remained on the native path. Each batch contains 4,096 states and
runs 64 control periods of one or two recurrent steps. The test distributions are
a unit square and a shifted, wider square with coordinates from −1.5 to 2.5.

The policies check entry only, once at period eight, once halfway, or at periods
`0, 1, 2, 4, 8, 16, 32`. Sequential NumPy is the baseline. Timed execution includes
every native prefix and tail, box test, gather, scatter, and matrix readout. The
work ledger also counts native row-periods independently of the stopwatch. The
same held-out output comparison is applied to every policy before presenting
timing results. The data receipt records cases that fail numerical agreement.

A separate selector actually times all five options on a disjoint batch from
the unit square. It selects for a workload of 20 batches. The report charges
one-time certificate construction, lowering, and measured selection time in
its comparison with direct replay. The shifted batch comes after selection.
Static plans incur certificate and lowering costs and have no profiling cost.

The Lean proof gives the exact suffix-substitution law. After native replay
reaches a certified state at a checkpoint, the certified jump for the rest
of the schedule has the same output as replaying every period. A separate
lemma bounds the number of native row-periods by the full replay budget.
Measured float64 agreement and elapsed time are separate from these exact facts.

## Results

| Starting states | Policy | Median native work retained | Median speedup before setup | Median speedup including setup across 20 batches |
|---|---|---:|---:|---:|
| Unit square | Entry only | 51.01% | 1.61× | 1.56× |
| Unit square | Once at period eight | 12.50% | 7.15× | 6.12× |
| Unit square | Progressive checkpoints | 0.80% | 16.10× | 11.41× |
| Wider square | Entry only | 96.09% | 1.01× | 0.99× |
| Wider square | Once at period eight | 12.50% | 6.86× | 6.25× |
| Wider square | Progressive checkpoints | 2.39% | 9.05× | 7.78× |

Progressive checkpoints paid for construction within 20 batches in all
34 certified cases on both distributions. The median estimated break-even
was one batch. The largest float64 difference from sequential replay
across all 34 cases, policies, and distributions was `2.23e-16`. A fixed
check at period 32 kept half the native work and delivered a median
speedup including setup of 1.87× and 1.86× on the two distributions.

Certificate construction and lowering cost a median of 3.58 ms. Timing
the whole portfolio on a separate batch cost a median of 176.75 ms. The
selector chose progressive checkpoints for 26 cases and direct replay for
eight. Counting selection, its median total speedup across 20 batches
was 1.07× on the unit square and 1.05× on the wider square. The measured
profile includes running all candidates for agreement and timing.

The wider initial distribution nearly eliminated the value of checking
only at entry. It still left room for a large gain from checking during
execution, because most of the certified cases reached their boxes after
a short native prefix. These results cover local CPU final-state replay
of the tested synthetic recurrent cells. The six cases without a
certificate are recorded in the denominator of the certification screen
and outside the 34-case timing comparison.

## Reproduce

Run from `visuaml-client/voxel-replay` in the NumPy and Torch research environment.

```powershell
$env:PYTHONPATH = (Resolve-Path ../backend).Path
$env:OPENBLAS_NUM_THREADS = '1'
uv run --no-project --python <research-python> python tools/bench_attractor_dispatch.py evidence/recurrent-line-regions.json evidence/recurrent-attractors.json evidence/attractor-dispatch.json
lean proofs/AttractorDispatch.lean
```

[Checkpoint and cost receipt](../../visuaml-client/voxel-replay/evidence/attractor-dispatch.json) ·
[Attractor certificate](RECURRENT_ATTRACTOR_BOXES.md)
