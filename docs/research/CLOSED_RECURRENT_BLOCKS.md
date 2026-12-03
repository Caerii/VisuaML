# Reusing a recurrent block when the state returns to a line

A fixed schedule can split an initial-state line into more and more regions.
The folding control doubles the count every step. If a short block sends the
line back into itself, we can compile that block once, run its scalar map
repeatedly, and reconstruct the full state at the end. The representation
then depends on one block's complexity instead of the length of the run.

## The closure check

Write the line as `L(t) = a t + b` on a closed interval. The exact compiler
produces the block's full-state affine map on every region. Choose a
coordinate where `a` is nonzero and solve for the corresponding output
parameter. Substituting that parameter into every coordinate of `L` must
reproduce the full-state map as an affine identity. Both ends of each region
must also map into the parameter interval. These two checks cover the
interior because the map on a region is affine.

Each certified block then satisfies `B(L(t)) = L(g(t))` with
`g(t)` in the same interval. The Lean proof shows that this identity
survives any number of repetitions, and also any sequence of individually
certified blocks sharing the same line and interval. The NumPy benchmark
implements repeated use of one block and checks final-state values. The
closure check is exact for rational weights. The float64 evaluator uses
rounded coefficients, so numeric equivalence needs its own audit.

The maximum absolute regional slope bounds the scalar map's gain. If a
block introduces local error of at most `δ` and has gain at most `L`,
the next error is bounded by `δ + L * current_error`. Repeating a block
with gain above one can magnify rounding differences. The Lean recurrence
lemma formalizes the accumulation step under those bounds. The benchmark's
float64 error measurements apply to the audited inputs.

## Experiment

The experiment uses an exact folding control, eight archived unconstrained
cells for a closure screen, and eight newly fitted three-coordinate cells
for timing. The new cells implement two learned phase maps with controls
`0, 1`. Both phases use a declared shared state line. Training learns
the knot heights from examples and constrains them to the interval. The
closure test reads the resulting recurrent weights and verifies the actual
block maps. Timing runs 48 steps on held-out parameters. Each admitted block
must agree with rational recurrent replay at its boundary probes and meet
the float64 endpoint tolerance of `1e-8` against rational and sequential
replay. Full compilation has the same 256-region cap as block compilation.

## Results

All 32 block variants across the eight learned cells passed the endpoint
audit. The largest measured difference between a reused block and
sequential NumPy replay was `9.81e-10`. The largest measured block error
against exact rational replay was `1.19e-11`. The archive screen rejected
all eight unconstrained cells on the chosen line after two steps. The
learned timing cohort was designed to admit closure. The archive screen
tested one line and schedule and leaves other invariant sets open.

| Learned dynamics | Block length | Median warm speedup over sequential NumPy | Estimated break-even batches |
|---|---:|---:|---:|
| Contracting | 2 | 9.25× | 1 |
| Contracting | 4 | 15.15× | 2 |
| Folding | 2 | 5.69× | 1–2 |
| Folding | 4 | 10.22× | 2–8 |
| Folding | 8 | 15.36× | 9–59 |

These are local CPU results for batches of 4,096, with one OpenBLAS
thread. Each row covers four learned cells. The contracting and folding
learners' median held-out one-step errors were 0.00424 and 0.01935, compared
with 0.04409 and 0.20118 for fitted affine maps. Timing compared executions
of the same trained cell and measured final states only.

Whole-schedule compilation exceeded the cap on all four learned folding
cells, between steps 9 and 24. Every four-step block fit under the cap,
using 17 to 56 regions. The four learned contracting cells supported both
approaches. Their whole-schedule readouts were faster once built, but
they needed **771 to 2,853 batches** to recoup the extra build cost
relative to the four-step block.

The exact fold at depth 48 also exceeded the cap, at step 9. Reusing a
16-region, four-step block completed the computation at 2.58× the speed
of sequential NumPy replay. A direct triangle-wave formula was bitwise
equal on the timed batch and **13.05× faster than block reuse**. That
control illustrates how a discovered algebraic identity can do more than
generic block reuse for a circuit that exposes one.

## Reproduce

Run from `visuaml-client/voxel-replay` in the NumPy and Torch research environment.

```powershell
$env:PYTHONPATH = (Resolve-Path ../backend).Path
$env:OPENBLAS_NUM_THREADS = '1'
uv run --no-project --python <research-python> python tools/bench_closed_recurrent_blocks.py evidence/recurrent-line-regions.json evidence/closed-recurrent-blocks.json
uv run --no-project --python <research-python> python tools/compare_closed_recurrent_baselines.py evidence/closed-recurrent-blocks.json evidence/closed-recurrent-baselines.json
lean proofs/ClosedRecurrentBlock.lean
```

[Raw benchmark receipt](../../visuaml-client/voxel-replay/evidence/closed-recurrent-blocks.json) ·
[Whole-readout and closed-form comparison](../../visuaml-client/voxel-replay/evidence/closed-recurrent-baselines.json) ·
[Whole-schedule readout benchmark](RECURRENT_LINE_READOUT.md)
