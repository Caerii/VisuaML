# Skipping recurrent steps inside a certified attractor

An unconstrained recurrent cell can have a complex global map and a simple
local one. Around a stable fixed point, a set of ReLU gates may keep the
same signs whenever the state returns to that neighborhood. The return
map is then affine, and a matrix power can replace dozens of transitions.
The guard tests each starting state and sends states outside the certified
region through the original recurrence.

## What the certificate establishes

Run a few anchor states to propose gate signs for one control period.
Compose the corresponding affine transitions and solve for their shared
fixed point `c` at the period boundary. Let `M` be the linear part of
that return map. Solve `w - abs(M) w = 1` for positive widths, then
normalize their scale. The condition `abs(M) w ≤ q w`, with `q < 1`,
shows that displacement from `c` contracts in a weighted box. This can
hold even when an axis-aligned square would expand along one coordinate.

The compiler propagates each gate's affine preactivation back to the
starting coordinates and bounds it over the entire box. It shrinks the
radius until every phase agrees with the proposed signs, including the
interior of the control period. The box is then invariant at period
boundaries. Starting inside it, the exact state after `k` periods is
`c + M^k (x - c)`. The runtime checks box membership against inward-rounded
endpoints and evaluates the matrix power in float64. The Lean lemmas
formalize radius preservation and repeated contraction under the verified
gain inequality.

## Local results

Eight archived models and twelve centered-gate training runs contributed
40 model-and-schedule cases. The same unconstrained two-state cells ran
under steady and alternating controls. The compiler certified 34 cases
using a 32-period proposal burn-in. The six failures were the three
wider centered models trained on the folding target, under both schedules.

| Test states | Median share inside the box | Median speedup including the guard and fallback | Cases with a timing win |
|---|---:|---:|---:|
| Fresh draws from the unit square | 49.13% | 1.59× | 28/34 |
| Same draws after 32 periods of native replay | 100% | 53.91× | 34/34 |
| Draws inside the certified box | 100% | 65.19× | 34/34 |

Batches contained 4,096 starting states. Each batch ran another 64
periods, or 64–128 native steps. The fresh-draw measurement includes the
full cost of evaluating out-of-box states. The warmed measurement starts
after replay and times only the remaining 64 periods. These are local
CPU comparisons against sequential NumPy with fused skip and gate
projection at each step. The median proposal, certification and lowering
cost was 2.71 ms. The largest final-state difference against sequential
float64 replay was `2.23e-16`. Exact rational checks covered every box
corner for one period and fresh interior probes over six periods.

For 30 of the 34 certificates, exact rational arithmetic bounds the
state's maximum coordinate distance to the fixed point by `1e-10` after
64 periods. This gives a verifiable criterion for choosing a fixed-point
approximation when an application can tolerate that error. The speed
table measures the finite-horizon matrix readout.

## What distinguishes the rejected folding cells

On 512 fresh trajectories per case, the wider centered contracting cells
showed zero median gate switches after burn-in and median log sensitivity
between −1.000 and −0.926 per step. The folding cells showed positive
sensitivity in all six cases. Restricting the analysis to the 456–485
trajectories per case whose coordinates stayed within ±2 throughout the
measured window, their median log sensitivity was +0.335 to +0.392 per
step, and median gate switching occurred on 44–57% of transitions.
Separating the bounded subset matters because some folding trajectories
also escaped to very large values. The measurement uses a 64-step
Jacobian product with analytic derivatives cross-checked by finite
differences. The result concerns finite-time behavior on these inputs.

## Reproduce

Run from `visuaml-client/voxel-replay` in the NumPy and Torch research environment.

```powershell
$env:PYTHONPATH = (Resolve-Path ../backend).Path
$env:OPENBLAS_NUM_THREADS = '1'
uv run --no-project --python <research-python> python tools/bench_recurrent_attractors.py evidence/recurrent-line-regions.json evidence/recurrent-attractors.json
uv run --no-project --python <research-python> python tools/audit_recurrent_attractor_sensitivity.py evidence/recurrent-attractors.json evidence/recurrent-attractor-sensitivity.json
lean proofs/RecurrentAttractor.lean
```

[Attractor benchmark receipt](../../visuaml-client/voxel-replay/evidence/recurrent-attractors.json) ·
[Sensitivity audit](../../visuaml-client/voxel-replay/evidence/recurrent-attractor-sensitivity.json) ·
[Closed recurrent blocks](CLOSED_RECURRENT_BLOCKS.md)
