# Finding when a recurrent rule changes

A motif entry can record a rule, the conditions under which it applies,
and a probe that distinguishes it from plausible alternatives. We tested
that structure on two-state systems with a scalar input. The candidates
were global affine and quadratic maps, smooth gates, and piecewise affine
or piecewise quadratic maps. Each switched reference had a single plane
in the joint state and input coordinates. These are controlled dynamics
with an intervenable state, related to the established problem of
identifying piecewise affine systems. [Roll, Bemporad, and Ljung](https://cse.lab.imtlucca.it/~bemporad/publications/papers/automatica-hyb-id.pdf)

## Evidence for the boundary

Fit candidate maps to noisy transitions, select among them on separate
validation transitions, then intervene on the proposed boundary. Hold
coordinates tangent to the proposed surface fixed and probe normal to it
at two distances. For a scalar hinge $f(z)=\max(z,0)$,

$$
f(z+h)+f(z-h)-2f(z)=\max(h-|z|,0),\qquad h\geq0.
$$

At the true threshold the difference is proportional to $h$. After
division by $h$, the signal persists as the probe shrinks. In a twice
continuously differentiable map it tends to zero. A misplaced center can
also make a genuine hinge disappear from the smaller probe. The Lean proof
checks the exact integer identity and the $4\epsilon$ error bound for a
stencil with each observation perturbed by at most $\epsilon$.
[Boundary proof](../../visuaml-client/voxel-replay/proofs/PiecewiseBoundaryProbe.lean)

Some nonlinear switches are smoother at the boundary. A squared hinge
$\max(z,0)^2$ has a continuous slope, so the first probe decays with $h$
even when centered correctly. A separate known-boundary test subtracts
the two one-sided second differences and divides by $h^2$. At zero,
the affine hinge gives first-probe value 1 and second-probe value 0.
The squared hinge gives first-probe value $h$ and second-probe value 2.
For the cubic hinge both normalized signals shrink on finer scales.
These controls show why entries need to specify which derivative changes.
With bounded observation error the second probe incurs error up to
$6\epsilon/h^2$. A finer probe can therefore make detection harder on
noisy data. The multidimensional search below targets a jump in slope.

A steep smooth gate can look like a hard boundary at both measured
scales. In the known-boundary control, increasing softplus steepness
from 32 to 256 makes its two-scale slope statistic pass the same
threshold as a hard hinge. In fact the smooth approximation is within
$\log(2)/\beta$ of the hinge everywhere. Where two predictions differ by
at most twice the noise bound, both can admit the same measurement.
The Lean check includes this interval-overlap argument. A finite
probe therefore identifies a regime at the resolution of the test and
against its declared alternatives.

## What happened on held-out systems

With the true planes represented in the candidate dictionary, the test
identified all 16 switched cases, including the correct affine or
quadratic order, and classified all 32 controls correctly. When the
true plane was rotated and moved away from the grid, the same method
missed all 16 switched cases. The smooth gate absorbed the error in
boundary location in this cohort.

A second experiment uses previously unseen seeds and moved, rotated
planes. It spends 252 evaluations scanning 12 lines near a candidate
surface, estimates a plane from the peaks of the second difference,
and spends up to 60 more evaluations confirming the refined plane at
new locations. The four failed recoveries did not provide sufficient
interior peaks to fit a plane. Each admitted piecewise model identified
the correct local order and improved validation error over its previous
selection. The 32 controls include steep continuous gates that could
otherwise be mistaken for hard switches.

| Fresh rotated systems | Detected by dictionary | Detected after refinement | Median 14-step rollout RMSE, before → after |
| --- | ---: | ---: | ---: |
| Piecewise affine | 0/8 | 6/8 | 0.01298 → 0.000186 |
| Piecewise quadratic | 0/8 | 6/8 | 0.01354 → 0.000385 |
| Global or smooth controls falsely identified as piecewise | 0/32 | 0/32 | — |

On a third, independently seeded set, compare these targeted lines
with random queries at the same number of oracle evaluations. The
random arm uses its samples to continuously refine the fitted plane
by coordinate search, then reserves 60 evaluations to confirm the
boundary. Both methods recovered 16/16 moved switches and labeled
0/32 controls as piecewise. For the affine cases, median rollout RMSE
was 0.000137 with targeted queries and 0.000491 with random queries.
For the quadratic cases, it was 0.000270 and 0.000336. After the shared
dictionary fit, the targeted refinement and confirmation took about
1–2 ms median across the two switched families, versus 40–132 ms
for the tested random-query coordinate search on the same desktop.
These small timings vary with host load. The query budget and error
comparisons are specific to the synthetic oracle and implementations.

The targeted scans used noiseless output access. The regular training
and validation observations used bounded noise. Scope the result to
single planar boundaries in controlled, observable dynamics. A fitted
range of validity and a comparison against smooth responses are needed
before treating an observed bend as evidence of a discrete regime.

The records in MLIndex's `state-dependent-transition` family
preserve the control cases and missed detections alongside the
successful cases. The index tags record the chosen model, local order,
reference family, and whether the test was grid-aligned, off-grid, or
refined. The equal-budget cohort records both refinements.
[Motif index](../../visuaml-client/voxel-replay/tools/motif_index.py)

## Reproduction

Run from `visuaml-client/voxel-replay` in the NumPy research environment.

```powershell
python tools/evaluate_piecewise_motif_discovery.py evidence/piecewise-motif-discovery.json
lean proofs/PiecewiseBoundaryProbe.lean
```

[Runner](../../visuaml-client/voxel-replay/tools/evaluate_piecewise_motif_discovery.py) ·
[Receipt](../../visuaml-client/voxel-replay/evidence/piecewise-motif-discovery.json)
