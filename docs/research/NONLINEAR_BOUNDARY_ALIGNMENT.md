# Learning a curved gate from paired probes

The [linear paired-anchor experiment](BOUNDARY_ANCHOR_ALIGNMENT.md)
recovered the source gate direction in receiver coordinates without a
supplied map. This experiment hides the gate behind a nonlinear shear.
A receiver still sees paired activations for common stimuli, and learns
the source score rather than reconstructing the entire source state.

## What is identifiable

A shear can leave the two tangent coordinates unchanged and add their
product along the gate normal. A source hyperplane then pulls back to a
receiver score of the form

$$
q(x)=n^\mathsf{T} x+\kappa(t_1^\mathsf{T}x)(t_2^\mathsf{T}x).
$$

The surface at the new receiver threshold can be curved even when the
source gate is linear. Affine and quadratic score models fit different
feature dictionaries. Probes that vary one coordinate at a time can
span the original state space and still carry zero information about
the mixed term. The Lean proof gives an exact axis-only
indistinguishability witness and decomposes the local score into its
affine tangent and mixed remainder. A tangent-side prediction is
certified when its margin exceeds a known bound on that remainder.
[Lean proof](../../visuaml-client/voxel-replay/proofs/CurvedGatePullback.lean)

Comparing candidate feature dictionaries is also used in sparse
identification of dynamics. Here the fit is on the transported gate
score, followed by a separate fit of the receiver dynamics.
[Brunton, Proctor and Kutz](https://doi.org/10.1073/pnas.1517384113)

## Controlled receiver results

Use 12 or 32 pairs for calibration and 24 independent broad pairs to
check the source score. The affine chart uses the raw coordinates and
the quadratic chart adds the six degree-two products. Require a
centered feature singular-value ratio of at least 0.045 and relative
audit error of at most 0.20. Choose quadratic only if it improves
audit error by at least 25% relative to affine. Then refit the receiver's
threshold, hinge order and coefficients on 28 labeled transitions.
The chart-only rule uses the selected chart. The joint rule additionally
requires its receiver validation loss to beat the linear from-scratch
search on 28 held-out transition labels. This rule runs and charges
both searches where a chart is admitted. Report performance on unseen
states and two eight-step rollouts.

| Receiver, 32 calibration pairs | Median source score audit error, affine / quadratic | Joint rule choice | Median rollout ratio to scratch |
| --- | ---: | --- | ---: |
| Affine | 0.040 / 0.043 | Affine in 16/16 | 0.063 |
| Quadratic shear | 0.599 / 0.039 | Quadratic in 16/16 | 0.053 |
| Quadratic shear, axis-only calibration | 0.621 / 0.619 | Scratch in 16/16 | 1.000 |
| Cubic shear | 0.311 / 0.307 | Scratch in 16/16 | 1.000 |
| Correct quadratic chart, unrelated receiver gate | 0.599 / 0.039 | Scratch in 16/16 | 1.000 |

With 12 pairs, the joint rule selected quadratic on 12/16 broadly
calibrated quadratic receivers and beat scratch in those 12. With 32
pairs it beat scratch in all 16, and reduced the median proportion of
near-boundary points assigned to the wrong side from 50.3% with the
affine chart to 11.6% with the quadratic chart. The noiseless chart
control reached 1.3% on that metric. The 12- and 32-pair settings
repeat the same teacher cases using nested observations.

On the axis-only fixtures, the quadratic fit's median audit error
was 0.072 on new points on the original axes and 0.619 on broad
points. Its lifted design was singular. On the unrelated fixtures,
the chart-only rule passed all 16 quadratic charts at 32 pairs and
had 8.60 times the median paired rollout loss of scratch. These are
distinct ways transfer can fail. Cubic fixtures fail the chart audit
because the tried degrees are insufficient. Unrelated fixtures pass
the chart audit and fail receiver validation.

The forced transported receivers try 74 threshold and order fits per
chart, while scratch tries up to 361 linear-direction fits. The
independent comparison reports accuracy with those declared search
families. The joint rule incurs the scratch search even when it
ultimately selects the transferred score.

## Buying probes that can reveal curvature

Start with 12 axis-only pairs. Choose more receiver states from a
public pool before seeing their paired source scores. The sparse pool
contains 84 axis-only points and 12 broad points. In the confined
control, all 96 points lie on the axes. Passive, raw-coordinate and
quadratic-feature acquisition draw from the same pool and pay the
same cost per measured pair.

The active methods prioritize an increase in the rank of the centered
scatter matrix and then its weakest supported eigenvalue. That
ordering matters when three directions are missing. Adding a useful
point can increase rank by one while the smallest eigenvalue remains
zero. The lifted method computes this criterion with quadratic
features, where the missing measurements become visible. The raw
method sees a full-rank three-dimensional design from the start.
The [earlier scatter proof](../../visuaml-client/voxel-replay/proofs/GateAnchorIdentifiability.lean)
applies to either feature vector.

| Sparse-pool acquisition | Charts admitted with 3 extra pairs | With 4 | With 6 | Median rollout ratio at 4 |
| --- | ---: | ---: | ---: | ---: |
| Passive | 0/16 | 0/16 | 0/16 | 1.000 |
| Raw-coordinate | 0/16 | 0/16 | 0/16 | 1.000 |
| Quadratic-feature | 6/16 | 12/16 | 16/16 | 0.204 |

After four extra pairs, the joint policy reused all 12 admitted
quadratic charts and beat scratch in those 12 cases. Median selection
time for the four lifted queries was 3.29 ms, excluding record capture
and receiver fitting. The confined control admitted zero across all
three methods and budgets. An acquisition policy can locate relevant
measurements inside an available pool. It cannot restore rank when
those measurements are absent.

These are deliberately controlled three-state fixtures with a
predeclared affine and quadratic score library. Hidden pretrained
activations may require different features and a separate intervention
interface. MLIndex records the tested feature basis and probe support
alongside accepted charts, false chart-only transfers, and fallbacks.

## Reproduction

From `visuaml-client/voxel-replay`, use the existing research Python
environment and make the backend importable. The alignment design was
frozen at `c7b79bd` and active acquisition at `3305c08`.

```powershell
$env:PYTHONPATH=(Resolve-Path ../backend).Path
$env:OPENBLAS_NUM_THREADS='1'
python tools/evaluate_nonlinear_boundary_alignment.py evidence/recurrent-boundary-transfer.json evidence/nonlinear-boundary-alignment.json
python tools/evaluate_active_curvature_anchors.py evidence/recurrent-boundary-transfer.json evidence/active-curvature-anchors.json
lean proofs/CurvedGatePullback.lean
```

[Alignment receipt](../../visuaml-client/voxel-replay/evidence/nonlinear-boundary-alignment.json) ·
[Active acquisition receipt](../../visuaml-client/voxel-replay/evidence/active-curvature-anchors.json)
