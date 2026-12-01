# How errors compound in learned recurrent motion

The [factor learning study](FACTOR_LEARNING_BIAS.md) measured models on individual inputs. This experiment repeatedly feeds a model's output back into itself. It asks which features of the motion survive that reuse, and whether one feature can be edited while another is preserved.

## Radius contracts while phase accumulates

The test map moves a state on the plane. For radius (r), the next radius is `r(a − br²)` and the phase advances by `ω + cr²`. The coefficients depend on a control `μ`. Here `a = 1 + μ`, and the positive fixed radius for `μ > 0` is the square root of `(a − 1)/b`. The origin is locally attracting below the transition, while an attracting invariant circle appears above it for the parameters used here. This construction is related to the discrete-time normal form for a Neimark–Sacker bifurcation. [Kuznetsov and Sacker, normal form](https://www.scholarpedia.org/article/Neimark-Sacker_bifurcation)

At a positive fixed radius, the derivative in radius-and-phase coordinates is triangular. Its radius multiplier is `a − 3br²`, its phase multiplier is one, and its radius-to-phase term is `2cr`. This last term explains why a persistent radius error can also change the turning rate. We independently checked this matrix with automatic differentiation at 12 learned fixed radii. The largest discrepancy was `5.0e-16`.

If both trajectories stay in an interval where the reference radius update has derivative bounded in magnitude by `L < 1`, and the two one-step radius maps differ by at most `ε` there, then their error obeys `e(t+1) ≤ L e(t) + ε`. From equal initial radii the error stays below `ε/(1−L)`. The local interval check uses the fitted cubic's derivative and its endpoint images. It is an analytic criterion evaluated on float64 coefficients. Lean checks the abstract invariant induction, while the replay checks the numeric cases.

- **Radial control.** Adding 0.001 to the radial update at every step gave maximum observed radius error 0.00292 over 256 steps. The interval bound was 0.00345.
- **Phase control.** Adding 0.005 radians to every turn left the radii equal to within `4.45e-16`. One-step Cartesian MSE was only `3.58e-6`, while cumulative phase error reached 1.28 radians after 256 steps. The [Lean proof](../visuaml-client/voxel-replay/proofs/RecurrentPolarMotifs.lean) also checks linear accumulation of a fixed increment error for integer-valued, unwrapped phase.

## What the learned models preserve

We trained a dense Cartesian model, a flexible rotation-equivariant model, and an eight-coefficient polar model on the same 480 one-step transitions per case. The models took 900 Adam updates with the same minibatches. The dense and flexible models have more parameters. Tests use new states from a withheld angular sector and include a control value outside the training range. Then each model runs 256 steps from 48 starting states spanning four control values. There are four training seeds per family.

A bounded-noise intervention compares rotating the input before the update with rotating the output afterward. It witnessed a violation in all four anisotropic cases. None of the four symmetric cases exceeded the noise bound. The probe diagnoses symmetry under the observed intervention. Relative model accuracy is measured separately.

| Symmetric teacher | Median one-step MSE | Median final radius MAE | Median accumulated phase MAE |
| --- | ---: | ---: | ---: |
| Dense Cartesian | 0.00105 | 0.0209 | 4.916 rad |
| Flexible rotation-equivariant | 0.0000128 | 0.00393 | 1.806 rad |
| Factored radius and phase | 0.00000516 | 0.00249 | 0.325 rad |

All 12 tested radius intervals from the symmetric polar fits passed the local contraction check. The learned transition at the origin fell between `μ = −0.0040` and `μ = −0.0028`, compared with zero for the teacher. The anisotropic control illustrates why a symmetry violation and forecast quality are different questions. The flexible equivariant model still had the lowest median accumulated phase error of the three on that family, at 3.03 radians. The absolute errors for all three models were substantial there.

## Editing only the turning rule

A new target changes the turning rule while sharing the original radial rule. We fitted only the four phase coefficients from 16 noisy transitions. Median accumulated phase error fell from 24.14 to 0.371 radians. The stored radial coefficients were unchanged bit for bit, and the radius paths changed by at most `4.45e-16` over the tested runs. Fitting both components from the same transitions achieved lower error on this particular new target, at 0.0194 radians, by also correcting the old radius estimate. The phase-only edit gives exact preservation of the existing computation, while the joint refit can improve both estimates when the observations support them.

The [hidden geometry study](LATENT_POLAR_GEOMETRY.md) tests whether the same separation survives an unknown stretch, shear, or nonlinear deformation of the observed state.

## Reproduction

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python visuaml-client/voxel-replay/tools/evaluate_recurrent_polar_motifs.py --workers 4 --write
python visuaml-client/voxel-replay/tools/evaluate_recurrent_polar_motifs.py --workers 4 --reload
lean +leanprover/lean4:v4.35.0 visuaml-client/voxel-replay/proofs/RecurrentPolarMotifs.lean
```

The [receipt](../visuaml-client/voxel-replay/evidence/recurrent-polar-motifs.json) records the learned radial intervals, model scores, intervention probes, and edit outcomes. Query `RECURRENT_POLAR_SIGNATURE` in the [motif index](MOTIF_INDEX.md) for the recurrent dynamics evidence.
