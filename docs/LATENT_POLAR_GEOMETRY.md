# Recovering the shape of hidden recurrent motion

The [radius and phase study](RECURRENT_POLAR_MOTIFS.md) assumed that the state was already represented in a coordinate system where the orbit looked round. A neural network can represent a round orbit as an ellipse or a curved loop. This experiment asks which part of that hidden geometry can be inferred from black-box transitions.

## A local ruler from the derivative

Near the origin, measure the two-by-two derivative (A) of the state update. A real matrix with complex eigenvalues has coordinates in which it acts as a rotation and dilation. That fact leaves open how to extract a usable radius from the observed coordinates. [Real canonical form for a complex eigenvalue pair](https://www.math.purdue.edu/~xu1121/Sec5.5)

Write (t=mathrm{tr}(A)/2) and let (Q=(A-tI)/w), where (w) is the square root of the determinant of (A-tI). For a complex pair, (Q²=-I). Define (G=I+QᵀQ). The energy (xᵀGx) adds two ordinary squared lengths, one for (x) and one for (Qx). Applying (Q) exchanges those terms. As a result (AᵀGA=(t²+w²)G). The implementation normalizes (G) to determinant one and uses its positive square root to define a linear chart. The [Lean proof](../visuaml-client/voxel-replay/proofs/PlanarLatentGeometry.lean) checks the abstract energy symmetry and exact scalar shear inversion. The real matrix derivation uses the same identities. An exact numeric control recovers a known elliptic metric and rejects a real-eigenvalue pair.

The derivative estimate uses eight measurements at two symmetric scales. Each case repeats the estimate at a second control value. Those 16 small perturbations are enough to expose stable local geometry in the tested families. They cannot determine a nonlinear chart at finite radius. A quadratic shear has the identity derivative at the origin, so the linearized metric is the same even when the distant orbit bends.

## From local geometry to a usable chart

We use eight seeds per synthetic family. Each hides the same planar oscillator behind an unknown determinant-magnitude-one linear transform, with stretching, shear, orientation changes, and reflections. Two families also apply either one quadratic shear or a composition of two quadratic shears. The true metric condition numbers range from 4.55 to 19.51. The oracle's hidden transform is used to construct and score the benchmark. The fitting procedure sees only visible state transitions and the control value.

The same fitting procedure estimates an eight-coefficient radius and phase law in the recovered chart and in the ordinary Euclidean coordinates. It fits 160 noisy transitions from three of four angular quadrants. Held-out validation uses 128 transitions in the missing sector and includes a control value beyond the training range. A chart needs relative visible one-step error below 0.002 to be used. When the linear chart fails, the algorithm searches 655 parameter settings for a single quadratic shear. It fits each setting using only the same 160 transitions and applies the same validation check. The third 128-transition split measures one-step test error, with no tuning on its responses. Rollouts start in the missing sector and run for 256 steps.

| Hidden encoding | Euclidean model test error | Origin metric test error | Single-shear chart test error | Selected chart |
| --- | ---: | ---: | ---: | --- |
| Linear | 0.639 | 0.0000418 | — | Linear in 8/8 |
| One quadratic shear | 0.663 | 0.268 | 0.0000497 | Quadratic in 8/8 |
| Two quadratic shears | 0.620 | 0.195 | 0.261 | Unresolved in 8/8 |

The errors are median one-step relative errors in visible space. In all three families the median relative error of the local metric was about 0.0000305. The two controls' estimates agreed to about 0.000061 in median relative norm. The single-shear search recovered enough of the geometry to reduce the median 256-step phase error from 10.64 to 0.00285 radians in the warped family. The two-shear case shows why local agreement needs finite-radius validation. Its one-shear approximation still reduced median phase error while failing the one-step validation gate.

## Intervention after recovery

For each validated model we fit a new phase rule from 16 noisy transitions and hold the radial coefficients fixed bit for bit in the recovered chart. On the single-shear family, median phase error against the edited target fell from 23.99 to 0.00817 radians after 256 steps. This edits the fitted surrogate in its inferred geometry. A different physical state encoding can make unchanged norm dynamics look different in visible Cartesian coordinates.

Four separately trained dense networks provide a second test of the inference. Their probes use the learned models' outputs, with no weight access during chart recovery. These networks were trained on linear and one-shear teachers with observations at all angles. The chart refits still train on three quadrants and test in the fourth.

The dense networks predicted their teachers with 2.2–5.5% relative error. All four had a complex pair in the derivative measured at zero. The two linear teachers yielded learned-network surrogates with 3.0% and 5.7% relative error when using the linear chart. On the one-shear teachers, even the better of the two chart fits had 16.6% and 21.5% relative error. The learned networks also moved the origin slightly. Their local rotation was observable, while the tested global polar surrogates gave errors well above the synthetic acceptance threshold.

## Reproduction

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python visuaml-client/voxel-replay/tools/evaluate_latent_polar_geometry.py --write
python visuaml-client/voxel-replay/tools/evaluate_latent_polar_geometry.py --reload
lean +leanprover/lean4:v4.35.0 visuaml-client/voxel-replay/proofs/PlanarLatentGeometry.lean
```

The [receipt](../visuaml-client/voxel-replay/evidence/latent-polar-geometry.json) contains metrics, chart choices, test scores, phase-edit results, and trained-network comparisons. Query `LATENT_GEOMETRY_SIGNATURE` in the [motif index](MOTIF_INDEX.md) for validated and unresolved chart evidence.
