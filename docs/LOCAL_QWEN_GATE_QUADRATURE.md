# Where to measure derivatives for a larger gate edit

The earlier three-gate experiment predicted the missing joint effect by differentiating the last gate at its clean input. This study compares that rule with one that evaluates derivatives between the actual inputs. It repeats the two earlier edit sizes and adds a larger one using the same frozen Qwen2.5-0.5B checkpoint and 48 held-out prompts. [Three-gate study](LOCAL_QWEN_THREE_GATE.md)

## The finite difference has two pieces

Let `p` be the 64 selected products in the last feed-forward gate. With the last edit off, the earlier two edits produce four inputs to that gate. Write them as `x₀`, `x₀ + u`, `x₀ + v`, and `x₀ + u + v + w`. The vector `w` is the extra displacement that needs both earlier edits.

Start with the parallelogram spanned by `u` and `v`, then add the short segment `w` at its far corner. The fundamental theorem of calculus gives the exact mixed product difference as the sum of two integrals.

```text
corner term    = integral from 0 to 1 of Jp(x₀ + u + v + s w) w ds
rectangle term = integral over [0,1]² of Hp(x₀ + s u + r v)[u,v] ds dr
```

The `Jp` term measures how the extra upstream displacement changes the product. The `Hp` term measures how the product bends when both single-edit directions are present. The earlier rule approximates both integrals with derivatives at `x₀`. The midpoint rule evaluates the first derivative at the middle of the short segment and the Hessian at the center of the parallelogram. Both rules use one directional Jacobian and one mixed Hessian per prompt. The two-node Gauss rule uses two Jacobians and four mixed Hessians. Independent polynomial fixtures check exact reconstruction for quadratic functions with the midpoint rule, cubic functions on the rectangle alone, and quartic functions with the two-node rule. Lean checks the scalar midpoint identities for a quadratic and the cubic error on the corner segment. [Lean proof](../visuaml-client/voxel-replay/proofs/GateQuadrature.lean)

With bounded derivatives, midpoint error on the segment scales with the cube of the extra displacement. On the rectangle it scales with the product of the two side lengths times the sum of their squared lengths. The improvement comes from canceling the first variation around each midpoint.

## What the comparison holds fixed

The four gate inputs are observed from the upstream-only paths. Every prediction uses the same pairwise residual displacements, final normalization, and score readout. The same 64 gate products provide the correction. Direct evaluation of those products at all four inputs serves as a forward control when the gate can be read directly. It avoids derivative quadrature. Differences between that control and the actual full-block edit can come from float32 operations on the whole down projection.

The experiment checks that the clean-state rule and the true scores match the earlier experiment exactly at the two original scales. At the new scale of 0.75, each selected product loses 56.25% of its value and the joint score is verified by live hooks on all three gates in the full model. The audit covers the name pair and 16 additional token scores. Approximation error is measured against the actual live-equivalent joint score, relative to the pairwise score baseline at the same scale.

## Local results

The entries below give the RMS name-score prediction error as a percentage of the pairwise score baseline.

| Method | Scale 0.25 | Scale 0.50 | Scale 0.75 |
| --- | ---: | ---: | ---: |
| Clean-state derivatives | 4.59% | 8.84% | 21.8% |
| Centered midpoint | 3.86% | 0.0765% | **0.285%** |
| Two-node Gauss | 3.86% | 0.0561% | 0.00429% |
| Direct selected-product forward | 3.84% | 0.0551% | 0.00427% |

At scale 0.75 the pairwise error was 0.03473 logits RMS. Using the center points reduced the clean derivative prediction error by a factor of 76.5 with the same number of derivative evaluations. On the 16 audit tokens, the fraction of pairwise error remaining fell from 13.1% to 0.201%. The two-node rule approached the direct forward control, which gives a practical comparison for the numerical error floor. At scale 0.25 the three improved methods were nearly indistinguishable in score error.

All 48 larger joint edits matched the direct full-model hook scores bit for bit. The centered result gives a more accurate approximation when the derivatives are the quantities being used for analysis. Direct evaluation remains an option when the four gate inputs and the selected product function are available. The study uses one frozen checkpoint, one prompt suite, and the three declared channel sets.

## Reproduce locally

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python visuaml-client/voxel-replay/tools/evaluate_local_qwen_gate_quadrature.py --reload
lean +leanprover/lean4:v4.35.0 visuaml-client/voxel-replay/proofs/GateQuadrature.lean
```

[Raw score predictions and error measurements](../visuaml-client/voxel-replay/evidence/local-qwen-gate-quadrature.json)

[The token relay experiment](LOCAL_QWEN_TOKEN_RELAYS.md) moves the first edit off the readout token and checks which attention computations carry the response.
