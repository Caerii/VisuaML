# Learning reusable functions from a small number of probes

The [mixed-interaction experiment](INTERACTION_MOTIF_DISCOVERY.md) found that two ports had to act together on an oscillatory task, but its fixed functions could not express the interaction accurately. Here VisuaML learns new functions from observations and asks whether they can be reused in another circuit.

## Measure slices of the interaction

First subtract the responses with each port acting alone and restore the all-zero baseline. This isolates the same two-port response used by the earlier intervention test. Picture that response as a table. Each row holds one value of the first input fixed as the second input varies. If the interaction is a product of two functions, every row is a scaled copy of the same shape. With two independent products, rows can be described by a two-dimensional space of shapes.

The implementation measures a 9-by-9 pilot inside a 41-by-41 grid, then samples full rows and columns through selected pivots. If an exact rank-r table has an invertible r-by-r pivot block W, its sampled columns C and rows R reconstruct it as CW⁻¹R. This is the column-row matrix decomposition, also called CUR. VisuaML uses it to learn continuous functions of each port by fitting Chebyshev polynomials to the sampled factor spaces. The bases can change coordinates while preserving the same space of functions. A new task only needs to fit how those functions combine. [Hamm and Huang, CUR decomposition and perturbation results](https://arxiv.org/abs/1903.09698)

Each raw reading has simulated error at most 0.00012. The alternating sum of four readings has error at most four times that bound. On a p-by-p pilot the matrix error has spectral norm at most p times the per-entry bound, since its Frobenius norm is at most that large. Singular values above the resulting threshold give a lower bound on the number of independent factors present in the pilot, subject to floating-point evaluation. This is not an upper bound on rank outside the pilot. An exact control has zero values on every pilot row and a nonzero interaction elsewhere. Independent validation is needed even when the pilot reports no factor.

The [Lean proof](../visuaml-client/voxel-replay/proofs/TensorCrossFactors.lean) checks the vanishing-minor identity for a one-factor function and the corresponding obstruction from a nonzero minor over integers. The experiment evaluates the general matrix procedure numerically.

## Recover, freeze, and reuse

The source tasks use one or two hidden factors per port, with frequencies drawn separately for each seed and nuisance additive responses. The frequency values are available to the test oracle alone. The column-row procedure uses noisy measurements. Error is measured on 4,096 fresh input pairs between grid locations. The dense SVD reference consumes the full noisy grid and is given the true rank.

The target task introduces a third input that gates a new mixture of the original factors. The source functions remain frozen. With 32 target training examples, the experiment fits a bias and either two or eight mixing coefficients. It tunes ridge regularization on 96 separate examples, then tests on 4,096 fresh triples. Controls use the same number of functions from the old dictionary, the entire old dictionary, or the same coefficient count with features selected from a grid of sinusoidal functions using only target training data.

| Source family | Raw response evaluations | Median source MSE | Median dense-source MSE | Median target MSE with harvested functions | Matched Fourier control |
| --- | ---: | ---: | ---: | ---: | ---: |
| One factor per port | 209 | 2.16e-8 | 2.69e-10 | 3.86e-9 | 0.00694 |
| Two factors per port | 273 | 9.07e-9 | 6.97e-9 | 2.89e-8 | 0.936 |

The full grid uses 1,681 raw response evaluations. The source probes used about eight times fewer for one factor and six times fewer for two. The one-factor dense reference was more accurate on source reconstruction, which quantifies the cost of sparse probing here. All 12 gated tasks that shared their source factors passed held-out validation. All 12 controls with different frequencies failed the same MSE threshold of 0.002. This is transfer of frozen factor spaces to a new composition within the same input interval. A total learning budget comparison would also count source measurements, which are extra information unavailable to the target-only controls.

## When the compact representation fails

A curved-phase control had pilot rank at least four in every run and could not be reproduced well by the capped three-factor approximation. We also trained three generic neural networks against two-factor teachers and probed the learned functions. Their anchored responses had pilot rank lower bounds of 8, 8, and 7. The three-factor approximation had median held-out MSE of 0.011 against the networks, while the networks themselves had median anchored-response MSE of 0.015 against their teachers. Accurate task prediction and preservation of low separation rank are distinct empirical properties.

The [coordinate study](FACTOR_LEARNING_BIAS.md) follows up by exhibiting a rotation that makes the curved phase separable and testing whether the resulting architecture learns it.

## Reproduction

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python visuaml-client/voxel-replay/tools/evaluate_tensor_factor_transfer.py --write
python visuaml-client/voxel-replay/tools/evaluate_tensor_factor_transfer.py --reload
lean +leanprover/lean4:v4.35.0 visuaml-client/voxel-replay/proofs/TensorCrossFactors.lean
```

The [receipt](../visuaml-client/voxel-replay/evidence/tensor-factor-transfer.json) holds the frozen coefficient arrays, rank evidence, probe counts, and evaluation results. The [factor module](../visuaml-client/voxel-replay/tools/tensor_cross_factors.py) restores them with `CrossFactors.from_record`. The [motif index](MOTIF_INDEX.md) retrieves the validated payloads by port contract and sampled rank.
