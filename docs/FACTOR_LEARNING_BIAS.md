# Which coordinates make a rule easier to learn?

The [factor transfer study](TENSOR_FACTOR_TRANSFER.md) learned reusable one-input functions by observing a two-input interaction. Three generic networks trained on the same type of rule had much higher measured separation rank than their teachers. This experiment asks when building a small separation rank into the network helps learning from examples.

## The same rule can have different ranks in different coordinates

An interaction has separation rank two if it can be written as a sum of two terms, each a product of a function of the first input and a function of the second. That statement depends on what counts as the first and second input. Separation rank has also been used to study which input partitions architectures favor. [Cohen and Shashua, inductive bias through pooling geometry](https://arxiv.org/abs/1605.06743)

Consider the previous curved-phase control, `sin(13xy)`. In the original coordinates, the sampled interaction had rank at least four. Rotate by 45 degrees and the product `xy` becomes `(u² − v²)/2`. The sine of the difference separates into two products, one applying sine to the first squared input and cosine to the second, the other reversing those roles. The numerical audit checks the anchored formula against direct evaluation. The [Lean proof](../visuaml-client/voxel-replay/proofs/TensorCrossFactors.lean) verifies the corresponding general point through a separate exact polynomial example. Rotating a one-factor polynomial gives a nonzero two-by-two minor.

The probe measures two 9-by-9 tables, one per candidate frame. It subtracts single-input responses to isolate the interaction and counts singular values above the known measurement noise bound. The selection prefers the smaller observed rank floor and uses the dense candidate if both floors exceed two. No target training labels or optimizer traces enter the decision. The rank is a bound for a sampled table, and the procedure only considers the supplied frames.

A separate probe-only experiment uses a coarse-to-fine angle search to minimize the singular-value tail after two factors. The hidden angles are drawn independently of the fixed frames. We compare their recovered orientations modulo axis swaps on a fresh 17-by-17 grid. It uses 4,617 response evaluations per search, separate from the two-frame selector and the training comparison.

## Learning controls

The two factorized networks have identical initialization, 137 trainable parameters, two one-input sine encoders, and a bilinear readout. Their only difference is whether the two encoders receive the original or rotated coordinates. The dense sine network has 139 parameters. Equal update budgets use the same sampled minibatches and Adam settings. Update count and parameter count are comparable, while each architecture can incur different floating-point work.

The experiment uses four target families: a two-factor rule in the original axes, another in the rotated axes, the curved phase above, and a mixture of two phases. The last target has rank floor six in both tested frames. The target has four seeds per family. Training uses 420 samples from a disk with one quadrant withheld in the teacher coordinates for the first two families, or in the original coordinates for the phase families. The independent validation set follows the same coverage. Test predictions are evaluated both inside that coverage and in the missing quadrant. The rank-probe measurements are an extra source of information about the target, including the withheld region, and are never optimizer training examples.

The same probe tables test whether each single-input slice is consistent with a constant. When the selected frame passes that finite check, we train one more parameter-matched arm. It subtracts each encoder's value at zero before multiplication. This forces both single-input slices to be constant for any learned weights. It adds neither trainable parameters nor labeled examples. For the first two families we also freeze each learned representation and fit only its readout to a new combination of the same true factors, using 32 new examples. This tests what the optimizer actually learned about reusable components beyond its original prediction.

## Local results

| Target family | Probe choice | Native factor model | Rotated factor model | Dense model | Selected factor model with anchor |
| --- | --- | ---: | ---: | ---: | ---: |
| Native factors | Native factor | 9.995 | 3.807 | 0.736 | 0.00136 |
| Rotated factors | Rotated factor | 2.196 | 0.00491 | 1.016 | 0.00438 |
| Curved phase | Rotated factor | 0.0648 | 2.301 | 0.885 | — |
| Mixed phases | Dense | 3.067 | 4.763 | 1.209 | — |

These are median held-quadrant MSEs over four seeds per family. The median native-factor error fell from 9.995 to 0.00136 when the anchor was enforced at the same parameter count and update budget. On the rotated factors the unanchored model in the correct frame already generalized well. The anchored variant gave slightly lower held-quadrant error, and slightly higher error on the new readout task.

For the native family, the frozen anchored representation fit the new readout with median error 0.00106, versus 0.555 from the unanchored model in the same frame and 0.423 from the dense model. For the rotated family, the unanchored aligned model gave the best reuse error at 0.00076, versus 0.00161 for the anchored variant and 0.590 for the dense model. These are readout-only fits on 32 examples. The comparison varies the learned representations and trains no new hidden weights.

The probes found the exact low-rank frame for the curved phase. The rotated factor network still gave higher held-quadrant error than the other two models. Its univariate encoders must learn sine and cosine of a squared coordinate, which their parameter count and rank permit only as an approximation. The data show that the rank test measures an architectural constraint, while extrapolation also depends on the encoder functions, training, and coverage. The rank-based dense choice had lower median error than either factor variant on the mixed-phase control.

The four searches over unknown orientations returned angles within 0.004 degrees of the generating frame modulo axis swaps. The spectral tail on the fresh grid dropped from 1.72–6.30 in the original coordinates to below 0.001 in the recovered coordinates. These were synthetic two-dimensional tasks with a search over rotations, and the orientation experiment used no gradient training.

The [recurrent motion study](RECURRENT_POLAR_MOTIFS.md) follows up by testing the stability and phase accuracy of a learned rule under repeated application.

## Reproduction

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python visuaml-client/voxel-replay/tools/evaluate_factor_learning_bias.py --workers 4 --write
python visuaml-client/voxel-replay/tools/evaluate_factor_learning_bias.py --workers 4 --reload
lean +leanprover/lean4:v4.35.0 visuaml-client/voxel-replay/proofs/TensorCrossFactors.lean
```

The [receipt](../visuaml-client/voxel-replay/evidence/factor-learning-bias.json) records the rank probes, model choices, training checkpoints, held-out results, and reuse scores. Query `FACTOR_LEARNING_SIGNATURE` in the [motif index](MOTIF_INDEX.md) for the coordinate-selection evidence.
