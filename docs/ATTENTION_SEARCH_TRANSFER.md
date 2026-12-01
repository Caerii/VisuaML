# Can a motif library improve architecture search across tasks?

The [Tensor Spectral NAS proposal](https://chatgpt.com/share/6b0e6d2c-4f3c-83ea-aa88-3043c110356e) asks whether measurements and reusable motifs help select neural architectures for new problems. Earlier VisuaML experiments tested recovery of a known update rule and fitting an input through a frozen model. Here every candidate learns its encoder and readout from examples. A source library supplies architecture rankings from earlier tasks, and an initialization-time forecast estimates which candidates can learn a new task quickly.

## Search and held-out tasks

The 18 attention cells reuse VisuaML's attention operations. They combine dense, causal, or circular-neighbor attention with softmax or signed weights, and three transformations of the values passed between tokens. Each cell gets the same trainable encoder, readout, initial weights, number of parameters, and full-batch SGD schedule within a task. The independently implemented targets specify a scalar output at each token.

The source library records rankings from eight datasets across four task families. Each new task compares a small sample of its training labels with correlations measured on the source tasks. These correlations describe effects such as whether outputs depend on earlier tokens or interactions with neighbors. More similar source tasks receive higher weight. The library is frozen before evaluating 12 fresh datasets from four other families, with longer sequences and an extra input channel. The families share ingredients such as a prefix average or a content-based selection rule, and the held-out rules change how those ingredients interact.

Each budgeted method trains three distinct candidates for 48 SGD steps on the same 48 examples. It picks the lowest validation loss on 32 examples, then scores it on 32 separate examples. Exhaustive search follows the same validation rule over all 18 candidates. For efficiency and a common comparison, the experiment sets the shortlists before training candidates and replays each policy from one complete table of fits. The benchmark uses a fixed random ordering per task. Results are descriptive over these 12 datasets.

## What the spectral forecast measures

For the six calibration examples, collect the model's initial output errors in a vector `r`, and let `J` be the derivative of those outputs with respect to all trainable parameters. Holding the derivative fixed, one SGD step on the mean squared error sends `r` to `(I − 2ηK)r`, where `K = JJᵀ/n` and `n` is the number of scalar outputs. The forecaster projects the errors onto the eigenvectors of `K`, applies eight such steps, and ranks candidates by the predicted fraction of error remaining. This uses the direction of the task error as well as the eigenvalues. The combined policy averages the motif and spectral ranks with equal weight.

After observing the first comparison, we added a cheaper diagnostic baseline that looks at the initial gradient alone. It uses one backward pass per candidate on the same calibration examples and estimates the immediate fractional loss improvement. It tests how much of the spectral result comes from the direction and magnitude of the initial gradient. Timings report the ranking cost and the selected fits together, with source harvest, one-time autodiff initialization, data generation, and the exhaustive audit reported separately or excluded from per-task totals.

## A symmetry that imposes an error floor

Circular attention without direction labels treats clockwise and counterclockwise neighbors alike. Reversing the token order and aligning the predictions gives the same predictions as before. If a target changes under reversal, its reversal-sensitive part must remain in the error. To see this, pair each input with its reversal. After aligning the two outputs, split both errors into their average and their half-difference. The mean of the two squared errors is the sum of the squared average and squared half-difference. A reflection-equivariant model has zero predicted half-difference, so the squared half-difference of the *target* is a lower bound on its paired mean squared error. Predicting the average of the two aligned targets reaches the bound among unrestricted reflection-equivariant functions. The same argument works for any order-two symmetry that preserves squared error when its outputs are aligned.

The intervention reverses the sign of attention messages arriving from one neighbor direction. It preserves the parameter count and still rotates the predictions when the input rotates, while allowing predictions to distinguish a reflection. The audit tests six forms of circular attention per dataset, each from the same initialization with and without the sign change. These intervention models are separate from the search comparison. The [Lean proof](../visuaml-client/voxel-replay/proofs/AttentionReflection.lean) checks the scalar error decomposition and lower-bound argument over integers after clearing denominators. The real-valued identity follows by the same expansion. The runtime verifies the decomposition and the symmetry predictions on paired examples.

## Local results

| Search policy | Candidates trained | Same choice as exhaustive validation | Median test MSE | Median time per task |
| --- | ---: | ---: | ---: | ---: |
| Random | 3 | 1/12 | 0.868 | 362 ms |
| Source motif ranking | 3 | 2/12 | 0.809 | 345 ms |
| Initial gradient | 3 | 6/12 | 0.433 | 356 ms |
| Eight-step spectral forecast | 3 | 11/12 | 0.418 | 483 ms |
| Spectral forecast plus motif ranking | 3 | 5/12 | 0.797 | 495 ms |
| Exhaustive | 18 | 12/12 | 0.418 | 2,123 ms |

The initial gradient recovered most of the median error improvement at a lower cost. The spectral forecast was more consistent at recovering the same architecture as exhaustive validation. Its one miss was on a dataset from the global-mixture family. Adding the source motif ranking weakened the spectral forecast on this split, especially on tasks combining a ring neighborhood with a prefix dependency. The benchmark tests this particular similarity measure and equal-weight rank combination across four synthetic task families.

Warm single-threaded ranking alone took a median of 3.31 ms for motif retrieval and scoring, 46.56 ms for the initial gradient, and 169.20 ms for the full spectral forecast across 18 candidates. The source harvest took 16.92 seconds separately. Candidate timing includes training, validation and test evaluation and excludes model construction. Replaying the random ordering using the spectral policy's measured time allowed a median of four fits, ranging from three to five, and gave a median test MSE of 0.812. These totals use timings from the shared table of actual fits.

On the reflection-paired ring-difference tasks, the reflection-sensitive target component imposed a median floor of 0.950 on the symmetric cell. The direction sign reduced that component's median error from 0.950 to 0.921, but raised the median error in the component that is unchanged by reflection from 0.127 to 0.174. Nine of 18 paired fits improved overall and the median total paired error stayed near 1.075. Direction matters to the task, and this specific sign change made a trade-off between the two parts of the error.

The [separate-stream experiment](RING_LEARNING_COMPONENTS.md) gives the two parts of the prediction independent parameters and tests whether they can learn and adapt independently.

## Reproduction

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python visuaml-client/voxel-replay/tools/evaluate_attention_search_transfer.py --write
python visuaml-client/voxel-replay/tools/evaluate_attention_search_transfer.py --reload
lean +leanprover/lean4:v4.35.0 visuaml-client/voxel-replay/proofs/AttentionReflection.lean
```

The [saved run](../visuaml-client/voxel-replay/evidence/attention-search-transfer.json) records all source and held-out scores, selected candidates, measured kernel quantities, orientation checks, timing diagnostics, and the environment. Reload compares all non-timing evidence on the local environment.
