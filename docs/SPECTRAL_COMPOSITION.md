# What a residual motif carries into a composition

The [Tensor Spectral NAS proposal](https://chatgpt.com/share/6b0e6d2c-4f3c-83ea-aa88-3043c110356e) calls for measuring what survives composition, testing task alignment, and comparing methods under the same search budget. This study starts with local Jacobian singular values. Its result has a different scope from the [asymptotic spectral prices](PLANAR_TENSOR_PRICE.md) of declared tensor resources.

## The compositional rule

At the input state of each residual block, write its Jacobian as `I + U Vᵀ`. Let `S` span the columns of every `U` and `V` in the stack. Each block leaves `S` invariant and fixes every vector in `S⊥`. With an orthonormal basis `Q` for `S`, the active matrix for the block is `I + (QᵀU)(QᵀV)ᵀ`. Multiply these small matrices in execution order. The full singular spectrum is the resulting active spectrum together with one singular value of 1 for each complementary dimension. This identity is exact for the declared factors in exact arithmetic. The numerical implementation uses float64 and a rank tolerance.

Storing only a list of singular values loses the changing directions. The interface stores both the input and output factors in the same coordinates. For a nonlinear stack the factors are measured at the intermediate state where each block actually runs. The runner verifies the resulting spectrum against PyTorch forward-mode differentiation at the origin and at nonzero states. Reciprocal rescaling of the input and output factors leaves the derivative unchanged, and the implementation normalizes the columns when building its basis so that such a rescaling does not hide an active direction.

The Lean proof checks the structural step. Sequentially composing blocks that preserve a reducing decomposition and fix its complement also preserves that decomposition. The Euclidean singular-value statement uses the orthogonal decomposition above.

## Experiment

Each candidate has 12 nonlinear residual blocks of the form `x ↦ x + 0.20 u tanh(vᵀx)`. The main study sets `u = v`. Every block has exactly the same spectrum at the origin. The experiments vary how the directions align across blocks. The measured Jacobian agrees with the reduced result on 48 stacks across two widths. Six additional nonzero-state cases use different input and output directions to exercise the chain rule.

The fitting experiment optimizes a small input vector through each frozen stack to hit a desired output. This is a local inverse problem. Its linearized loss dynamics are governed by `JJᵀ`. That makes the experiment a controlled test of local optimization forecasts. It does not train the weights of the architecture.

The search test spans eight focused and eight diffuse tasks at width 96, independently generated after the family priors are measured on eight source tasks at width 32. Focused tasks have a target direction close to one candidate's repeatedly amplified direction. Diffuse tasks use a target direction outside those repeated directions. All methods validate two of twelve candidates with one real nonlinear fitting step per validation target. Each selected candidate is then evaluated on three fresh targets from the same task. The budgets match the expensive validation fits. Source-prior collection and fingerprint computation are outside that budget.

The controls rank randomly, rank by source motif-family performance, rank by the composed singular-value condition number, or rank by the alignment-aware forecast without a family prior. The combined arm uses the task's calibration targets and adds a small fixed family-prior term.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python visuaml-client/voxel-replay/tools/evaluate_spectral_composition.py --write
python visuaml-client/voxel-replay/tools/evaluate_spectral_composition.py --reload
python visuaml-client/voxel-replay/tools/bench_motif_index.py --write
lean +leanprover/lean4:v4.35.0 visuaml-client/voxel-replay/proofs/SpectralComposition.lean
```

[Raw local measurements and task splits](../visuaml-client/voxel-replay/evidence/spectral-composition.json) · [Lean proof](../visuaml-client/voxel-replay/proofs/SpectralComposition.lean)

## Local results

| Direction pattern | Median active dimension | Median largest singular value of the stack |
| --- | ---: | ---: |
| Repeated direction | 1 | 8.916 |
| Orthogonal directions | 12 | 1.200 |
| Rotation in a two-dimensional plane | 2 | 6.236 |
| Random directions | 12 | 1.403 |

The largest disagreement with independently differentiated spectra at the origin was below 1.6e-14. The worst fractional-loss forecast gap across 144 near-origin nonlinear fitting traces was 4.1e-7. These are numerical checks of the local model.

| Search ordering | Median loss remaining on focused tasks | Median loss remaining on diffuse tasks |
| --- | ---: | ---: |
| Random | 16.85% | 8.46% |
| Source motif family | 7.91% | 8.09% |
| Jacobian condition number | 7.91% | 8.09% |
| Task and subspace alignment alone | 1.40% | 7.75% |
| Alignment plus source motif family | 1.40% | 7.75% |

The focused tasks make the relevant direction important by construction. They test whether the ranking uses that information. On the diffuse tasks the gain was small. The family prior gave no measurable gain over the alignment forecast on either task family.

With warm single-threaded NumPy and the same twelve residual blocks, the reduced calculation was slower at width 32 (0.442 ms versus 0.343 ms). At width 384 it took 0.698 ms versus 88.4 ms for dense multiplication and SVD. Both measurements include composition and the singular-value calculation from already constructed factors. They exclude factor extraction and training or validation time.
