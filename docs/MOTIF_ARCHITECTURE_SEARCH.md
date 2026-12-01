# Searching compositions of executable attention motifs

The switched-program studies search a finite set of rules for an observed tensor update. This runner expands the rule family to 108 nonlinear attention architectures. It searches over operator choices and fits each candidate's numerical readout against observed behavior. The candidates execute in PyTorch using float64; the target systems use a separate scalar-loop implementation.

## The search space

Every candidate maps a batch of token-by-channel latent arrays to the same shape. Four stages fill different roles.

| Stage | Choices |
| --- | --- |
| Pair geometry | Scaled dot product, cosine, negative mean squared distance, negative mean Manhattan distance |
| Token graph | Dense, forward-causal, cycle with adjacent tokens |
| Weight rule | Softmax, positive squared-score energy, signed tanh with row magnitude normalization |
| Value map | Identity, channel rotation, product with a rotated channel |

The weighted value tensor, the current state, and their pointwise product form the three features for a candidate. Every candidate fits the same three shared scalar coefficients by least squares. The output can feed the next step. The evidence records operation dependencies as a hypergraph and the typed input and output as an index signature. This is a closed architecture grammar. It combines algebraic and geometric primitives and leaves projection learning and open-ended architecture invention for separate experiments.

## Experiment

All architecture fits share cached geometric scores, masks, attention normalizers, and value transforms across candidate evaluations when their inputs agree. Exhaustive search fits every architecture, also checks whether the validating architecture is unique, and serves as the full-coverage baseline. A shuffled early-stop baseline samples a fixed, case-seeded order and stops at the first validating candidate. The indexed policy starts with matching typed records harvested from 18 separate source systems, ranks whole motifs by their past counts, then ranks unseen combinations by primitive pair and individual counts. It retains every candidate. The index snapshot used for prioritization contains only independently checked source architectures. The larger harvested catalogue is exported after evaluation.

The 28 evaluation systems use fresh data and larger state shapes. Twelve reuse source architectures with different coefficients and initial states. Twelve use new combinations of the existing operations. Four controls use a local sine rule or a mixture of two attention blocks and fall outside the search grammar. A candidate must meet a maximum absolute error below 1e-9 on a separate validation tensor to be selected. Every selected candidate is then tested at a larger shape of 13 tokens by 9 channels and against six steps of a rollout with a different initial state and shape. At each evaluation fixed grammar policies use identical observations. These finite tests characterize the benchmark, and don't give universal certificates for nonlinear dynamics. The separate [periodic observable checker](PERIODIC_OBSERVABLE_CERTIFICATES.md) applies to exact linear periodic motifs over prime fields.

## Local results

Every search method recovered the unique generating architecture on all 24 in-grammar systems and rejected all four controls after fitting every candidate. The 24-fit results count how often a validating candidate was encountered in that prefix. Exhaustive search always completes all 108 fits to audit uniqueness.

| Cohort | Method | Median fits executed | Validating candidate in first 24 |
| --- | --- | ---: | ---: |
| Reused architecture | Exhaustive | 108 | 2/12 |
| Reused architecture | Shuffled order | 24 | 6/12 |
| Reused architecture | Indexed order | 3.5 | 12/12 |
| New composition | Exhaustive | 108 | 2/12 |
| New composition | Shuffled order | 69 | 3/12 |
| New composition | Indexed order | 43 | 4/12 |

The index gave a clear search reduction on recurring motifs. The smaller improvement on new compositions included eight cases still beyond 24 fits. On the author’s machine, indexed search median CPU time was 2.48 ms for reuse and 25.35 ms for recombinations, compared with 11.22 ms and 31.37 ms for the shuffled order. These timings cover fitting and validation inside the per-system search, excluding the shared source search, index construction, evaluation data generation, and held-out replay. The same costs are excluded across methods. All modes ran single-threaded.

The four dense architectures preserved their outputs under a tested permutation of tokens to within 2.23e-16. The four cycle architectures preserved their outputs under a cycle rotation to the same tolerance. The four causal architectures failed the arbitrary relabeling control. This distinguishes symmetry induced by the token graph from similarity in numeric response.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python visuaml-client/voxel-replay/tools/evaluate_motif_architecture_search.py --write
python visuaml-client/voxel-replay/tools/evaluate_motif_architecture_search.py --reload
```

[Search, holdout, and motif graph evidence](../visuaml-client/voxel-replay/evidence/motif-architecture-search.json)

The catalogue also carries [planar tensor resource bounds](PLANAR_TENSOR_PRICE.md). They can rule out compatible declarations of exact wire resources. The attention benchmark above uses geometric scores to define operations on activations and does not assign those operations an asymptotic spectral price.

The [held-out attention search experiment](ATTENTION_SEARCH_TRANSFER.md) moves from recovering an update rule to training a model. It compares source motif rankings and local learning forecasts under the same training budget.

[The three-input probe experiment](ATTENTION_PROBE_SEARCH.md) extends the closed-grammar benchmark to the 96 remaining unseen combinations and checks how bounded measurement noise changes the shortlists.
