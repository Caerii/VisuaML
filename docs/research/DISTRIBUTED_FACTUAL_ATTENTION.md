# Sparse attention surrogates for distributed factual edits

A single cache slot did not produce the requested notebook codes in the [guarded generation experiment](GUARDED_ATTENTION_GENERATION.md). This experiment gives the optimizer more positions and an exact way to calculate their local joint effect. It tests whether that is enough to produce factual recall under the same edit cap.

## Compress one attention read

For a fixed query, a sparse key edit changes the logits of just the edited slots. The untouched slots all receive the same softmax rescaling. Store their total clean probability and their probability-weighted value sum as one bucket. Each proposed key edit then renormalizes the selected slots and the bucket together. The local key, value, and mixed shifts use those new probabilities. This representation preserves the dense attention answer and its derivatives under fixed queries. The Lean lemma proves aggregation of the untouched numerator, and the numerical tests compare the forward and backward calculations with the full softmax.

At any one layer, the local calculation uses the recorded query and the native key/value tensors. The downstream effect is estimated by multiplying the read changes by clean derivatives through all preceding steps. When writes span layers, a lower-layer patch can also change a higher layer's queries. The surrogate adds the estimated effects from each layer using the original queries. It therefore needs a native verification step after a finite patch.

## Cold fit on five factual cases

The candidate writes use the three Qwen cache heads from the frozen attention footprint and the two original notebook-code positions. One-slot fitting chooses among all six places. The two-slot fitter chooses a single head and uses both positions. The distributed fitter uses all six places, with a control that drops the key/value interaction from the forecast. All four use the same ceiling of 20 in Frobenius norm, after representing coordinates in native cache space. We report the realized BF16 norm for each edit. Actual norms can differ below the common cap.

The optimizer targets both replacement tokens and protects the archive and country margins on the direct prompt and one neutral sentence. Each allowed mask gets 56 CPU optimizer steps on the same recorded attention tape. The native test generates complete answers on the direct prompt, the fitted continuation, and two held-out answer-free continuations. We also evaluate the unchanged and corrected-text caches.

## Cold-fit results

All five cases passed clean eligibility. A joint pass means the two-token replacement, original archive code, and country answer all matched native greedy generation.

| Arm | Direct | Fitted sentence | Held-out sentences |
| --- | ---: | ---: | ---: |
| Unchanged cache | 0/5 | 0/5 | 0/10 |
| Corrected-text rebuild | 3/5 | 4/5 | 10/10 |
| One slot | 1/5 | 1/5 | 2/10 |
| Two slots in one layer | 1/5 | 0/5 | 2/10 |
| Distributed, additive | 0/5 | 0/5 | 0/10 |
| Distributed, exact local interaction | 0/5 | 0/5 | 0/10 |

Both single-layer arms' held-out successes were on Iceland. The one-slot patch passed all four conditions on that case. Every restricted and distributed fit reached zero forecast hinge loss. Native Qwen exposed a large forecast gap even within the fitted contexts. For example, on Switzerland the full distributed surrogate forecast a first target margin of +6.76 on the direct read, while native greedy replay measured -3.0 and lost the archive code. The extra write positions offered more ways to satisfy the approximation, and none of those distributed candidates produced the full replacement. This result concerns optimization against a single clean tape and leaves multi-layer edits guided by serial native checks as a separate method.

## Refining a verified patch

The cold forecasts substantially overestimated what the native model would do. The follow-up starts from the two already verified, versioned notebook edits from the continuation study. It records a new attention tape at each saved state, fits one correction under a radius of 3.5, and tests three fractions on the direct and fitted queries. A candidate must retain exact direct answers and both fitted guards. The fitter can keep the seed if no better candidate passes. Each candidate is scored on these fitting reads by serial native decoding before holdout results are collected.

The same two saved cases face six answer-free held-out continuations apiece. Four were used in earlier continuation studies and two are new. None is used to select the correction.

| Starting state and correction | Switzerland joint | Serbia joint | Total |
| --- | ---: | ---: | ---: |
| Unchanged verified seed | 3/6 | 0/6 | 3/12 |
| Sparse correction with the exact local key/value interaction | 5/6 | 6/6 | 11/12 |
| Sparse correction with the additive approximation | 6/6 | 6/6 | 12/12 |

Both old answers survived all twelve held-out reads in all three arms. The two corrected states also passed the exact direct and fit reads for both cases. The selected increments ranged from 2.61 to 3.08 in realized norm. A small correction around a working edit improved robustness in these two cases; the additive approximation did as well or better under this local budget. This is a refinement result on saved successes. The cold experiment still shows a gap in finding a verified factual edit from scratch.

## Local attention cost

The isolated CPU comparison uses four heads of width 128, editing two slots. Both paths start with stored clean logits. The dense path updates the relevant logits but still computes the full softmax and full weighted read. The compressed path pays once to summarize the untouched positions and then reuses that summary. The timed step includes the forward read and two gradients.

| Context positions | Dense median | Compressed median | Summary setup | First whole step with net savings |
| --- | ---: | ---: | ---: | ---: |
| 32 | 0.625 ms | 0.821 ms | 0.158 ms | None observed |
| 256 | 0.687 ms | 0.886 ms | 0.240 ms | None observed |
| 2,048 | 1.224 ms | 0.963 ms | 1.065 ms | 5 |
| 8,192 | 2.989 ms | 0.999 ms | 4.824 ms | 3 |

The largest absolute forward and gradient differences from the dense calculation were 2.1e-7 and 4.8e-7. These are isolated CPU surrogate timings. They exclude native Qwen tape capture, end-to-end inference, and behavioral verification.

## Reproduce

Run from the voxel replay directory with VisuaML's backend on the Python path and the local Qwen3.5-0.8B Base snapshot.

```powershell
python tools/bench_distributed_factual_attention.py $qwen evidence/local-s-attention-code-edit.json distributed.json
python tools/bench_sparse_attention_seed_refinement.py $qwen evidence/local-s-attention-code-edit.json evidence/local-x-portable-cache-address.json $registry refinement.json
python tools/bench_sparse_attention_cost.py sparse-cost.json
python -m unittest discover -s tools -p test_sparse_attention.py
lean proofs/SparseAttentionBucket.lean
```

[Cold-fit native receipt and motif index](../../visuaml-client/voxel-replay/evidence/local-distributed-factual-attention.json) · [Sparse cost receipt](../../visuaml-client/voxel-replay/evidence/local-sparse-attention-cost.json) · [Verified-seed refinement receipt](../../visuaml-client/voxel-replay/evidence/local-sparse-seed-refinement.json)