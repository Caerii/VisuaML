# Continuous attention bounds on Qwen grouped-query heads

The [protocol](QWEN2_ATTENTION_BOX_PROTOCOL.md) and initial runner were committed as `5c1db0e`. The first two runs stopped at the declared 1e-4 parity gate: the diagnostic rerun measured clean and patched head-read errors of 0.0006764 and 0.0006646. The checkpoint configuration specifies bfloat16, while the isolated calculation converted its inputs to float32. Before the recorded rerun, commit `191ca19` explicitly loaded Qwen2.5-0.5B Base in float32 and recorded the dtype. The evidence below is for that changed execution, not a claim that the reduced-precision runs passed.

We examined three fresh prose prompts, three layers and three query heads, for 27 sites. Each query head maps to one of two shared key/value heads; the native intervention changes the shared key bank for all seven query heads in its group. The protected sign is a head's direct output-projection/unembedding contribution for the full model's top-two token contrast, not the final logit margin.

| Query and per-key relative movement | Head sites | Positive lower bound | Search flipped the head contribution | Certified sites flipped |
| ---: | ---: | ---: | ---: | ---: |
| 2% | 27 | 9 | 15 | 0 |
| 10% | 27 | 2 | 21 | 0 |
| 25% | 27 | 1 | 26 | 0 |

The projected-gradient search is not exhaustive. At 10% movement, native injection reproduced all targeted head reads, with maximum absolute error 4.48e-8; the clean maximum was 2.99e-8. The largest sampled lower-bound excess was 4.97e-13. These empirical checks passed the 1e-4 gate, which is not a formal rounding proof. The native model's greedy next token changed in one of 27 injections; that case's head contribution was not certified. The injected shared keys can affect other query heads as well.

The bound applies in exact arithmetic to the specified query and individual key balls with fixed value vectors, and uses the same continuous-value library primitive as the GPT-2 test. This small cross-architecture check shows that the calculation and grouped-query mapping can be reproduced in Qwen's eager attention path. It does not establish preservation of final model output, natural edit robustness, broad cross-model generality, or continual learning. Coverage here was lower than the earlier GPT-2 sample, but prompts, head sites and models differ, so the numbers do not isolate an architecture effect.

Reproduce from `visuaml-client/voxel-replay` with the local backend and compatible isolated Transformers package on `PYTHONPATH`: `python tools/bench_qwen2_attention_box.py <local-qwen2-checkpoint> <output>`. The [receipt](../../visuaml-client/voxel-replay/evidence/local-qwen2-attention-box.json) records each site, native intervention and numerical result.
